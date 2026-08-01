#!/usr/bin/env python3
"""Сбор ground-truth датасета для одношаговой проверки моделей динамики.

Зачем
-----
Планировщик лотка прогнозирует движение товара, но какая ИМЕННО локальная
модель ``F(q,u)`` описывает реальность — вопрос не спора, а измерения. Этот
контроллер набирает данные, на которых модели сравниваются offline:

.. code-block:: text

    задать (поза товара, угол ковша, скорость ковша)
      -> шагнуть физикой Webots ровно dt
      -> записать фактическую новую позу

Один дорогой прогон в Webots — и дальше математическую модель можно менять
сколько угодно раз, каждый раз мгновенно перепроверяя её на том же датасете
(``scripts/benchmarks/one_step_model_benchmark.py``).

Почему именно ОДИН короткий шаг: длинный прогон смешивает ошибку модели с её
накоплением, и по итогу нельзя сказать, где модель неправа. В MPC с обратной
связью модель обязана быть точной только локально — каждый такт прогноз
выбрасывается и заменяется свежим измерением.

Режимы
------
Состояния набираются не сплошной рандомизацией, а по режимам — иначе при
падении суммарной ошибки будет неясно, какая часть модели улучшилась:

* ``A`` — товар целиком на исходной ленте, ковша не касается (sanity: любая
  модель обязана дать здесь снос лентой и нулевое вращение);
* ``B`` — товар перекрывает обе ленты, ковша не касается (проверяет ИМЕННО
  модель перехода между лентами);
* ``C`` — товар на одной ленте, есть контакт с ковшом (проверяет ИМЕННО
  модель контакта);
* ``D`` — обе ленты и контакт одновременно.

Запуск
------
Мир должен использовать этот контроллер вместо ``product_spawner``; товар
телепортируется супервизором, поэтому спавнер не нужен. Параметры — через
``controllerArgs`` (см. ``--help``). Результат — ``.npz`` в ``out/sysid/``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from controller import Supervisor

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CATALOG_PATH = ROOT / "webots" / "assets" / "products" / "catalog.json"
OUT_DIR = ROOT / "out" / "sysid"

PRODUCT_TEMPLATE = """
Product {{
  translation {x:.6f} {y:.6f} {z:.6f}
  name "{name}"
  visualUrl [ "../assets/products/{slug}/visual.stl" ]
  collisionSize {cx:.6f} {cy:.6f} {cz:.6f}
  collisionCenter {ox:.6f} {oy:.6f} {oz:.6f}
  baseColor {r:.4f} {g:.4f} {b:.4f}
  roughness 0.58
  metalness 0
  mass {mass:.5f}
}}
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slugs", default="box_400_400_300,plate,bottle,cylinder",
                   help="товары каталога через запятую")
    p.add_argument("--samples-per-mode", type=int, default=40,
                   help="сколько состояний набрать на каждый режим A/B/C/D для каждого товара")
    p.add_argument("--step-dt", type=float, default=0.04,
                   help="длительность измеряемого шага, с")
    p.add_argument("--settle-steps", type=int, default=4,
                   help="сколько тактов дать физике устаканиться после телепортации")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reference-def", default="CONVEYOR_SYSTEM")
    p.add_argument("--tray-def", default=None,
                   help="DEF лотка; если не задан, ищется первый MvpSortingTray")
    p.add_argument("--out", default=None, help="путь .npz (по умолчанию out/sysid/<seed>.npz)")
    return p.parse_args()


class SysIdCollector:
    def __init__(self) -> None:
        self.args = parse_args()
        self.robot = Supervisor()
        self.time_step = int(self.robot.getBasicTimeStep())
        self.rng = np.random.default_rng(self.args.seed)
        self.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        self.slugs = [s.strip() for s in self.args.slugs.split(",") if s.strip()]

        self.reference = self.robot.getFromDef(self.args.reference_def)
        if self.reference is None:
            raise RuntimeError(f"нет DEF {self.args.reference_def!r}")

        meta = json.loads(self.reference.getField("customData").getSFString() or "{}")
        self.belt_speed = abs(float(meta["speed_m_s"]))
        self.belt_width = float(meta["belt_width_m"])
        self.transport_dir = float(meta.get("transport_direction", 1.0))

        self.tray = self._find_tray()
        self.tray_motor = None
        self.records: list[dict] = []

    def _find_tray(self):
        if self.args.tray_def:
            node = self.robot.getFromDef(self.args.tray_def)
            if node is None:
                raise RuntimeError(f"нет DEF {self.args.tray_def!r}")
            return node
        children = self.robot.getRoot().getField("children")
        for i in range(children.getCount()):
            n = children.getMFNode(i)
            if n is not None and n.getTypeName() == "MvpSortingTray":
                return n
        raise RuntimeError("MvpSortingTray не найден в мире")

    # --- геометрия сцены -------------------------------------------------

    def _tray_pose(self):
        pose = self.tray.getPose(self.reference)
        return float(pose[3]), float(pose[7]), math.atan2(pose[4], pose[0])

    def _spawn(self, slug: str):
        c = self.catalog[slug]["collision"]
        m = self.catalog[slug]
        vrml = PRODUCT_TEMPLATE.format(
            x=0.0, y=0.0, z=5.0, name=f"sysid_{slug}", slug=slug,
            cx=c["size_m"][0], cy=c["size_m"][1], cz=c["size_m"][2],
            ox=c["center_m"][0], oy=c["center_m"][1], oz=c["center_m"][2],
            r=m["color"][0], g=m["color"][1], b=m["color"][2], mass=m["mass_kg"],
        )
        children = self.robot.getRoot().getField("children")
        children.importMFNodeFromString(-1, vrml)
        self.robot.step(self.time_step)
        for i in range(children.getCount() - 1, -1, -1):
            n = children.getMFNode(i)
            if n is not None and n.getTypeName() == "Product":
                return n
        raise RuntimeError("не удалось создать Product")

    def _place(self, node, x, y, z, yaw):
        """Телепортировать товар в заданную позу и погасить скорости."""
        node.getField("translation").setSFVec3f([float(x), float(y), float(z)])
        node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, float(yaw)])
        node.resetPhysics()
        node.setVelocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def _pose_of(self, node):
        p = node.getPose(self.reference)
        return float(p[3]), float(p[7]), math.atan2(p[4], p[0])

    def _classify(self, node_geom, contour, pose, tray_angle) -> str:
        """Отнести состояние к режиму A/B/C/D по геометрии.

        Сэмплируем широко и классифицируем постфактум, а не конструируем
        каждый режим точно: конструирование требует обратной задачи «какая
        поза даст нужное перекрытие», а классификация — прямой проверки,
        которая к тому же использует ровно те же предикаты, что и модель.
        """
        from simcv import tray_planner as tp

        center = np.array([[pose[0], pose[1]]])
        yaw = np.array([pose[2]])
        poly = tp._product_polygon(center, yaw, contour)

        # Перекрытие с лентами: доля вершин внутри каждой.
        on_src = tp._point_in_axis_rect(poly[0], node_geom.source_polygon)
        on_tgt = tp._point_in_axis_rect(poly[0], node_geom.target_full_polygon)
        both_belts = bool(on_src.any() and on_tgt.any())

        # Контакт с ковшом при текущем угле.
        angle = np.array([float(tray_angle)])
        segs = [np.asarray(s, dtype=float) for s in node_geom.tray_polygon_local]
        polys = [tp._rotate_polygon(s, node_geom.tray_pivot, angle) for s in segs]
        masks = [np.array([True])] * len(segs)
        overlap, _, _ = tp._sat_mtv_multi(poly, polys, masks)
        contact = bool(overlap[0] > 0)

        if contact and both_belts:
            return "D"
        if contact:
            return "C"
        if both_belts:
            return "B"
        return "A"

    def run(self) -> None:
        from simcv import geometry as geo, tray_planner as tp
        from simcv.meshio import load_mesh

        tray_x, tray_y, tray_yaw = self._tray_pose()
        mesh = load_mesh(ROOT / "webots" / "assets" / "conveyors" / "mvp" / "covsh_less_m.stl")
        segs = geo.convex_angular_segments_2d(
            mesh.vertices[:, :2], pivot=np.zeros(2), n_segments=5,
        )
        c, s = math.cos(tray_yaw), math.sin(tray_yaw)
        rot = np.array([[c, -s], [s, c]])
        tray_local = [seg @ rot.T for seg in segs]

        # Геометрия узла нужна только для КЛАССИФИКАЦИИ режимов; числа берём
        # из мира, чтобы стенд не расходился с тем, что видит контроллер.
        source_y = tray_y - 0.32   # главная лента проходит ниже оси лотка
        node_geom = tp.SortingNode(
            target_centerline_x=tray_x + 0.29,
            target_y_range=(tray_y - 0.01, tray_y + 1.32),
            source_centerline_y=source_y,
            source_x_range=(tray_x - 1.5, tray_x + 1.5),
            belt_width_m=self.belt_width,
            safe_margin_m=0.03,
            tray_pivot=(tray_x, tray_y),
            tray_polygon_local=tray_local,
            angle_limits=(0.0, math.pi),
            target_velocity=(0.0, self.belt_speed),
            source_velocity=(self.transport_dir * self.belt_speed, 0.0),
        )

        want = self.args.samples_per_mode
        motor = self.tray.getField("children")  # ковш крутим через позу узла
        target_counts = {m: 0 for m in "ABCD"}

        for slug in self.slugs:
            contour_m = np.array(self.catalog[slug]["collision"]["size_m"][:2]) * 0.5
            hl, hw = contour_m
            contour = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
            z_spawn = 0.503
            product = self._spawn(slug)
            counts = {m: 0 for m in "ABCD"}
            attempts = 0
            max_attempts = want * 400

            while min(counts.values()) < want and attempts < max_attempts:
                attempts += 1
                # Широкий разброс вокруг зоны взаимодействия.
                px = tray_x + float(self.rng.uniform(-0.9, 0.9))
                py = source_y + float(self.rng.uniform(-0.20, 0.75))
                pyaw = float(self.rng.uniform(-math.pi, math.pi))
                phi = float(self.rng.uniform(0.0, math.pi))
                omega = float(self.rng.choice([0.0, 1.0, 2.0, 4.0]))

                mode = self._classify(node_geom, contour, (px, py, pyaw), phi)
                if counts[mode] >= want:
                    continue

                self._place(product, px, py, z_spawn, pyaw)
                self.tray.getField("rotation").setSFRotation(
                    [0.0, 0.0, 1.0, tray_yaw + phi]
                )
                for _ in range(self.args.settle_steps):
                    if self.robot.step(self.time_step) == -1:
                        return
                before = self._pose_of(product)
                phi_before = phi

                # Ковш доворачивает на omega*dt в течение измеряемого шага.
                n_steps = max(1, int(round(self.args.step_dt / (self.time_step * 1e-3))))
                for k in range(n_steps):
                    phi_now = phi + omega * (k + 1) * self.time_step * 1e-3
                    phi_now = min(phi_now, math.pi)
                    self.tray.getField("rotation").setSFRotation(
                        [0.0, 0.0, 1.0, tray_yaw + phi_now]
                    )
                    if self.robot.step(self.time_step) == -1:
                        return
                after = self._pose_of(product)
                dt_actual = n_steps * self.time_step * 1e-3

                self.records.append({
                    "slug": slug, "mode": mode,
                    "x0": before[0], "y0": before[1], "yaw0": before[2],
                    "x1": after[0], "y1": after[1], "yaw1": after[2],
                    "phi0": phi_before, "omega": omega, "dt": dt_actual,
                    "hl": hl, "hw": hw,
                })
                counts[mode] += 1
                target_counts[mode] += 1

            print(f"[sysid] {slug}: {counts} за {attempts} попыток")
            product.remove()
            self.robot.step(self.time_step)

        self._save(node_geom, tray_yaw)
        print(f"[sysid] итого по режимам: {target_counts}")
        raise SystemExit(0)

    def _save(self, node_geom, tray_yaw: float) -> None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = Path(self.args.out) if self.args.out else OUT_DIR / f"sysid_{self.args.seed}.npz"
        keys = ["x0", "y0", "yaw0", "x1", "y1", "yaw1", "phi0", "omega", "dt", "hl", "hw"]
        data = {k: np.array([r[k] for r in self.records], dtype=float) for k in keys}
        data["slug"] = np.array([r["slug"] for r in self.records])
        data["mode"] = np.array([r["mode"] for r in self.records])
        # Геометрия узла — чтобы offline-бенчмарк не переизобретал её числами.
        data["tray_pivot"] = np.array(node_geom.tray_pivot)
        data["tray_yaw"] = np.array([tray_yaw])
        data["source_centerline_y"] = np.array([node_geom.source_centerline_y])
        data["target_centerline_x"] = np.array([node_geom.target_centerline_x])
        data["target_y_range"] = np.array(node_geom.target_y_range)
        data["belt_width_m"] = np.array([node_geom.belt_width_m])
        data["source_velocity"] = np.array(node_geom.source_velocity)
        data["target_velocity"] = np.array(node_geom.target_velocity)
        np.savez(out, **data)
        print(f"[sysid] записано {len(self.records)} наблюдений -> {out}")


if __name__ == "__main__":
    SysIdCollector().run()
