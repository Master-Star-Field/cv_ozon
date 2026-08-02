#!/usr/bin/env python3
"""Универсальный спавнер физических товаров для миров Webots.

В штатном режиме не вмешивается в движение: служит только точкой
Supervisor-доступа для ``importMFNodeFromString``. Два источника товаров:

- ``--sequence`` — слаги из ``webots/assets/products/catalog.json`` (тот же
  каталог, который использует ``scripts/webots/prepare_assets.py``), размеры/
  масса/цвет читаются готовыми, без пересчёта;
- ``--products-dir`` — произвольная директория STL без записи в каталог.
  Размер/масса/цвет считаются на лету при первом появлении файла в цикле и
  кешируются на диске в ``webots/assets/products_cache/`` (не в git, см.
  ``.gitignore``), чтобы повторный прогон того же мира не пересчитывал их
  заново. В отличие от ``prepare_assets.py`` здесь НЕТ поиска устойчивой позы
  (``trimesh.poses.compute_stable_poses``) — для непроверенной произвольной
  директории предсказуемость и скорость обработки важнее визуально
  «естественного» прилегания; меш просто опускается точкой минимума на
  ленту в исходной ориентации STL (``simcv.meshio.rest_on_conveyor``).
  Масса оценивается по объёму при номинальной плотности и не претендует на
  точность — это тестовый конвейер, а не паспорт товара.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from controller import Supervisor


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simcv import meshio  # noqa: E402 (после вставки ROOT в sys.path)

CATALOG_PATH = ROOT / "webots" / "assets" / "products" / "catalog.json"
PRODUCTS_CACHE_DIR = ROOT / "webots" / "assets" / "products_cache"

# Плотность для оценки массы товаров из произвольной директории (нет
# паспортных данных) — номинал для лёгкого короба/пластика, не измерение.
NOMINAL_DENSITY_KG_M3 = 400.0
MASS_MIN_KG, MASS_MAX_KG = 0.05, 15.0
# Фиксированная палитра для товаров без цвета в метаданных — назначается по
# кругу в порядке появления, детерминированно между прогонами.
COLOR_PALETTE = (
    (0.15, 0.42, 0.82), (0.62, 0.42, 0.20), (0.48, 0.30, 0.15),
    (0.20, 0.62, 0.42), (0.68, 0.64, 0.52), (0.14, 0.50, 0.82),
    (0.52, 0.22, 0.55), (0.86, 0.86, 0.82), (0.76, 0.28, 0.16),
    (0.90, 0.55, 0.10), (0.30, 0.75, 0.30),
)

PRODUCT_TEMPLATE = """Product {{
  translation {x:.6f} {y:.6f} {z:.6f}
  name "{name}"
  visualUrl [ "{visual_url}" ]
  collisionSize {cx:.7f} {cy:.7f} {cz:.7f}
  collisionCenter {ox:.7f} {oy:.7f} {oz:.7f}
  baseColor {r:.5f} {g:.5f} {b:.5f}
  roughness 0.58
  metalness 0
  mass {mass:.5f}
}}"""


def _prepare_from_stl(path: Path, cache_dir: Path) -> dict:
    """Метаданные Product из сырого STL: посадка на ленту + масштаб мм->м.

    Кеш на диске ключуется по имени файла + хешу полного пути (файлы с
    одинаковым именем в разных поддиректориях не должны схлопнуться в один
    кеш). Единицы исходного STL — миллиметры, как и везде в проекте
    (см. ``simcv/meshio.py``).
    """
    key = f"{path.stem}_{hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]}"
    visual_path = cache_dir / key / "visual.stl"
    if visual_path.exists():
        mesh = meshio.load_mesh(visual_path)
    else:
        mesh = meshio.load_mesh(path)
        mesh = meshio.rest_on_conveyor(mesh)
        mesh.apply_scale(0.001)
        visual_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(visual_path)
    bounds = np.asarray(mesh.bounds, dtype=float)
    size = bounds[1] - bounds[0]
    center = 0.5 * (bounds[0] + bounds[1])
    try:
        volume = abs(float(mesh.volume))
        if not math.isfinite(volume) or volume <= 0.0:
            raise ValueError("вырожденный объём")
        mass = NOMINAL_DENSITY_KG_M3 * volume
    except Exception:
        mass = 0.5
    mass = min(MASS_MAX_KG, max(MASS_MIN_KG, mass))
    return {
        "key": key,
        "visual_url": f"../assets/products_cache/{key}/visual.stl",
        "collision_size": size,
        "collision_center": center,
        "mass_kg": mass,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--sequence",
        help="слаги товаров через запятую, по кругу (см. catalog.json)",
    )
    source.add_argument(
        "--products-dir",
        help="директория с произвольными STL вместо catalog.json (см. докстринг модуля)",
    )
    parser.add_argument("--interval", type=float, default=12.0, help="с между спаунами")
    parser.add_argument("--count", type=int, default=5, help="всего спаунов, потом остановиться")
    parser.add_argument("--spawn-x", type=float, default=-4.0, help="мировая X точки появления")
    parser.add_argument("--spawn-y", type=float, default=0.0, help="мировая Y точки появления")
    parser.add_argument(
        "--spawn-z", type=float, default=0.164,
        help="мировая Z нижней точки товара; 0.164 даёт падение 50 мм на ленту",
    )
    parser.add_argument(
        "--start-delay", type=float, default=0.5,
        help="пауза перед первым товаром, с",
    )
    return parser.parse_args()


class ProductSpawner:
    def __init__(self) -> None:
        self.args = parse_args()
        self.stl_sequence: list[Path] | None = None
        self.sequence: list[str] | None = None
        self.catalog: dict | None = None
        self._prepared_cache: dict[Path, dict] = {}

        # Директорию можно задать снаружи, не правя .wbt — так один мир
        # mvp_custom.wbt годится для ЛЮБОГО датасета (см. run.py --products-dir).
        products_dir_arg = os.environ.get(
            "SIMCV_WEBOTS_PRODUCTS_DIR", self.args.products_dir
        )
        if products_dir_arg:
            products_dir = Path(products_dir_arg).expanduser()
            if not products_dir.is_absolute():
                products_dir = ROOT / products_dir
            self.stl_sequence = sorted(
                p for p in products_dir.rglob("*")
                if p.suffix.lower() == ".stl"
            )
            if not self.stl_sequence:
                raise ValueError(f"в {products_dir} не найдено STL-файлов")
        else:
            sequence = os.environ.get(
                "SIMCV_WEBOTS_SPAWN_SEQUENCE", self.args.sequence
            )
            self.sequence = [s.strip() for s in sequence.split(",") if s.strip()]
            if not self.sequence:
                raise ValueError("последовательность товаров пуста")
            self.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            for slug in self.sequence:
                if slug not in self.catalog:
                    raise KeyError(f"{slug!r} отсутствует в {CATALOG_PATH}")

        count = os.environ.get("SIMCV_WEBOTS_SPAWN_COUNT")
        self.spawn_count = (
            max(0, int(count)) if count is not None else self.args.count
        )
        # Интервал подачи можно задать снаружи, не правя .wbt — тем же
        # способом, что последовательность и количество (см. scripts/webots/
        # run.py --interval). Плотность потока это параметр опыта, а не
        # свойство стенда.
        interval = os.environ.get("SIMCV_WEBOTS_SPAWN_INTERVAL")
        self.spawn_interval = (
            max(0.0, float(interval)) if interval is not None
            else float(self.args.interval)
        )

        self.robot = Supervisor()
        self.time_step = int(self.robot.getBasicTimeStep())
        self.children = self.robot.getRoot().getField("children")

        self.spawned = 0
        self.next_spawn_t = max(0.0, float(self.args.start_delay))
        self.known_ids: set[int] = set()
        self.tracked_nodes: list = []
        self.speed_diagnostics = (
            os.environ.get("SIMCV_WEBOTS_SPEED_DIAGNOSTICS", "0") == "1"
        )
        self._diagnostic_sim_t = float(self.robot.getTime())
        self._diagnostic_wall_t = perf_counter()

    def _spawn_next(self) -> None:
        if self.stl_sequence is not None:
            path = self.stl_sequence[self.spawned % len(self.stl_sequence)]
            meta = self._prepared_cache.get(path)
            if meta is None:
                meta = _prepare_from_stl(path, PRODUCTS_CACHE_DIR)
                self._prepared_cache[path] = meta
            slug = meta["key"]
            visual_url = meta["visual_url"]
            size, center = meta["collision_size"], meta["collision_center"]
            mass = meta["mass_kg"]
            color = COLOR_PALETTE[self.spawned % len(COLOR_PALETTE)]
        else:
            slug = self.sequence[self.spawned % len(self.sequence)]
            entry = self.catalog[slug]
            collision = entry["collision"]
            visual_url = f"../assets/products/{slug}/visual.stl"
            size, center = collision["size_m"], collision["center_m"]
            mass = entry["mass_kg"]
            color = entry["color"]

        vrml = PRODUCT_TEMPLATE.format(
            x=self.args.spawn_x,
            y=self.args.spawn_y,
            z=self.args.spawn_z,
            name=f"{slug}_{self.spawned}",
            visual_url=visual_url,
            cx=size[0], cy=size[1], cz=size[2],
            ox=center[0], oy=center[1], oz=center[2],
            r=color[0], g=color[1], b=color[2],
            mass=mass,
        )
        self.children.importMFNodeFromString(-1, vrml)
        self.spawned += 1
        print(
            f"[product_spawner] #{self.spawned}/{self.spawn_count} "
            f"slug={slug} xyz=({self.args.spawn_x:.2f}, "
            f"{self.args.spawn_y:.2f}, {self.args.spawn_z:.3f})"
        )

    def _discover_products(self) -> None:
        for index in range(self.children.getCount()):
            node = self.children.getMFNode(index)
            if node is None or node.getTypeName() != "Product":
                continue
            node_id = node.getId()
            if node_id in self.known_ids:
                continue
            self.known_ids.add(node_id)
            self.tracked_nodes.append(node)

    def _report_actual_speed(self) -> None:
        """Показать физическую скорость товаров и real-time factor Webots.

        Уставка ``LinearMotor`` измеряется в м/с, но визуальное время может
        идти медленнее модельного, а товар может проскальзывать. Поэтому для
        проверки выводятся обе независимые величины, а не скорость анимации
        звеньев ``Track``.
        """
        if not self.speed_diagnostics:
            return
        sim_now = float(self.robot.getTime())
        if sim_now - self._diagnostic_sim_t < 0.5:
            return
        wall_now = perf_counter()
        wall_dt = max(wall_now - self._diagnostic_wall_t, 1e-9)
        rtf = (sim_now - self._diagnostic_sim_t) / wall_dt
        samples = []
        for node in self.tracked_nodes:
            try:
                vx, vy, _ = node.getVelocity()[:3]
                x, y, _ = node.getPosition()
                name_field = node.getField("name")
                name = name_field.getSFString() if name_field is not None else "Product"
            except Exception:
                continue
            samples.append(
                f"{name}: |v_xy|={(vx * vx + vy * vy) ** 0.5:.3f} м/с "
                f"xy=({x:.2f},{y:.2f})"
            )
        print(
            f"[speed_diag] t_sim={sim_now:.3f} с, RTF={rtf:.2f}; "
            + ("; ".join(samples) if samples else "товаров пока нет")
        )
        self._diagnostic_sim_t = sim_now
        self._diagnostic_wall_t = wall_now

    def run(self) -> None:
        source_desc = (
            f"products-dir={len(self.stl_sequence)} STL"
            if self.stl_sequence is not None else f"sequence={self.sequence}"
        )
        print(
            f"[product_spawner] {source_desc} interval={self.spawn_interval} "
            f"count={self.spawn_count}"
        )
        while self.robot.step(self.time_step) != -1:
            self._discover_products()
            self._report_actual_speed()
            if self.spawned >= self.spawn_count:
                continue
            now = self.robot.getTime()
            if now >= self.next_spawn_t:
                self._spawn_next()
                self.next_spawn_t = now + self.spawn_interval


if __name__ == "__main__":
    ProductSpawner().run()
