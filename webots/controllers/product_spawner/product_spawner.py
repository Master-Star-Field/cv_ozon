#!/usr/bin/env python3
"""Универсальный спавнер физических товаров для миров Webots.

В штатном режиме не вмешивается в движение: служит только точкой
Supervisor-доступа для ``importMFNodeFromString``. Переиспользует данные из
``webots/assets/products/catalog.json`` (тот же каталог, который использует
``scripts/webots/prepare_assets.py`` для одно-товарных миров реконструкции),
без пересчёта размеров/масс/цветов.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from controller import Supervisor


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CATALOG_PATH = ROOT / "webots" / "assets" / "products" / "catalog.json"

PRODUCT_TEMPLATE = """Product {{
  translation {x:.6f} {y:.6f} {z:.6f}
  name "{name}"
  visualUrl [ "../assets/products/{slug}/visual.stl" ]
  collisionSize {cx:.7f} {cy:.7f} {cz:.7f}
  collisionCenter {ox:.7f} {oy:.7f} {oz:.7f}
  baseColor {r:.5f} {g:.5f} {b:.5f}
  roughness 0.58
  metalness 0
  mass {mass:.5f}
}}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence", required=True,
        help="слаги товаров через запятую, по кругу (см. catalog.json)",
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
        sequence = os.environ.get(
            "SIMCV_WEBOTS_SPAWN_SEQUENCE", self.args.sequence
        )
        self.sequence = [s.strip() for s in sequence.split(",") if s.strip()]
        if not self.sequence:
            raise ValueError("последовательность товаров пуста")
        count = os.environ.get("SIMCV_WEBOTS_SPAWN_COUNT")
        self.spawn_count = (
            max(0, int(count)) if count is not None else self.args.count
        )
        self.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        for slug in self.sequence:
            if slug not in self.catalog:
                raise KeyError(f"{slug!r} отсутствует в {CATALOG_PATH}")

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
        slug = self.sequence[self.spawned % len(self.sequence)]
        meta = self.catalog[slug]
        collision = meta["collision"]
        vrml = PRODUCT_TEMPLATE.format(
            x=self.args.spawn_x,
            y=self.args.spawn_y,
            z=self.args.spawn_z,
            name=f"{slug}_{self.spawned}",
            slug=slug,
            cx=collision["size_m"][0], cy=collision["size_m"][1], cz=collision["size_m"][2],
            ox=collision["center_m"][0], oy=collision["center_m"][1], oz=collision["center_m"][2],
            r=meta["color"][0], g=meta["color"][1], b=meta["color"][2],
            mass=meta["mass_kg"],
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
        print(
            f"[product_spawner] sequence={self.sequence} interval={self.args.interval} "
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
                self.next_spawn_t = now + self.args.interval


if __name__ == "__main__":
    ProductSpawner().run()
