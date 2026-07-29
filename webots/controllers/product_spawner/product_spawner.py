#!/usr/bin/env python3
"""Универсальный спавнер физических товаров для миров Webots.

В штатном режиме не вмешивается в движение: служит только точкой
Supervisor-доступа для ``importMFNodeFromString``. Переиспользует данные из
``webots/assets/products/catalog.json`` (тот же каталог, который использует
``scripts/webots/prepare_assets.py`` для одно-товарных миров реконструкции),
без пересчёта размеров/масс/цветов.

Флаг ``--rescue-legacy-loop`` оставлен только для старого демонстрационного
``conveyor_sorting_mvp.wbt``. Новый физический MVP его не включает: стыки
полотен закрыты рассчитанными переходами, а скорость задаёт нативный
``Track`` с ``LinearMotor``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from controller import Supervisor


# (x_min, x_max, y_min, y_max, vx, vy) — зоны сегментов conveyor_sorting_mvp.wbt.
# Вдоль хода ленты границы взяты с запасом (накрывают стыки и нахлёсты),
# а поперёк — строго по фактической ширине ленты (0.5 м), НЕ шире: короба
# жёлобов стоят вплотную сразу за этой границей (см. TRAY_*/CollectionBin в
# мире), и попавший туда товар должен спокойно лежать неподвижно, а не
# получать принудительную скорость ленты. Скорость всех лент — 0.3 м/с.
LEGACY_BELT_SEGMENTS = [
    (-0.5, 8.6, 0.75, 1.25, 0.3, 0.0),    # входная лента + зона анализа + верхняя прямая (y=1.0, +x)
    (7.85, 8.35, -1.6, 1.5, 0.0, -0.3),   # правая перемычка (x=8.1, -y)
    (3.6, 8.6, -1.35, -0.85, -0.3, 0.0),  # нижняя прямая, обратный ход (y=-1.1, -x)
    (3.85, 4.35, -1.6, 1.5, 0.0, 0.3),    # левая перемычка (x=4.1, +y)
]
STALL_SPEED_MS = 0.05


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
    parser.add_argument(
        "--rescue-legacy-loop", action="store_true",
        help="включить старую коррекцию скорости только для conveyor_sorting_mvp.wbt",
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

    def _rescue_stalled(self) -> None:
        for node in self.tracked_nodes:
            velocity = node.getVelocity()
            vx, vy = velocity[0], velocity[1]
            if (vx * vx + vy * vy) ** 0.5 >= STALL_SPEED_MS:
                continue
            x, y, _ = node.getPosition()
            for x_min, x_max, y_min, y_max, seg_vx, seg_vy in LEGACY_BELT_SEGMENTS:
                if x_min <= x <= x_max and y_min <= y <= y_max:
                    node.setVelocity([seg_vx, seg_vy, 0.0, 0.0, 0.0, 0.0])
                    break

    def run(self) -> None:
        print(
            f"[product_spawner] sequence={self.sequence} interval={self.args.interval} "
            f"count={self.spawn_count}"
        )
        while self.robot.step(self.time_step) != -1:
            self._discover_products()
            if self.args.rescue_legacy_loop:
                self._rescue_stalled()
            if self.spawned >= self.spawn_count:
                continue
            now = self.robot.getTime()
            if now >= self.next_spawn_t:
                self._spawn_next()
                self.next_spawn_t = now + self.args.interval


if __name__ == "__main__":
    ProductSpawner().run()
