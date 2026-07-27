#!/usr/bin/env python3
"""Спавнер товаров + "спасатель" застрявших на стыках лент (conveyor_sorting_mvp.wbt).

Не участвует в физике сам — служит только точкой Supervisor-доступа для
``importMFNodeFromString``. Переиспользует уже подготовленные данные из
``webots/assets/products/catalog.json`` (тот же каталог, который использует
``scripts/webots/prepare_assets.py`` для одно-товарных миров реконструкции),
без пересчёта размеров/масс/цветов.

Каждый ``ConveyorBelt`` в Webots двигает товар собственным внутренним
``Track``/``LinearMotor`` — это отдельная от соседних лент физическая
система. Даже при нахлёсте соседних лент (без бортика) товар иногда теряет
скорость точно на стыке (демпфирование ``Product.proto`` гасит её быстрее,
чем успевает включиться트рение следующей ленты) и дальше не трогается с
места, пока его не толкнёт что-то ещё. Чтобы не зависеть от точной геометрии
нахлёста, спавнер каждый шаг проверяет скорость всех известных товаров и,
если она почти нулевая, но товар находится в зоне одного из известных
сегментов линии, принудительно выставляет ему скорость этого сегмента
(``Supervisor.Node.setVelocity``) — простой и надёжный обход этого
ограничения физики, а не более точная подгонка нахлёста руками.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from controller import Supervisor


# (x_min, x_max, y_min, y_max, vx, vy) — зоны сегментов conveyor_sorting_mvp.wbt.
# Вдоль хода ленты границы взяты с запасом (накрывают стыки и нахлёсты),
# а поперёк — строго по фактической ширине ленты (0.5 м), НЕ шире: короба
# жёлобов стоят вплотную сразу за этой границей (см. TRAY_*/CollectionBin в
# мире), и попавший туда товар должен спокойно лежать неподвижно, а не
# получать принудительную скорость ленты. Скорость всех лент — 0.3 м/с.
BELT_SEGMENTS = [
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
    return parser.parse_args()


class ProductSpawner:
    def __init__(self) -> None:
        self.args = parse_args()
        self.sequence = [s.strip() for s in self.args.sequence.split(",") if s.strip()]
        if not self.sequence:
            raise ValueError("--sequence пуст")
        self.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        for slug in self.sequence:
            if slug not in self.catalog:
                raise KeyError(f"{slug!r} отсутствует в {CATALOG_PATH}")

        self.robot = Supervisor()
        self.time_step = int(self.robot.getBasicTimeStep())
        self.children = self.robot.getRoot().getField("children")

        self.spawned = 0
        self.next_spawn_t = 0.5  # небольшая пауза, чтобы мир успел стабилизироваться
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
            f"[product_spawner] #{self.spawned}/{self.args.count} "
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
            for x_min, x_max, y_min, y_max, seg_vx, seg_vy in BELT_SEGMENTS:
                if x_min <= x <= x_max and y_min <= y <= y_max:
                    node.setVelocity([seg_vx, seg_vy, 0.0, 0.0, 0.0, 0.0])
                    break

    def run(self) -> None:
        print(
            f"[product_spawner] sequence={self.sequence} interval={self.args.interval} "
            f"count={self.args.count}"
        )
        while self.robot.step(self.time_step) != -1:
            self._discover_products()
            self._rescue_stalled()
            if self.spawned >= self.args.count:
                continue
            now = self.robot.getTime()
            if now >= self.next_spawn_t:
                self._spawn_next()
                self.next_spawn_t = now + self.args.interval


if __name__ == "__main__":
    ProductSpawner().run()
