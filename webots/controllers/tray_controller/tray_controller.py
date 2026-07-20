#!/usr/bin/env python3
"""Контроллер поворотного лотка-отсекателя (SortingTray.proto).

Лоток сам следит за сценой (Supervisor): обнаруживает новые товары
(PROTO ``Product``) по мере их появления в дереве сцены, получает класс
очередного нераспознанного товара по радиоканалу от
``reconstruction_controller`` и, когда этот товар физически доезжает до
``--trigger-x``, либо взмахивает (класс входит в ``--classes``), либо
пропускает его без действия.

Порядок обнаружения товаров совпадает с порядком их появления в сцене
(спавнер добавляет их строго по одному в конец списка потомков), а тот, в
свою очередь, совпадает с порядком физического проезда — обогнать друг
друга на ленте они не могут. Поэтому N-я трансляция класса всегда relates к
N-му ещё неразмеченному обнаруженному товару, без явной идентификации.
"""
from __future__ import annotations

import argparse
from collections import deque

from controller import Supervisor


ANGLE_TOLERANCE_RAD = 0.02

# Цвет вывески = цвет соответствующего CollectionBin в мире (0xRRGGBB).
LABEL_COLORS = {
    "B": 0x3B7A57,
    "C": 0xB04033,
    "D": 0x334D8C,
}
LABEL_DEFAULT_COLOR = 0x505254


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classes", required=True,
        help="категории, на которые реагирует этот лоток, через запятую (напр. C или B,D)",
    )
    parser.add_argument(
        "--trigger-x", type=float, required=True,
        help="мировая X, на которой начинать взмах",
    )
    parser.add_argument(
        "--hold", type=float, default=0.6,
        help="сколько секунд держать лоток в развёрнутом положении",
    )
    parser.add_argument(
        "--reverse", action="store_true",
        help="товар на этом участке едет в -x (обратная прямая контура), "
             "а не в +x, как на входной ленте. Не '--direction -x': argparse "
             "принимает '-x' как отдельный флаг, а не значение опции.",
    )
    return parser.parse_args()


class TrayController:
    def __init__(self) -> None:
        self.args = parse_args()
        self.trigger_classes = {
            c.strip() for c in self.args.classes.split(",") if c.strip()
        }

        self.robot = Supervisor()
        self.time_step = int(self.robot.getBasicTimeStep())

        self.motor = self.robot.getDevice("hinge_motor")
        self.sensor = self.robot.getDevice("hinge_sensor")
        self.sensor.enable(self.time_step)
        self.receiver = self.robot.getDevice("category_receiver")
        self.receiver.enable(self.time_step)
        self._draw_label()

        self.rest_angle = 0.0
        self.deploy_angle = self.motor.getMaxPosition()
        self.motor.setPosition(self.rest_angle)

        self.known_ids: set[int] = set()
        self.pending: deque = deque()  # обнаруженные товары, класс ещё неизвестен
        self.labeled: deque = deque()  # (node, category), ждут пересечения trigger_x
        self.state = "idle"  # idle -> deploying -> holding -> retracting
        self.hold_until: float | None = None
        self.state_deadline: float | None = None

    def _sweep_timeout(self, target: float) -> float:
        """Оценка времени взмаха с большим запасом (x2 + 0.5 с).

        Нужна как страховка: если ковш физически упрётся в товар/ленту и не
        дотянет ровно до target (из-за нехватки момента), состояние не
        должно зависнуть в "deploying"/"retracting" навсегда — иначе
        "retract" (который выдаётся только при выходе из "holding") вообще
        никогда не будет вызван.
        """
        velocity = self.motor.getMaxVelocity() or 1.0
        distance = abs(target - self.sensor.getValue())
        return distance / velocity * 2.0 + 0.5

    def _draw_label(self) -> None:
        display = self.robot.getDevice("tray_label_display")
        if display is None:
            return
        label = "/".join(sorted(self.trigger_classes))
        color = LABEL_COLORS.get(label, LABEL_DEFAULT_COLOR)
        width, height = display.getWidth(), display.getHeight()
        display.setColor(color)
        display.fillRectangle(0, 0, width, height)
        display.setColor(0xFFFFFF)
        display.setFont("Arial", 64, True)
        bbox_w = 32 * len(label)
        display.drawText(label, max(0, (width - bbox_w) // 2), height // 2 - 32)

    def _discover_products(self) -> None:
        children = self.robot.getRoot().getField("children")
        for index in range(children.getCount()):
            node = children.getMFNode(index)
            if node is None or node.getTypeName() != "Product":
                continue
            node_id = node.getId()
            if node_id in self.known_ids:
                continue
            self.known_ids.add(node_id)
            self.pending.append(node)

    def _consume_broadcasts(self) -> None:
        while self.receiver.getQueueLength() > 0:
            category = self.receiver.getString()
            self.receiver.nextPacket()
            if self.pending:
                node = self.pending.popleft()
                self.labeled.append((node, category))

    def _update_sweep(self, now: float) -> None:
        if self.state == "deploying":
            reached = abs(self.sensor.getValue() - self.deploy_angle) <= ANGLE_TOLERANCE_RAD
            timed_out = self.state_deadline is not None and now >= self.state_deadline
            if reached or timed_out:
                self.state = "holding"
                self.hold_until = now + self.args.hold
        elif self.state == "holding":
            if self.hold_until is not None and now >= self.hold_until:
                self.motor.setPosition(self.rest_angle)
                self.state = "retracting"
                self.state_deadline = now + self._sweep_timeout(self.rest_angle)
        elif self.state == "retracting":
            reached = abs(self.sensor.getValue() - self.rest_angle) <= ANGLE_TOLERANCE_RAD
            timed_out = self.state_deadline is not None and now >= self.state_deadline
            if reached or timed_out:
                self.state = "idle"

    def run(self) -> None:
        print(
            f"[tray_controller] classes={sorted(self.trigger_classes)} "
            f"trigger_x={self.args.trigger_x}"
        )
        while self.robot.step(self.time_step) != -1:
            now = self.robot.getTime()
            self._discover_products()
            self._consume_broadcasts()
            self._update_sweep(now)

            if self.state != "idle" or not self.labeled:
                continue
            node, category = self.labeled[0]
            position = node.getPosition()
            if self.args.reverse:
                crossed = position[0] <= self.args.trigger_x
            else:
                crossed = position[0] >= self.args.trigger_x
            if not crossed:
                continue
            self.labeled.popleft()
            if category in self.trigger_classes:
                print(f"[tray_controller x={self.args.trigger_x}] класс={category} -> взмах")
                self.motor.setPosition(self.deploy_angle)
                self.state = "deploying"
                self.state_deadline = now + self._sweep_timeout(self.deploy_angle)
            else:
                print(f"[tray_controller x={self.args.trigger_x}] класс={category} -> пропуск")


if __name__ == "__main__":
    TrayController().run()
