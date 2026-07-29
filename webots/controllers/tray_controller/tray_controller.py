#!/usr/bin/env python3
"""Контроллер поворотного лотка-отсекателя (SortingTray.proto).

В непрерывном MVP reconstruction_controller передаёт класс вместе со временем
начала/конца лазерного сканирования, длиной товара и скоростью ленты. Лоток
рассчитывает момент закрытия по этим измерениям и фактической координате
собственной оси. Поза и меш товара для такого запуска не используются.

Строковое сообщение только с категорией сохранено для старых демонстрационных
миров: в этом режиме контроллер использует положение физического Product.

Порядок обнаружения товаров совпадает с порядком их появления в сцене
(спавнер добавляет их строго по одному в конец списка потомков), а тот, в
свою очередь, совпадает с порядком физического проезда — обогнать друг
друга на ленте они не могут. Поэтому N-я трансляция класса всегда
соответствует N-му ещё неразмеченному обнаруженному товару, без явной
идентификации.
"""
from __future__ import annotations

import argparse
from collections import deque
import json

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
        "--trigger-x", type=float, default=None,
        help=(
            "координата X срабатывания; если не задана, берётся фактическая "
            "координата оси лотка"
        ),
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
    parser.add_argument(
        "--reference-def", default=None,
        help="DEF системы, относительно которой задан trigger-x",
    )
    parser.add_argument(
        "--lead-margin", type=float, default=0.08,
        help="запас до прихода передней кромки товара, с",
    )
    parser.add_argument(
        "--tail-margin", type=float, default=0.12,
        help="запас после прохождения задней кромки товара, с",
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
        self.reference_node = (
            self.robot.getFromDef(self.args.reference_def)
            if self.args.reference_def else None
        )
        if self.args.reference_def and self.reference_node is None:
            raise RuntimeError(
                f"Не найден опорный DEF {self.args.reference_def!r}"
            )
        self.self_node = self.robot.getSelf()
        if self.args.trigger_x is not None:
            self.trigger_x = float(self.args.trigger_x)
        elif self.reference_node is None:
            self.trigger_x = float(self.self_node.getPosition()[0])
        else:
            self.trigger_x = float(
                self.self_node.getPose(self.reference_node)[3]
            )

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
        self.scheduled: deque = deque()  # команды по лазерному времени
        self.state = "idle"  # idle -> deploying -> holding -> retracting
        self.hold_until: float | None = None
        self.state_deadline: float | None = None
        self.active_retract_at: float | None = None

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
            message = self.receiver.getString()
            self.receiver.nextPacket()
            event = None
            try:
                decoded = json.loads(message)
                if (
                    isinstance(decoded, dict)
                    and decoded.get("type") == "laser_decision"
                ):
                    event = decoded
            except (json.JSONDecodeError, TypeError):
                pass

            if event is not None:
                # Оба лотка получают одну трансляцию. Удаление соответствующего
                # Product из очереди нужно только для совместимости со
                # следующими строковыми сообщениями; график движения строится
                # исключительно по лазерным данным.
                if self.pending:
                    self.pending.popleft()
                self._schedule_laser_event(event)
                continue

            category = message
            if self.pending:
                node = self.pending.popleft()
                # Товар чужой категории может быть снят предыдущим лотком и
                # никогда физически не пересечь trigger этого контроллера.
                # Держать его в голове FIFO нельзя: он навсегда заблокирует
                # все следующие товары. До координаты ждём только собственные
                # категории, для которых действительно нужен взмах.
                if category in self.trigger_classes:
                    self.labeled.append((node, category))
                else:
                    print(
                        f"[tray_controller x={self.trigger_x}] "
                        f"класс={category} -> не мой маршрут"
                    )

    def _schedule_laser_event(self, event: dict) -> None:
        category = str(event.get("category", ""))
        if category not in self.trigger_classes:
            print(
                f"[tray_controller x={self.trigger_x}] "
                f"класс={category} -> не мой маршрут"
            )
            return
        try:
            scan_ended = float(event["scan_ended_s"])
            length_m = max(0.0, float(event["length_mm"]) * 0.001)
            speed_m_s = abs(float(event["speed_mm_s"])) * 0.001
            laser_x = float(event["laser_x_m"])
            direction = float(event["direction"])
        except (KeyError, TypeError, ValueError) as exc:
            print(f"[tray_controller] неполное лазерное сообщение: {exc}")
            return
        if speed_m_s <= 0.0 or direction == 0.0:
            print("[tray_controller] нулевая скорость или направление линии")
            return
        direction = 1.0 if direction > 0.0 else -1.0
        distance_m = direction * (self.trigger_x - laser_x)
        if distance_m <= 0.0:
            print(
                f"[tray_controller x={self.trigger_x}] точка срабатывания "
                "находится до лазера по ходу линии"
            )
            return

        sweep_time = (
            abs(self.deploy_angle - self.rest_angle)
            / max(float(self.motor.getMaxVelocity()), 1e-6)
        )
        leading_arrival = (
            scan_ended + max(0.0, distance_m - length_m) / speed_m_s
        )
        deploy_at = (
            leading_arrival - sweep_time - max(0.0, self.args.lead_margin)
        )
        trailing_arrival = scan_ended + distance_m / speed_m_s
        retract_at = trailing_arrival + max(0.0, self.args.tail_margin)
        self.scheduled.append({
            "category": category,
            "deploy_at": deploy_at,
            "retract_at": retract_at,
            "leading_arrival": leading_arrival,
            "distance_m": distance_m,
            "length_m": length_m,
        })
        print(
            f"[tray_controller x={self.trigger_x}] класс={category}, "
            f"L={length_m:.3f} м, путь={distance_m:.3f} м, "
            f"закрытие={deploy_at:.3f} с, хвост={retract_at:.3f} с"
        )

    def _update_sweep(self, now: float) -> None:
        if self.state == "deploying":
            reached = abs(self.sensor.getValue() - self.deploy_angle) <= ANGLE_TOLERANCE_RAD
            timed_out = self.state_deadline is not None and now >= self.state_deadline
            if reached or timed_out:
                self.state = "holding"
                self.hold_until = (
                    max(now, self.active_retract_at)
                    if self.active_retract_at is not None
                    else now + self.args.hold
                )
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
                self.active_retract_at = None

    def _start_scheduled_sweep(self, now: float) -> bool:
        """Запустить готовую команду; вернуть True, если очередь обработана."""
        while self.scheduled:
            command = self.scheduled[0]
            if now >= command["retract_at"]:
                self.scheduled.popleft()
                print(
                    f"[tray_controller x={self.trigger_x}] "
                    f"окно класса {command['category']} пропущено на "
                    f"{now - command['retract_at']:.3f} с"
                )
                continue
            if now < command["deploy_at"]:
                return True
            self.scheduled.popleft()
            self.active_retract_at = float(command["retract_at"])
            self.motor.setPosition(self.deploy_angle)
            self.state = "deploying"
            self.state_deadline = now + self._sweep_timeout(self.deploy_angle)
            print(
                f"[tray_controller x={self.trigger_x}] "
                f"закрытие по лазеру, опоздание="
                f"{max(0.0, now - command['deploy_at']):.3f} с"
            )
            return True
        return False

    def _product_x(self, node) -> float:
        """Вернуть X товара в системе линии или в мировых координатах."""
        if self.reference_node is None:
            return float(node.getPosition()[0])
        pose = node.getPose(self.reference_node)
        return float(pose[3])

    def run(self) -> None:
        print(
            f"[tray_controller] classes={sorted(self.trigger_classes)} "
            f"trigger_x={self.trigger_x} "
            f"reference={self.args.reference_def or 'world'}"
        )
        while self.robot.step(self.time_step) != -1:
            now = self.robot.getTime()
            self._discover_products()
            self._consume_broadcasts()
            self._update_sweep(now)

            if self.state != "idle":
                continue
            if self._start_scheduled_sweep(now):
                continue
            if not self.labeled:
                continue
            node, category = self.labeled[0]
            product_x = self._product_x(node)
            if self.args.reverse:
                crossed = product_x <= self.trigger_x
            else:
                crossed = product_x >= self.trigger_x
            if not crossed:
                continue
            self.labeled.popleft()
            print(f"[tray_controller x={self.trigger_x}] класс={category} -> взмах")
            self.motor.setPosition(self.deploy_angle)
            self.state = "deploying"
            self.state_deadline = now + self._sweep_timeout(self.deploy_angle)


if __name__ == "__main__":
    TrayController().run()
