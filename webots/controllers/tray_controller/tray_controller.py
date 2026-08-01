#!/usr/bin/env python3
"""Контроллер поворотного лотка-отсекателя (MvpSortingTray.proto).

В непрерывном MVP лоток получает от reconstruction_controller категорию,
время скана, измеренные длину/ширину товара и скорость ленты. Раньше
контроллер по этим числам заранее ВЫЧИСЛЯЛ момент взмаха и держал ковш
неподвижно весь ход (см. git-историю и docs/tray_activation_algorithm.md,
разделы 3–4 в старой редакции) — открытый цикл без обратной связи, никак не
управлявший итоговым положением товара поперёк принимающей дорожки.

Теперь, если экземпляр сконфигурирован геометрией принимающей дорожки
(``--target-x``/``--target-y-near``/``--target-y-far``/``--target-direction``),
контроллер следит за РЕАЛЬНОЙ позой конкретного товара (Supervisor) и каждые
``CONTROL_PERIOD_S`` пересчитывает траекторию угла ковша через
``simcv.tray_planner`` (геометрический MPC): дешёвый 2D-прогон + перебор
дискретной сетки параметров, исполняется только небольшой префикс плана,
на следующем такте план пересчитывается по новому измерению. Если ни один
вариант не даёт гарантированного попадания контура товара в безопасную зону
дорожки — контроллер откатывается на старое консервативное поведение
(полный взмах до упора), а не выбирает формально лучший, но небезопасный
вариант.

Если геометрия дорожки не задана (старые миры, не обновлённые под новый
протокол) — поведение как раньше: полный взмах по факту пересечения
``trigger_x`` реальным положением товара, с фиксированной выдержкой
``--hold``. Строковый протокол (только категория, без лазерных данных, для
самых старых демо-миров) не менялся вовсе.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from controller import Supervisor


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simcv import geometry, tray_planner
from simcv.meshio import load_mesh
from simcv.tray_planner import CONTROL_PERIOD_S


ANGLE_TOLERANCE_RAD = 0.02
TRAY_MESH_PATH = ROOT / "webots" / "assets" / "conveyors" / "mvp" / "covsh_less_m.stl"

# Число угловых секторов, на которые разбивается вогнутый контур ковша
# (geometry.convex_angular_segments_2d) — см. SortingNode.tray_polygon_local
# и docs/tray_activation_algorithm.md. Компромисс между геометрической
# точностью и бюджетом CONTROL_PERIOD_S: 10 секторов дают площадь ~95% от
# истинного силуэта ковша (замерено на covsh_less_m.stl, против ~1000% у
# одной выпуклой оболочки всей формы), но SAT на каждый сегмент отдельно при
# 10 секторах не укладывается в такт; 5 секторов — ~130% (всё ещё на порядок
# точнее одной оболочки) и укладываются в бюджет — см. MAX_ROLLOUT_STEPS/
# n_samples в simcv/tray_planner.py и scripts/benchmarks/tray_planner_products.py.
TRAY_N_SEGMENTS = 5

# Множитель честного времени взмаха для t_max — ДОЛЖЕН совпадать с тем, что
# tray_planner.plan() использует внутри по умолчанию (сейчас 1.3×), иначе
# ENGAGE_LEAD_S (ниже) снова рассинхронизируется с реальным окном rollout —
# см. docs/tray_activation_algorithm.md, раздел про баг t_max↔max_steps.
_T_MAX_MULTIPLIER = 1.3

# Окно вдоль исходной (главной) ленты вокруг лотка — для SortingNode.
# source_x_range (диагностика «застрял в стыке», не критерий качества).
SOURCE_X_WINDOW_M = 1.5

# Порог «ковш реально движется» при оценке достижимой скорости по датчику
# шарнира (см. _update_achievable_omega). Ниже него такт считается простоем
# и в оценку не идёт, иначе ожидание момента взмаха занижало бы её.
# Доля от паспортной скорости привода, а не абсолютное число — чтобы при
# другом моторе не пересматривать константу.
OMEGA_OBSERVE_MIN_FRACTION = 0.05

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
        help="сколько секунд держать лоток в развёрнутом положении "
             "(строковый протокол и откат MPC на полный взмах)",
    )
    parser.add_argument(
        "--reverse", action="store_true",
        help="товар на этом участке едет в -x (обратная прямая контура), "
             "а не в +x, как на входной ленте. Не '--direction -x': argparse "
             "принимает '-x' как отдельный флаг, а не значение опции.",
    )
    parser.add_argument(
        "--reference-def", default=None,
        help="DEF системы, относительно которой заданы trigger-x/target-*",
    )
    parser.add_argument(
        "--tail-margin", type=float, default=0.15,
        help="запас хода (м) после пересечения trigger_x перед отводом ковша",
    )
    parser.add_argument(
        "--target-x", type=float, default=None,
        help="X оси принимающей дорожки (система --reference-def); "
             "вместе с --target-y-near/--target-y-far включает геометрический MPC",
    )
    parser.add_argument(
        "--target-y-near", type=float, default=None,
        help="Y ближнего (к главной ленте) конца принимающей дорожки",
    )
    parser.add_argument(
        "--target-y-far", type=float, default=None,
        help="Y дальнего конца принимающей дорожки",
    )
    parser.add_argument(
        "--target-direction", type=float, default=1.0,
        help="знак скорости принимающей дорожки вдоль Y (+1 или -1)",
    )
    parser.add_argument(
        "--source-y", type=float, default=None,
        help="Y исходной (главной) ленты (система --reference-def); "
             "нужна геометрическому MPC для события «застрял в стыке»",
    )
    parser.add_argument(
        "--safe-margin", type=float, default=0.03,
        help="запас (м) от края полотна принимающей дорожки внутрь безопасной зоны",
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

        tray_pose = (
            self.self_node.getPose(self.reference_node)
            if self.reference_node is not None else None
        )
        if self.args.trigger_x is not None:
            self.trigger_x = float(self.args.trigger_x)
        elif tray_pose is None:
            self.trigger_x = float(self.self_node.getPosition()[0])
        else:
            self.trigger_x = float(tray_pose[3])

        self.motor = self.robot.getDevice("hinge_motor")
        self.sensor = self.robot.getDevice("hinge_sensor")
        self.sensor.enable(self.time_step)
        self.receiver = self.robot.getDevice("category_receiver")
        self.receiver.enable(self.time_step)
        self._draw_label()

        self.rest_angle = 0.0
        self.deploy_angle = self.motor.getMaxPosition()
        self.motor.setPosition(self.rest_angle)

        self.sorting_node, self.belt_speed_m_s = self._build_sorting_node(tray_pose)

        # "Когда уже пора начинать дорогой MPC" (переход tracking ->
        # engaging) — ДОЛЖНО укладываться в окно, которое сам rollout
        # реально может просимулировать (t_max + TRAVEL_BUFFER_S, та же
        # формула, что tray_planner.plan() использует внутри по умолчанию),
        # иначе первые такты engaging планируют по товару, который физически
        # не может доехать в пределах rollout — план для них по построению
        # бессмысленный (см. docs/tray_activation_algorithm.md, раздел про
        # этот баг: устаревшая независимая константа ENGAGE_LEAD_S=3.0 давала
        # видимость «дёргания» на первых тактах, отдельно от честной
        # рассинхронизации t_max/max_steps).
        if self.sorting_node is not None:
            reachable_window_s = (
                _T_MAX_MULTIPLIER * self._motion_time(self.deploy_angle - self.rest_angle)
                + tray_planner.TRAVEL_BUFFER_S
            )
            self.engage_lead_s = 0.9 * reachable_window_s
        else:
            self.engage_lead_s = 0.0
        # Сколько тактов подряд без допустимого плана считать окончательным
        # отказом. Выводится из того же окна сближения, а не задаётся числом:
        # дольше, чем товар вообще находится в зоне досягаемости, ждать
        # бессмысленно. +1 такт — чтобы граничный случай не срабатывал раньше
        # последней реальной попытки.
        self.max_infeasible_ticks = int(self.engage_lead_s / CONTROL_PERIOD_S) + 1

        self.known_ids: set[int] = set()
        self.pending: deque = deque()   # обнаруженные товары, класс ещё неизвестен
        self.labeled: deque = deque()   # (node, category) — строковый протокол и откат без geometry
        self.tracked: deque = deque()   # {"node", "contour"} — геометрический MPC
        self.active_item: dict | None = None
        self.next_plan_t = 0.0

        # Адаптация к реальной нагрузке по датчику шарнира (см.
        # _update_achievable_omega) — сбрасывается на каждый новый активный
        # товар (см. run(), переход idle -> tracking).
        self._omega_observed = 0.0
        self._last_angle_sample: tuple[float, float] | None = None
        # Последняя РЕАЛЬНО отправленная мотору уставка (после ограничения
        # скорости в _rate_limit_command).
        self._last_commanded_angle: float | None = None
        # Сколько тактов подряд планировщик не находит допустимого плана —
        # см. _update_engaging / max_infeasible_ticks.
        self._infeasible_streak = 0

        self.state = "idle"
        # idle -> tracking -> engaging -> retracting -> idle   (геометрический MPC)
        # idle -> deploying -> holding -> retracting -> idle   (строковый протокол и откат)
        self.hold_until: float | None = None
        self.state_deadline: float | None = None
        self.active_retract_at: float | None = None

        self.planner_view = None
        self.show_planner_view = (
            os.environ.get("SIMCV_WEBOTS_RECON_WINDOW", "1") != "0"
        )

    # --- Геометрия -----------------------------------------------------

    def _build_sorting_node(self, tray_pose):
        """Собрать SortingNode из controllerArgs + фактической геометрии.

        Возвращает (None, None), если геометрия дорожки не задана —
        контроллер тогда работает по старой схеме (см. docstring модуля).
        """
        have_target = (
            self.args.target_x is not None
            and self.args.target_y_near is not None
            and self.args.target_y_far is not None
            and self.args.source_y is not None
        )
        if not have_target or self.reference_node is None or tray_pose is None:
            return None, None

        metadata = {}
        custom_data_field = self.reference_node.getField("customData")
        if custom_data_field is not None:
            try:
                decoded = json.loads(custom_data_field.getSFString() or "{}")
                if isinstance(decoded, dict):
                    metadata = decoded
            except (json.JSONDecodeError, TypeError):
                pass
        try:
            speed_m_s = abs(float(metadata["speed_m_s"]))
            belt_width_m = float(metadata["belt_width_m"])
            transport_direction = float(metadata.get("transport_direction", 1.0))
        except (KeyError, TypeError, ValueError):
            print(
                "[tray_controller] нет speed_m_s/belt_width_m в customData "
                f"{self.args.reference_def!r} — геометрический MPC отключён, "
                "используется откат на полный взмах"
            )
            return None, None

        tray_yaw = math.atan2(tray_pose[4], tray_pose[0])
        tray_pivot = (float(tray_pose[3]), float(tray_pose[7]))

        mesh = load_mesh(TRAY_MESH_PATH)
        # Локальное начало координат меша PROTO совпадает с осью шарнира
        # (pivot=(0,0) в этой же системе) — стандартная договорённость для
        # Webots PROTO с HingeJoint, геометрия задаётся относительно якоря.
        segments = geometry.convex_angular_segments_2d(
            mesh.vertices[:, :2], pivot=np.zeros(2), n_segments=TRAY_N_SEGMENTS,
        )
        c, s = math.cos(tray_yaw), math.sin(tray_yaw)
        rot = np.array([[c, -s], [s, c]])
        tray_polygon_local = [seg @ rot.T for seg in segments]

        source_velocity = (transport_direction * speed_m_s, 0.0)
        target_velocity = (0.0, self.args.target_direction * speed_m_s)

        node = tray_planner.SortingNode(
            target_centerline_x=float(self.args.target_x),
            target_y_range=(float(self.args.target_y_near), float(self.args.target_y_far)),
            source_centerline_y=float(self.args.source_y),
            source_x_range=(
                tray_pivot[0] - SOURCE_X_WINDOW_M, tray_pivot[0] + SOURCE_X_WINDOW_M,
            ),
            belt_width_m=belt_width_m,
            safe_margin_m=float(self.args.safe_margin),
            tray_pivot=tray_pivot,
            tray_polygon_local=tray_polygon_local,
            angle_limits=(self.rest_angle, self.deploy_angle),
            target_velocity=target_velocity,
            source_velocity=source_velocity,
            angular_rate_max=float(self.motor.getMaxVelocity()),
            angular_acceleration=float(self.motor.getAcceleration()),
        )
        return node, speed_m_s

    def _motion_time(self, distance: float) -> float:
        """Честное время взмаха мотора на угол `distance` (рад).

        Формула — ``simcv.tray_planner.motion_time`` (единый источник:
        тем же способом её проверяет офлайн-бенчмарк
        ``scripts/benchmarks/tray_planner_products.py`` без Webots).
        """
        return tray_planner.motion_time(
            distance, self.motor.getMaxVelocity(), self.motor.getAcceleration(),
        )

    def _sweep_timeout(self, target: float) -> float:
        """Оценка времени взмаха с большим запасом (x2 + 0.5 с).

        Нужна как страховка: если ковш физически упрётся в товар/ленту и не
        дотянет ровно до target (из-за нехватки момента), состояние не
        должно зависнуть в "deploying"/"retracting" навсегда — иначе
        "retract" (который выдаётся только при выходе из "holding") вообще
        никогда не будет вызван.
        """
        distance = abs(target - self.sensor.getValue())
        return self._motion_time(distance) * 2.0 + 0.5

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
                node = self.pending.popleft() if self.pending else None
                self._handle_laser_event(event, node)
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

    def _handle_laser_event(self, event: dict, node) -> None:
        category = str(event.get("category", ""))
        if category not in self.trigger_classes:
            print(
                f"[tray_controller x={self.trigger_x}] "
                f"класс={category} -> не мой маршрут"
            )
            return
        if node is None:
            print(
                f"[tray_controller x={self.trigger_x}] "
                f"класс={category}: нет узла товара в очереди обнаружения"
            )
            return
        if self.sorting_node is None:
            # Геометрия дорожки не задана — старое поведение: полный взмах
            # по факту пересечения trigger_x реальным положением товара.
            self.labeled.append((node, category))
            return
        try:
            contour_m = np.asarray(event["contour_mm"], dtype=float) * 0.001
            if contour_m.ndim != 2 or contour_m.shape[0] < 3 or contour_m.shape[1] != 2:
                raise ValueError(
                    f"contour_mm: ожидался массив (M>=3,2), получено {contour_m.shape}"
                )
        except (KeyError, TypeError, ValueError) as exc:
            print(f"[tray_controller] неполное лазерное сообщение: {exc}")
            return
        self.tracked.append({"node": node, "contour": contour_m})
        print(
            f"[tray_controller x={self.trigger_x}] класс={category}, "
            f"контур из {len(contour_m)} вершин -> слежение"
        )

    # --- Живая поза товара ----------------------------------------------

    def _product_x(self, node) -> float:
        """Вернуть X товара в системе линии или в мировых координатах."""
        if self.reference_node is None:
            return float(node.getPosition()[0])
        pose = node.getPose(self.reference_node)
        return float(pose[3])

    def _product_state(self, node, contour: np.ndarray) -> tray_planner.ProductState:
        """Полная 2D-поза товара (x, y, yaw) в системе self.reference_node."""
        pose = node.getPose(self.reference_node)
        yaw = math.atan2(pose[4], pose[0])
        return tray_planner.ProductState(
            center=(float(pose[3]), float(pose[7])), yaw=yaw, contour=contour,
        )

    def _distance_to_trigger(self, product_x: float) -> float:
        """Путь (м) до пересечения trigger_x: >0 — ещё едет, <=0 — уже прошёл."""
        if self.args.reverse:
            return product_x - self.trigger_x
        return self.trigger_x - product_x

    # --- Геометрический MPC ----------------------------------------------

    def _update_tracking(self, now: float) -> None:
        assert self.active_item is not None
        product_x = self._product_x(self.active_item["node"])
        distance = self._distance_to_trigger(product_x)
        horizon_distance = self.engage_lead_s * max(self.belt_speed_m_s, 1e-6)
        if distance <= horizon_distance:
            self.state = "engaging"
            self.next_plan_t = now

    def _update_achievable_omega(self, now: float) -> None:
        """Оценить фактически достижимую скорость хода по датчику шарнира.

        Заменяет прежнюю схему ``B_hat``/``response_gain``, которая пыталась
        вывести отклик товара из изменения ЕГО позы — и ловила снос лентой
        вместо эффекта контакта, требуя вдобавок подбора нормировки.

        Здесь измерение прямое: если привод нагружен (тяжёлый товар,
        упирается), фактический угол отстаёт от поданной уставки, и
        наблюдаемая |dφ/dt| падает. Это и есть искомая величина — никакой
        массы, трения и товар-специфичных коэффициентов знать не нужно.
        Берём максимум наблюдённого за текущий товар (устойчивее к
        отдельному такту, когда ковш просто ещё не начал двигаться) и
        сглаживаем, чтобы одиночный выброс не задирал оценку.
        """
        angle = float(self.sensor.getValue())
        if self._last_angle_sample is not None:
            prev_angle, prev_t = self._last_angle_sample
            span_t = now - prev_t
            if span_t > 1e-6:
                rate = abs(angle - prev_angle) / span_t
                # Учитываем только такты, когда ковш реально шёл: иначе
                # оценка занижается простоями (ожиданием момента взмаха).
                if rate > OMEGA_OBSERVE_MIN_FRACTION * self.motor.getMaxVelocity():
                    self._omega_observed = max(self._omega_observed, rate)
        self._last_angle_sample = (angle, now)

    def _achievable_omega(self) -> float:
        """Верхняя граница скорости хода для планировщика.

        Пока движения не наблюдалось — полный предел привода (иначе первый
        же план окажется искусственно урезанным). Как только появились
        наблюдения — не обещаем планировщику больше, чем привод реально
        выдал под этой нагрузкой.
        """
        limit = float(self.motor.getMaxVelocity())
        if self._omega_observed <= 0.0:
            return limit
        return min(limit, self._omega_observed)

    def _rate_limit_command(self, target_angle: float) -> float:
        """Ограничить уставку угла: не быстрее привода и НЕ НАЗАД.

        Монотонность внутри одного найденного плана гарантирует сама
        параметризация (``TrajectoryParams``), но между соседними тактами
        MPC — не гарантировала ничего: последовательность уставок могла быть
        60°→54°→63°, то есть механизм, который должен делать один ход,
        дёргался бы взад-вперёд. Здесь вводится глобальное ограничение
        ``phi_{k+1} >= phi_k`` (для хода в сторону убывания угла — наоборот),
        действующее до перехода в фазу возврата (``_start_retract`` ставит
        уставку напрямую, минуя этот метод).

        Ограничение по скорости оставлено: оно не отнимает у привода ничего
        реального (быстрее он и так не может), но не даёт уставке убегать от
        фактического положения.
        """
        max_step = self.motor.getMaxVelocity() * CONTROL_PERIOD_S
        if self._last_commanded_angle is None:
            return target_angle
        deploy_sign = 1.0 if self.deploy_angle >= self.rest_angle else -1.0
        delta = target_angle - self._last_commanded_angle
        # Запрет обратного хода в фазе взмаха.
        if delta * deploy_sign < 0.0:
            delta = 0.0
        delta = max(-max_step, min(max_step, delta))
        return self._last_commanded_angle + delta

    def _fallback_full_swing(self, now: float, distance: float) -> None:
        """Старый 5-статный автомат полного взмаха — ТОЛЬКО аварийный откат
        при исключении в ``tray_planner.plan()`` (защита от программной
        ошибки). Недостижимость плана сюда НЕ ведёт: полный взмах не является
        проверенно безопасным манёвром — живой прогон показал, что именно он
        заклинивает коробку о развёрнутый ковш (см. ``_hold_at_rest``).
        """
        self.motor.setPosition(self.deploy_angle)
        self.state = "deploying"
        self.state_deadline = now + self._sweep_timeout(self.deploy_angle)
        fallback_hold = max(0.0, distance) / max(self.belt_speed_m_s, 1e-6) + self.args.hold
        self.active_retract_at = now + fallback_hold
        self.active_item = None

    def _hold_at_rest(self) -> None:
        """Штатная реакция на недостижимость: не трогать товар вообще.

        Если планировщик не нашёл ДОПУСТИМОГО плана, любое воздействие —
        это воздействие, про которое сама модель говорит «товар не попадёт
        в безопасную зону». Держим ковш в покое и даём товару уехать по
        главной ленте (на ветку B) вместо того, чтобы толкать его наугад.
        """
        self.motor.setPosition(self.rest_angle)
        self._last_commanded_angle = self.rest_angle

    def _abort_active_item(self, reason: str) -> None:
        """Прекратить работу с текущим товаром и вернуться в idle.

        Не оставляет ковш в произвольном положении и не блокирует очередь
        следующих товаров (см. защиту от застревания).
        """
        print(
            f"[tray_controller x={self.trigger_x}] пропуск товара "
            f"(missed_sort): {reason}"
        )
        self.motor.setPosition(self.rest_angle)
        self.state = "retracting"
        self.state_deadline = (
            self.robot.getTime() + self._sweep_timeout(self.rest_angle)
        )
        self.active_item = None

    def _update_engaging(self, now: float) -> None:
        assert self.active_item is not None
        node = self.active_item["node"]
        product_x = self._product_x(node)
        distance = self._distance_to_trigger(product_x)
        if distance <= -self.args.tail_margin:
            self._start_retract(now)
            return
        if now < self.next_plan_t:
            return
        self.next_plan_t = now + CONTROL_PERIOD_S
        product = self._product_state(node, self.active_item["contour"])
        self._update_achievable_omega(now)
        try:
            result = tray_planner.plan(
                self.sorting_node, product,
                # Реально достижимая скорость хода под текущей нагрузкой
                # (датчик шарнира), а не паспортная — план не должен
                # обещать того, чего привод под этим товаром не выдаёт.
                omega_max=self._achievable_omega(),
                # Сколько времени осталось до подхода товара: верхняя
                # граница осмысленной задержки старта взмаха.
                approach_time_s=max(0.0, distance) / max(self.belt_speed_m_s, 1e-6),
                # Фактический угол шарнира — часть состояния MPC. Без него
                # модель каждый такт прогнозирует систему из угла покоя,
                # даже когда ковш физически уже развёрнут.
                current_angle=float(self.sensor.getValue()),
            )
        except Exception:
            print(
                f"[tray_controller x={self.trigger_x}] MPC: ошибка "
                "планировщика, аварийный откат на полный взмах:"
            )
            traceback.print_exc()
            self._fallback_full_swing(now, distance)
            return
        self._draw_planner_view(product, result)

        if not result.feasible:
            # Недостижимость — ОГРАНИЧЕНИЕ, а не предупреждение: не двигаем
            # ковш вообще. Часто это временно (товар ещё далеко), поэтому
            # просто ждём следующего такта; окончательный пропуск товара
            # решается по счётчику подряд-неудач ниже.
            self._infeasible_streak += 1
            self._hold_at_rest()
            if self._infeasible_streak == 1:
                print(
                    f"[tray_controller x={self.trigger_x}] MPC: допустимый "
                    f"план не найден (вынос {1000 * result.outside_distance_m:.0f} мм) "
                    "— ковш в покое, жду"
                )
            if self._infeasible_streak >= self.max_infeasible_ticks:
                self._abort_active_item(
                    f"{self._infeasible_streak} тактов подряд без допустимого плана"
                )
            return

        self._infeasible_streak = 0
        target_angle = tray_planner.angle_at(
            self.sorting_node, result.params, t=CONTROL_PERIOD_S,
        )
        commanded_angle = self._rate_limit_command(target_angle)
        self.motor.setPosition(commanded_angle)
        self._last_commanded_angle = commanded_angle
        if os.environ.get("SIMCV_TRAY_DEBUG_ANGLE"):
            import math as _math
            print(
                f"[tray_debug] distance={distance:.3f} "
                f"pos=({product.center[0]:.3f},{product.center[1]:.3f}) "
                f"target_angle_deg={_math.degrees(target_angle):.1f} "
                f"cmd_deg={_math.degrees(commanded_angle):.1f} "
                f"sweep=(t_start={result.params.t_start:.2f}с, "
                f"w={result.params.omega:.2f}рад/с, "
                f"end={_math.degrees(result.params.phi_end):.0f}°) "
                f"feasible={result.feasible} outside_mm={1000*result.outside_distance_m:.1f} "
                f"n_feas={result.diagnostics.get('n_feasible_samples')}"
            )

    def _draw_planner_view(self, product: tray_planner.ProductState, result) -> None:
        """Неблокирующее 2D-окно карты планировщика — диагностика для
        человека (``simcv.tray_viz``), как pyvista-окно 3D-реконструкции у
        ``reconstruction_controller.py``. Отключается той же переменной
        окружения (``SIMCV_WEBOTS_RECON_WINDOW=0``, см. ``scripts/webots/run.py``
        в batch-режиме), чтобы автоматические прогоны не плодили окна.
        """
        if not self.show_planner_view or self.sorting_node is None:
            return
        if self.planner_view is None:
            try:
                from simcv.tray_viz import PlannerView

                label = "/".join(sorted(self.trigger_classes))
                self.planner_view = PlannerView(
                    self.sorting_node, f"Лоток {label}: геометрический MPC",
                )
            except Exception:
                print("[tray_controller] Не удалось открыть окно планировщика:")
                traceback.print_exc()
                self.show_planner_view = False
                return
        try:
            self.planner_view.draw(
                self.sorting_node, product, result, self.sensor.getValue(),
            )
        except Exception:
            traceback.print_exc()
            try:
                self.planner_view.close()
            finally:
                self.planner_view = None

    def _start_retract(self, now: float) -> None:
        self.motor.setPosition(self.rest_angle)
        self.state = "retracting"
        self.state_deadline = now + self._sweep_timeout(self.rest_angle)
        self.active_item = None

    # --- Старая схема: полный взмах (строковый протокол и откат MPC) -----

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

    def run(self) -> None:
        print(
            f"[tray_controller] classes={sorted(self.trigger_classes)} "
            f"trigger_x={self.trigger_x} "
            f"reference={self.args.reference_def or 'world'} "
            f"geometric_mpc={'on' if self.sorting_node is not None else 'off'}"
        )
        while self.robot.step(self.time_step) != -1:
            now = self.robot.getTime()
            self._discover_products()
            self._consume_broadcasts()

            if self.state in ("deploying", "holding", "retracting"):
                self._update_sweep(now)
                continue
            if self.state == "tracking":
                self._update_tracking(now)
                continue
            if self.state == "engaging":
                self._update_engaging(now)
                continue

            # state == "idle"
            if self.tracked:
                self.active_item = self.tracked.popleft()
                self.state = "tracking"
                self.next_plan_t = now
                self._omega_observed = 0.0
                self._last_angle_sample = None
                self._last_commanded_angle = None
                self._infeasible_streak = 0
                if self.planner_view is not None:
                    self.planner_view.reset_trail()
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
