#!/usr/bin/env python3
"""Контроллер поворотного лотка-отсекателя (MvpSortingTray.proto).

В непрерывном MVP лоток получает от reconstruction_controller категорию,
время скана, измеренные длину/ширину товара и скорость ленты. Раньше
контроллер по этим числам заранее ВЫЧИСЛЯЛ момент взмаха и держал ковш
неподвижно весь ход (см. git-историю и docs/tray_activation_algorithm.md,
разделы 3–4 в старой редакции) — открытый цикл без обратной связи, никак не
управлявший итоговым положением товара поперёк принимающей дорожки.

Опорная система с manifest'ом полотен (``--reference-def``) обязательна:
контроллер следит за РЕАЛЬНОЙ позой конкретного товара (Supervisor) и каждые
``CONTROL_PERIOD_S`` пересчитывает траекторию угла ковша через
``simcv.tray_planner`` (геометрический MPC): дешёвый 2D-прогон + перебор
дискретной сетки параметров, исполняется только небольшой префикс плана,
на следующем такте план пересчитывается по новому измерению. Если допустимый
вариант временно не найден, ковш удерживает фактический датчиковый угол;
обратный ход разрешается только после геометрического освобождения swept-area.
Полный взмах не является аварийным fallback: ошибка планировщика фиксирует
фактический угол и переводит автомат в ``FAULT`` до безопасного освобождения
зоны возврата.

Вся геометрия принимающей дорожки при этом ВЫВОДИТСЯ из поз полотен и
manifest'а, а не задаётся числами в ``controllerArgs``: в аргументах остаётся
только топология (какие категории обслуживает лоток, какая система опорная) и
политика (``--safe-margin``).
"""
from __future__ import annotations

import argparse
import dataclasses
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

try:
    from controller import Supervisor
except ModuleNotFoundError:  # unit-тесты автомата запускаются вне Webots
    Supervisor = None


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simcv import (
    active_sweep_planner, conveyor_geometry, geometry, tray_planner,
    tray_protocol,
)
from simcv.meshio import load_mesh
from simcv.tray_planner import CONTROL_PERIOD_S

PROTOS_DIR = ROOT / "webots" / "protos"
# Дефолты — на случай юнит-тестов/отсутствия PROTO-полей; в живом прогоне
# фактические значения читаются из собственного PROTO-инстанса (meshUrl/
# meshTranslation/meshRotation в MvpSortingTray.proto), см. _resolve_tray_mesh.
# Меш уже в метрах на диске (Webots не принимает Transform в boundingObject),
# scale больше не нужен.
DEFAULT_TRAY_MESH_PATH = ROOT / "webots" / "assets" / "conveyors" / "mvp" / "covsh_500mm_m.stl"
# Начало координат STL совпадает с кромкой ковша у оси шарнира, поэтому
# поворот тут тождественный, а перенос — только подъём по Z на высоту ленты
# (см. meshTranslation/meshRotation в MvpSortingTray.proto). Ненулевые XY или
# поворот увели бы кромку с оси и создали мёртвую зону вокруг шарнира.
DEFAULT_TRAY_MESH_LIFT_Z = 0.3
# Разворот ковша вокруг СОБСТВЕННОЙ длинной оси: подставляет товару вогнутую
# (зачерпывающую) сторону серпа вместо выпуклой. Кромка при этом остаётся на
# оси шарнира, поэтому мёртвая зона не появляется, но ковш уходит по Z вниз —
# отсюда подъём на всю высоту меша (0.2 -> 0.3).
DEFAULT_TRAY_MESH_ROTATION = (0.0, 1.0, 0.0, math.pi)


ANGLE_TOLERANCE_RAD = 0.02

# Состояния геометрического автомата. ``idle`` и старые строчные состояния
# ``deploying``/``holding``/``retracting`` намеренно не входят сюда: они
# обслуживают только legacy-миры без SortingNode.
TRACKING = "TRACKING"
SWEEPING = "SWEEPING"
TRANSFERRED = "TRANSFERRED"
CLEARING = "CLEARING"
RETRACTING = "RETRACTING"
MISSED = "MISSED"
FAULT = "FAULT"

# Дискретизация непрерывной swept-area возврата. Между соседними положениями
# берётся выпуклая оболочка и консервативный buffer, равный максимальному
# перемещению точки за половину углового шага, поэтому промежуточное положение
# ковша не выпадает из проверяемой области.
RETURN_SWEEP_MAX_STEP_RAD = math.radians(2.0)
RETURN_SWEEP_CACHE_STEP_RAD = math.radians(0.25)
GEOMETRY_EPS_M = 1e-6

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
        "--reverse", action="store_true",
        help="товар на этом участке едет в -x (обратная прямая контура), "
             "а не в +x, как на входной ленте. Не '--direction -x': argparse "
             "принимает '-x' как отдельный флаг, а не значение опции.",
    )
    parser.add_argument(
        "--reference-def", required=True,
        help="DEF системы, относительно которой заданы trigger-x/target-*",
    )
    parser.add_argument(
        "--tail-margin", type=float, default=0.15,
        help="запас хода (м) после пересечения trigger_x перед отводом ковша",
    )
    parser.add_argument(
        "--safe-margin", type=float, default=0.03,
        help="запас (м) от края полотна принимающей дорожки внутрь безопасной зоны",
    )
    parser.add_argument(
        "--simple-schedule", action="store_true",
        help=(
            "BASELINE до геометрического MPC (см. git b5dac59): момент взмаха "
            "считается один раз прямо из лазерного события, дальше разомкнутое "
            "исполнение. Планировщик, прогон и проверка допустимости не "
            "участвуют вовсе."
        ),
    )
    parser.add_argument(
        "--lead-margin", type=float, default=0.0,
        help=(
            "страховочный запас (с) СВЕРХ точного условия «взмах завершён к "
            "приходу передней кромки». 0 — точное условие без запаса."
        ),
    )
    parser.add_argument(
        "--tail-margin-s", type=float, default=0.0,
        help=(
            "страховочный запас (с) сверх точного условия «задняя кромка "
            "покинула заметаемую область». 0 — точное условие."
        ),
    )
    parser.add_argument(
        "--blade-rotation", type=float, nargs=4, default=list(DEFAULT_TRAY_MESH_ROTATION),
        metavar=("X", "Y", "Z", "ANGLE"),
        help=(
            "ось-угол посадки ковша (= meshRotation в MvpSortingTray.proto). "
            "Разворот вокруг длинной оси меша подставляет товару вогнутую "
            "сторону серпа. У лотков с зеркальной компоновкой ось разворота "
            "своя, поэтому значение объявляется в мире."
        ),
    )
    parser.add_argument(
        "--blade-offset-z", type=float, default=DEFAULT_TRAY_MESH_LIFT_Z,
        help=(
            "подъём ковша по Z от оси шарнира до высоты ленты, м "
            "(= meshTranslation.z в MvpSortingTray.proto). Зависит от высоты "
            "оси конкретного лотка, поэтому объявляется в мире, а не общей "
            "константой: у лотков с разной высотой оси значения разные."
        ),
    )
    parser.add_argument(
        "--blade-mesh", default=None,
        help=(
            "путь к STL ковша относительно webots/protos/ (как meshUrl в "
            "MvpSortingTray.proto); без флага — серп по умолчанию (C/D). "
            "Обязан совпадать с meshUrl этого же инстанса в .wbt — Supervisor "
            "не может надёжно прочитать meshUrl собственного self-узла через "
            "getProto() в рантайме (см. комментарий у _resolve_tray_mesh)."
        ),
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
        self.reference_node = self.robot.getFromDef(self.args.reference_def)
        if self.reference_node is None:
            raise RuntimeError(
                f"Не найден опорный DEF {self.args.reference_def!r}"
            )
        self.self_node = self.robot.getSelf()

        tray_pose = self.self_node.getPose(self.reference_node)
        if self.args.trigger_x is not None:
            self.trigger_x = float(self.args.trigger_x)
        else:
            self.trigger_x = float(tray_pose[3])

        self.motor = self.robot.getDevice("hinge_motor")
        self.sensor = self.robot.getDevice("hinge_sensor")
        self.sensor.enable(self.time_step)
        self.receiver = self.robot.getDevice("category_receiver")
        self.receiver.enable(self.time_step)
        self._draw_label()

        # СТЕНКА — предел, ДАЛЬШЕ отстоящий от нуля; ПОКОЙ (вдоль ленты,
        # никому не мешает) — ближний к нулю. Порядок пределов Webots для
        # этого непригоден: там всегда min < max, а у лотков зеркальной
        # компоновки стенка лежит в ПЛЮСЕ. У C/D пара (-90, 0) читалась
        # верно случайно, а у B пара (0, +90) переворачивала фазы — он
        # парковался стенкой ПОПЕРЁК ленты и «готовился», уходя с неё, то
        # есть отрабатывал ровно наоборот и толкал товар не в свою ветвь.
        _lo = float(self.motor.getMinPosition())
        _hi = float(self.motor.getMaxPosition())
        self.rest_angle, self.deploy_angle = (
            (_lo, _hi) if abs(_lo) >= abs(_hi) else (_hi, _lo)
        )
        # BASELINE различает ДВА положения покоя, и это принципиально:
        #   park  — лоток вдоль ленты, НИКОМУ не мешает; здесь он ждёт;
        #   ready — стенка поперёк ленты, готов принять СВОЙ товар.
        # Уходить в ready заранее и стоять там нельзя: лотки стоят
        # последовательно, и если каждый заранее поднимет стенку, товар для
        # дальнего лотка просто не доедет — предыдущие перегородят путь.
        # Поэтому ready занимается ТОЛЬКО под конкретный товар, по своему
        # лазерному событию, а толчок — это возврат из ready в park.
        self.ready_angle = self.rest_angle
        self.park_angle = self.deploy_angle
        self.motor.setPosition(self.park_angle)

        self.sorting_node, self.belt_speed_m_s = self._build_sorting_node(tray_pose)
        # Узел планировщика описывает ТОЛЧОК: из стенки в покой. Загрузчик
        # отдаёт пределы в порядке Webots (min, max), поэтому здесь их
        # приводим к смысловому порядку.
        self.sorting_node = dataclasses.replace(
            self.sorting_node, angle_limits=(self.rest_angle, self.deploy_angle),
        )

        # "Когда уже пора начинать дорогой MPC" (TRACKING перед SWEEPING) —
        # ДОЛЖНО укладываться в окно, которое сам rollout
        # реально может просимулировать (t_max + TRAVEL_BUFFER_S, та же
        # формула, что tray_planner.plan() использует внутри по умолчанию),
        # иначе первые такты планируют по товару, который физически
        # не может доехать в пределах rollout — план для них по построению
        # бессмысленный (см. docs/tray_activation_algorithm.md, раздел про
        # этот баг: устаревшая независимая константа ENGAGE_LEAD_S=3.0 давала
        # видимость «дёргания» на первых тактах, отдельно от честной
        # рассинхронизации t_max/max_steps).
        self.engage_lead_s = tray_planner.engage_lead_time(self.sorting_node)

        # Экспериментальный режим синхронизированного активного броска
        # вместо непрерывного MPC — см. simcv/active_sweep_planner.py и
        # docs/tray_activation_algorithm.md. Докрутка до cock_angle
        # исполняется с обычной обратной связью, пока запас большой;
        # после COMMIT — чистый feed-forward, без повторного планирования.
        # Успех/промах определяются ТЕМИ ЖЕ геометрическими событиями
        # (_check_geometric_events), что и у MPC-режима — второго критерия
        # «товар на дорожке» в проекте нет и не появляется здесь.
        self.active_sweep_enabled = os.environ.get("SIMCV_ACTIVE_SWEEP", "0") == "1"
        self.active_sweep_planner = None
        self._active_sweep_commit_at = None
        self._active_sweep_knock_started_at = None
        if self.active_sweep_enabled:
            from simcv.active_sweep_planner import ActiveSweepPlanner

            self.active_sweep_planner = ActiveSweepPlanner(
                self.sorting_node, physics_dt_s=self.time_step / 1000.0,
            )
            print(
                f"[tray_controller x={self.trigger_x}] ACTIVE SWEEP: "
                f"cock_angle={math.degrees(self.active_sweep_planner.cock_angle):.1f}° "
                f"(докрутка ~{self.active_sweep_planner.cock_duration_s:.2f} с из "
                f"{self.engage_lead_s:.2f} с запаса), бросок "
                f"~{self.active_sweep_planner.sweep_duration_s:.2f} с"
            )
        self.known_ids: set[int] = set()
        self.pending: deque = deque()   # обнаруженные товары, класс ещё неизвестен
        self.products_by_tracking_id: dict[str, object] = {}
        self.consumed_scan_ids: set[str] = set()
        self.pending_decisions: dict[str, tray_protocol.LaserDecision] = {}
        self.labeled: deque = deque()   # (node, category) — строковый протокол и откат без geometry
        self.tracked: deque = deque()   # {"node", "contour"} — геометрический MPC
        self.active_item: dict | None = None
        self.next_plan_t = 0.0

        # Фактическая скорость шарнира входит в состояние MPC. Паспортный
        # предел при этом остаётся полем мотора: малая скорость в начале
        # разгона не является измерением достижимого максимума.
        self._current_angular_velocity = 0.0
        self._last_angle_sample: tuple[float, float] | None = None
        # Последняя РЕАЛЬНО отправленная мотору уставка (после ограничения
        # скорости в _rate_limit_command).
        self._last_commanded_angle: float | None = None
        self._last_plan_feasible: bool | None = None
        # BASELINE (--simple-schedule): очередь готовых расписаний взмаха и
        # собственный маленький автомат, независимый от геометрического.
        self.scheduled: deque = deque()
        # Окна прохода ЧУЖИХ товаров через ось этого лотка. Общая временная
        # карта ленты, собранная из лазерных событий: лотки работают
        # параллельно и не мешают друг другу, ничем не обмениваясь.
        self.foreign_transits: list[tuple[float, float]] = []
        self.simple_state = "idle"
        self.simple_deadline: float | None = None
        self.simple_retract_at: float | None = None
        # Кеш swept-area нужен только после остановки хода. Фактический угол
        # тогда почти постоянен, поэтому повторная проверка освобождения зоны
        # не должна заново объединять сотни полигонов каждый physics tick.
        self._return_sweep_cache: dict[float, object] = {}
        self._clear_origin_state: str | None = None

        # Пассивная запись одношаговых наблюдений для сравнения моделей
        # динамики (см. _record_sysid_sample). В штатном прогоне выключена.
        self._sysid_dir = os.environ.get("SIMCV_SYSID_OUT")
        # Диагностика механики отдельно от алгоритма: список категорий (или
        # "1" для всех), для которых лоток просто выставляется в конечное
        # положение и НЕ планирует. См. run().
        park = os.environ.get("SIMCV_TRAY_PARK", "").strip()
        self._parked = bool(park) and (
            park == "1" or bool(self.trigger_classes.intersection(
                item.strip() for item in park.split(",")
            ))
        )
        # SIMCV_TRAY_SWEEP_TEST=<секунд на полуход> — вместе с SIMCV_TRAY_PARK
        # гоняет ковш 0<->deploy и печатает команду против датчика.
        try:
            self._sweep_test = float(os.environ.get("SIMCV_TRAY_SWEEP_TEST", "0"))
        except ValueError:
            self._sweep_test = 0.0
        self._sweep_test_last = -1.0
        self._sysid_rows: list[dict] = []
        self._sysid_prev = None
        self._sysid_contours: list = []
        self._sysid_contour_index = 0.0
        self._sysid_geom: dict = {}
        if self._sysid_dir:
            try:
                from simcv.conveyor_geometry import conveyor_geometry_from_world

                conv = conveyor_geometry_from_world(
                    self.robot, self.args.reference_def,
                    reference_node=self.reference_node,
                )
                label = "/".join(sorted(self.trigger_classes))
                self._sysid_geom = {"source": conv["main"], "target": conv[label]}
            except Exception:
                print("[sysid] геометрия недоступна, запись отключена:")
                traceback.print_exc()
                self._sysid_dir = None

        self.state = "idle"
        # idle -> TRACKING -> SWEEPING -> TRANSFERRED -> CLEARING -> RETRACTING -> idle
        # SWEEPING может перейти в MISSED/FAULT, но ни одно из этих состояний
        # не возвращает ковш, пока товар пересекает swept-area возврата.
        self.state_deadline: float | None = None

        self.planner_view = None
        self.show_planner_view = (
            os.environ.get("SIMCV_WEBOTS_RECON_WINDOW", "1") != "0"
        )
        # Карта на старте (до первого товара) показывает геометрию — зоны,
        # дорожку, ковш в покое, — поэтому сразу видно, если лоток стоит не
        # там или ковш не той формы. Но открывать её у ВСЕХ лотков разом
        # незачем: товар обслуживает один, у остальных окно висит пустым.
        # SIMCV_TRAY_VIEW=C (или "C,D", или "1" для всех) выбирает, у каких.
        # Без переменной окно открывается лениво, с первым своим товаром.
        view = os.environ.get("SIMCV_TRAY_VIEW", "").strip()
        if view and (view == "1" or self.trigger_classes.intersection(
            item.strip() for item in view.split(",")
        )):
            self._ensure_planner_view()

    # --- Геометрия -----------------------------------------------------

    def _resolve_tray_mesh(self):
        """Путь к STL ковша и его поза ОТНОСИТЕЛЬНО ОСИ ШАРНИРА.

        И путь, и офсет берутся из ДЕКЛАРАЦИИ мира (--blade-mesh в
        controllerArgs + поля meshTranslation/meshRotation в
        MvpSortingTray.proto), а не из позы узла в симуляторе: у реальной
        машины супервизора нет, геометрия собственного ковша известна ей из
        конструкторской спецификации, а не из наблюдения.

        Плата за это — константы ниже обязаны совпадать с PROTO. Пока ни
        один инстанс не переопределяет meshTranslation/meshRotation, они
        совпадают; расхождение будет видно по печати вылета ковша при
        старте (см. _build_sorting_node).
        """
        if self.args.blade_mesh:
            mesh_path = (PROTOS_DIR / self.args.blade_mesh).resolve()
        else:
            mesh_path = DEFAULT_TRAY_MESH_PATH

        return (
            mesh_path,
            np.array([0.0, 0.0, float(self.args.blade_offset_z)]),
            geometry.axis_angle_matrix(tuple(self.args.blade_rotation)),
        )

    def _build_sorting_node(self, tray_pose):
        """Собрать SortingNode из controllerArgs + фактической геометрии.

        Геометрический режим включает НАЛИЧИЕ опорной системы с manifest'ом,
        а не продублированные в controllerArgs координаты. Раньше сюда
        передавались --target-x/--target-y-near/--target-y-far/--source-y,
        и весь их смысл сводился к сверке с тем, что и так выводится из
        manifest'а. Два источника одной величины — ровно тот класс ошибок,
        от которого защищает conveyor_geometry: при переносе ветки C/D
        координаты в мире и в аргументах разъезжались молча.
        """
        try:
            conveyors = conveyor_geometry.conveyor_geometry_from_world(
                self.robot, self.args.reference_def,
                reference_node=self.reference_node,
            )
        except Exception as exc:
            raise RuntimeError(
                "Не удалось получить проверенную геометрию полотен из "
                f"customData {self.args.reference_def!r}"
            ) from exc
        target_ids = sorted(self.trigger_classes.intersection(conveyors.belts))
        if len(target_ids) != 1:
            raise RuntimeError(
                "Геометрическому лотку нужна ровно одна целевая дорожка в "
                f"customData.belts; classes={sorted(self.trigger_classes)}"
            )

        source_geometry = conveyors["main"]
        target_geometry = conveyors[target_ids[0]]
        source_polygon = np.asarray(source_geometry.polygon, dtype=float)
        target_polygon = np.asarray(target_geometry.polygon, dtype=float)
        source_lo, source_hi = source_polygon.min(axis=0), source_polygon.max(axis=0)
        target_lo, target_hi = target_polygon.min(axis=0), target_polygon.max(axis=0)
        source_velocity = np.asarray(source_geometry.velocity, dtype=float)
        target_velocity = np.asarray(target_geometry.velocity, dtype=float)
        speed_m_s = float(np.linalg.norm(source_velocity))
        target_speed_m_s = float(np.linalg.norm(target_velocity))
        # В сохранённом мире ручные rotation содержат остаток порядка
        # 5e-6 рад. Это не диагональная линия, а точность экспорта GUI:
        # проверяем относительную поперечную долю скорости, а не требуем
        # математически точного нуля в метрах в секунду.
        axis_tolerance = 1e-4 * max(speed_m_s, target_speed_m_s, 1e-9)
        source_belt_width_m = float(source_hi[1] - source_lo[1])
        target_belt_width_m = float(target_hi[0] - target_lo[0])
        target_span = float(target_hi[1] - target_lo[1])
        if (
            speed_m_s <= 0.0 or target_speed_m_s <= 0.0
            or source_belt_width_m <= 0.0
            or target_belt_width_m <= 0.0 or target_span <= 0.0
            or abs(source_velocity[1]) > axis_tolerance
            or abs(target_velocity[0]) > axis_tolerance
        ):
            raise RuntimeError(
                "Планировщик поддерживает ненулевые осевые скорости: main "
                "вдоль X, целевая дорожка вдоль Y"
            )

        source_centerline_y = float(np.mean(source_geometry.centerline[:, 1]))
        target_centerline_x = float(np.mean(target_geometry.centerline[:, 0]))
        safe_margin = float(self.args.safe_margin)
        if (
            not math.isfinite(safe_margin) or safe_margin < 0.0
            or 2.0 * safe_margin >= min(target_belt_width_m, target_span)
        ):
            raise RuntimeError(
                "--safe-margin должен оставлять ненулевую внутреннюю "
                "область целевой дорожки"
            )

        tray_yaw = math.atan2(tray_pose[4], tray_pose[0])
        tray_pivot = (float(tray_pose[3]), float(tray_pose[7]))

        mesh_path, mesh_translation, tray_mesh_rot = self._resolve_tray_mesh()
        mesh = load_mesh(mesh_path)
        # Меш уже в метрах, локальное начало координат — произвольное:
        # приводим его в систему оси шарнира фактической позой подвижной дуги
        # из живой сцены (см. _resolve_tray_mesh), иначе предсказательная
        # модель увидит смещённый и неверно повёрнутый ковш.
        tray_vertices = mesh.vertices @ tray_mesh_rot.T + mesh_translation
        silhouette = geometry.silhouette_from_mesh_2d(
            tray_vertices, mesh.faces,
        )
        # Досягаемость ковша в плане — то, чем реально оперирует планировщик.
        # Печатается, чтобы расхождение "модель против мира" было видно сразу,
        # а не проявлялось как необъяснимый промах через сотни тактов.
        reach = np.linalg.norm(silhouette, axis=1)
        print(
            f"[tray_controller] ковш: {mesh_path.name}, "
            f"вылет от оси {1000 * reach.min():.0f}..{1000 * reach.max():.0f} мм, "
            f"Z {1000 * tray_vertices[:, 2].min():.0f}..{1000 * tray_vertices[:, 2].max():.0f} мм "
            f"(от оси шарнира)"
        )
        # Физический boundingObject в MvpSortingTray.proto использует тот же
        # STL. Поэтому predictive model получает его истинный 2D-силуэт и
        # точное выпуклое разбиение, а не приближение фиксированной формой —
        # копия формы ковша в Python неизбежна для меша (в отличие от
        # плоской лопатки, где хватало трёх чисел из PROTO), но остаётся
        # ТОЧНОЙ: тот же STL, та же процедура разбиения.
        segments = geometry.convex_decomposition_2d(silhouette)
        c, s = math.cos(tray_yaw), math.sin(tray_yaw)
        rot = np.array([[c, -s], [s, c]])
        tray_polygon_local = [seg @ rot.T for seg in segments]

        node = tray_planner.SortingNode(
            target_centerline_x=target_centerline_x,
            target_y_range=(float(target_lo[1]), float(target_hi[1])),
            source_centerline_y=source_centerline_y,
            source_x_range=(float(source_lo[0]), float(source_hi[0])),
            belt_width_m=source_belt_width_m,
            safe_margin_m=safe_margin,
            tray_pivot=tray_pivot,
            tray_polygon_local=tray_polygon_local,
            angle_limits=(self.rest_angle, self.deploy_angle),
            target_velocity=tuple(float(v) for v in target_velocity),
            source_velocity=tuple(float(v) for v in source_velocity),
            target_belt_width_m=target_belt_width_m,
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
        дотянет ровно до target (из-за нехватки момента), RETRACTING не
        должен зависнуть навсегда без deadline.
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
            self.products_by_tracking_id[self._tracking_id(node)] = node

    @staticmethod
    def _tracking_id(node) -> str:
        """Тот же Webots tracker ID, который формирует SensorRig."""
        name_field = node.getField("name")
        name = (
            name_field.getSFString().strip()
            if name_field is not None else node.getTypeName()
        )
        return f"{name or 'product'}#{int(node.getId())}"

    def _discard_pending(self, node) -> None:
        """Удалить уже идентифицированный товар из legacy FIFO."""
        if node is None:
            return
        node_id = int(node.getId())
        self.pending = deque(
            candidate for candidate in self.pending
            if int(candidate.getId()) != node_id
        )

    def _consume_broadcasts(self) -> None:
        # Решение может прийти на один physics-step раньше, чем Supervisor
        # увидит только что добавленный Product. Храним его по scan_id и
        # повторяем точное сопоставление product_id без перехода к FIFO.
        for decision in list(self.pending_decisions.values()):
            self._route_laser_decision(decision)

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
                try:
                    decision = tray_protocol.LaserDecision.from_mapping(event)
                except (TypeError, ValueError) as exc:
                    print(f"[tray_controller] сообщение лотку отвергнуто: {exc}")
                    continue
                if decision.scan_id in self.consumed_scan_ids:
                    print(
                        f"[tray_controller] повтор scan_id={decision.scan_id} "
                        "проигнорирован"
                    )
                    continue
                pending = self.pending_decisions.get(decision.scan_id)
                if pending is not None and (
                    pending.product_id != decision.product_id
                    or pending.category != decision.category
                ):
                    print(
                        f"[tray_controller] конфликт повторного "
                        f"scan_id={decision.scan_id} отвергнут"
                    )
                    continue
                self._route_laser_decision(pending or decision)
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

    def _route_laser_decision(
        self, decision: tray_protocol.LaserDecision,
    ) -> bool:
        """Связать v2-решение с Product; вернуть True после подтверждения."""
        if decision.scan_id in self.consumed_scan_ids:
            self.pending_decisions.pop(decision.scan_id, None)
            return True
        node = self.products_by_tracking_id.get(decision.product_id)
        if decision.category in self.trigger_classes and node is None:
            first_wait = decision.scan_id not in self.pending_decisions
            self.pending_decisions[decision.scan_id] = decision
            if first_wait:
                print(
                    f"[tray_controller x={self.trigger_x}] "
                    f"scan_id={decision.scan_id}, "
                    f"product_id={decision.product_id}: жду узел tracker"
                )
            return False

        self.pending_decisions.pop(decision.scan_id, None)
        self.consumed_scan_ids.add(decision.scan_id)
        self._discard_pending(node)
        self._handle_laser_event(decision, node)
        return True

    def _handle_laser_event(
        self, decision: tray_protocol.LaserDecision, node,
    ) -> None:
        category = decision.category
        if category not in self.trigger_classes:
            self._note_foreign_transit(decision)
            window = self._transit_window(decision)
            when = f", проход {window[0]:.2f}-{window[1]:.2f} с" if window else ""
            print(
                f"[tray_controller x={self.trigger_x}] "
                f"класс={category} -> не мой маршрут{when}"
            )
            return
        if node is None:
            print(
                f"[tray_controller x={self.trigger_x}] "
                f"scan_id={decision.scan_id}, product_id={decision.product_id}: "
                "tracker не нашёл физический узел товара"
            )
            return
        if self._simple_schedule_enabled():
            self._schedule_simple_sweep(decision)
            return
        contour_m = decision.contour_local_m
        self.tracked.append({
            "node": node,
            "contour": contour_m,
            "scan_id": decision.scan_id,
            "product_id": decision.product_id,
        })
        print(
            f"[tray_controller x={self.trigger_x}] scan_id={decision.scan_id}, "
            f"product_id={decision.product_id}, класс={category}, "
            f"контур из {len(contour_m)} вершин -> слежение"
        )

    def _simple_schedule_enabled(self) -> bool:
        """Включён ли BASELINE-режим.

        Через getattr, а не напрямую: юнит-тесты автомата конструируют
        ``TrayController.__new__()`` и заполняют только те поля, которые
        нужны конкретному тесту — ``args`` там может не быть вовсе.
        Отсутствие флага обязано читаться как «выключено».
        """
        return bool(getattr(getattr(self, "args", None), "simple_schedule", False))

    def _transit_window(
        self, decision: tray_protocol.LaserDecision,
    ) -> tuple[float, float] | None:
        """Когда товар проходит ось ЭТОГО лотка: (передняя кромка, задняя).

        Считается для ЛЮБОГО товара, включая чужие категории. В этом весь
        смысл: лоток слышит все лазерные события, поэтому может построить
        общую временную карту ленты, не обмениваясь ничем с соседями.

        Без неё лотки мешают друг другу. Порядок по ходу ленты C -> D -> B,
        и поднятая стенка верхнего лотка перехватывает товары, идущие к
        нижним. При интервале 6 с это не проявлялось, при 2 с — сразу.
        """
        speed = abs(float(decision.speed_mm_s)) * 0.001
        if speed <= 1e-9:
            return None
        direction = 1.0 if float(decision.direction) > 0.0 else -1.0
        distance = direction * (self.trigger_x - float(decision.laser_x_m))
        if distance <= 0.0:
            return None
        length = max(0.0, float(decision.length_mm) * 0.001)
        scan_ended = float(decision.scan_ended_s)
        return (
            scan_ended + max(0.0, distance - length) / speed,
            scan_ended + distance / speed,
        )

    def _note_foreign_transit(
        self, decision: tray_protocol.LaserDecision,
    ) -> None:
        """Запомнить окно прохода чужого товара — в него стенку не поднимать."""
        window = self._transit_window(decision)
        if window is None:
            return
        self.foreign_transits.append(window)

    def _foreign_conflict(self, lo: float, hi: float) -> tuple[float, float] | None:
        """Пересекается ли [lo, hi] с проходом чужого товара."""
        for a, b in self.foreign_transits:
            if lo <= b and a <= hi:
                return (a, b)
        return None

    def _schedule_simple_sweep(
        self, decision: tray_protocol.LaserDecision,
    ) -> None:
        """BASELINE: посчитать моменты взмаха и возврата из лазерного события.

        Восстановлено из git b5dac59 (алгоритм до геометрического MPC), но с
        двумя величинами, взятыми из ФАКТИЧЕСКОЙ конфигурации, а не из
        формул той эпохи:

        * ``sweep_time`` — ``tray_planner.actuator_motion_time``, то есть с
          учётом ``hingeAcceleration``. Прежнее ``|deploy-rest|/maxVelocity``
          было верно, пока ускорение было неограниченным (-1); при нынешнем
          ``acceleration=20`` оно занижает взмах на 0.200 с, а это 200 мм
          пути ленты — товар успевает уйти. Это не «запас подобрать», это
          именно неверный перенос характеристики симуляции в код.
        * ``clear_distance`` — реальный заметаемый по X след лопатки
          (``active_sweep_planner.swept_x_extent``), а не константа: возврат
          разрешён, когда задняя кромка покинула ИМЕННО ту область, которую
          лопатка занимает, а не абстрактный «хвост».

        Скорость, положение лазера и направление берутся из самого события —
        они измерены, а не предположены.
        """
        speed = abs(float(decision.speed_mm_s)) * 0.001
        direction = 1.0 if float(decision.direction) > 0.0 else -1.0
        laser_x = float(decision.laser_x_m)
        length = max(0.0, float(decision.length_mm) * 0.001)
        if speed <= 1e-9:
            print("[tray_controller] нулевая скорость линии, расписание не построить")
            return
        distance = direction * (self.trigger_x - laser_x)
        if distance <= 0.0:
            print(
                f"[tray_controller x={self.trigger_x}] точка срабатывания "
                "находится до лазера по ходу линии"
            )
            return

        # Скорость толчка выдаёт МОДУЛЬ ОПТИМАЛЬНОГО УПРАВЛЕНИЯ — один раз,
        # здесь, на конкретный товар. maxVelocity/maxTorque привода остаются
        # только НИЗКОУРОВНЕВЫМ потолком: гнать толчок всегда на пределе
        # значит выбивать лёгкий товар за дальний край ветви. Если
        # допустимого плана нет, откатываемся на предел привода — это хуже,
        # но лучше, чем не толкнуть вовсе.
        push_omega = float(self.motor.getMaxVelocity())
        try:
            # Планировать надо позу товара НА МОМЕНТ ТОЛЧКА, а не на момент
            # скана: в момент скана товар за 3+ метра, это заведомо вне окна
            # достижимости, плана нет, и мы молча откатываемся на предел
            # привода — то есть толкаем на максимуме и выбиваем товар за
            # дальний край ветви. К началу толчка передняя кромка не доехала
            # до оси лотка ровно на длительность толчка.
            full_sweep_s = float(tray_planner.actuator_motion_time(
                self.sorting_node,
                current_angle=self.ready_angle, target_angle=self.park_angle,
            ))
            lead_at_push = full_sweep_s * speed + 0.5 * length
            product = tray_planner.ProductState(
                center=(self.trigger_x - direction * lead_at_push,
                        self.sorting_node.source_centerline_y),
                yaw=float(decision.yaw_rad), contour=decision.contour_local_m,
            )
            result = tray_planner.plan(
                self.sorting_node, product,
                omega_max=float(self.motor.getMaxVelocity()),
                approach_time_s=lead_at_push / speed,
                current_angle=self.ready_angle,
            )
            if result.feasible:
                push_omega = abs(float(result.params.omega))
            else:
                print(
                    f"[tray_controller x={self.trigger_x}] планировщик не дал "
                    f"допустимой скорости (вынос {1000*result.outside_distance_m:.0f} мм), "
                    f"толкаю на пределе привода"
                )
        except Exception:
            traceback.print_exc()

        sweep_time = float(tray_planner.actuator_motion_time(
            self.sorting_node,
            current_angle=self.ready_angle, target_angle=self.park_angle,
            speed_limit=push_omega,
        ))
        # Передняя кромка товара приходит на trigger_x раньше его центра.
        leading_arrival = float(decision.scan_ended_s) + max(0.0, distance - length) / speed
        trailing_arrival = float(decision.scan_ended_s) + distance / speed
        try:
            swept = float(active_sweep_planner.swept_x_extent(
                self.sorting_node, self.ready_angle, self.park_angle,
            ))
        except Exception:
            swept = 0.0
        # Держим стенку до прохода ЗАДНЕЙ кромки плюс время, за которое товар
        # уходит по ней на ветвь. Прежде сюда добавлялся ВЕСЬ заметаемый след
        # (0.99 м = 0.99 с) — это верно для машущего ковша, но заслонка при
        # проходе неподвижна и ничего не заметает. Лишняя секунда удержания
        # ровно та, из-за которой стенка ловила следующий чужой товар при
        # интервале 2 с.
        clear_time = float(self.sorting_node.target_width_m) / speed
        retract_at = (
            trailing_arrival + clear_time
            + max(0.0, float(self.args.tail_margin_s))
        )
        # Стенку поднимаем НЕ по событию, а впритык к толчку. Событие приходит,
        # когда товар ещё за 3-5 м от лотка; если поднять сразу, стенка стоит
        # поперёк ленты все эти секунды и ловит ЧУЖИЕ товары, идущие следом.
        # При интервале 6 с это не проявлялось, при 2 с через поднятую стенку
        # успевают пройти 1-2 чужих товара — очередь категорий копится, лотки
        # срабатывают не по порядку. Подъём занимает 0.33 с, столько и держим.
        raise_time = float(tray_planner.actuator_motion_time(
            self.sorting_node,
            current_angle=self.park_angle, target_angle=self.ready_angle,
        ))
        # Стенка должна СТОЯТЬ, пока товар идёт вдоль неё: заслонка не машет,
        # она отклоняет, а несёт товар лента. Поэтому подъём привязан к
        # приходу ПЕРЕДНЕЙ КРОМКИ, а не к моменту возврата.
        #
        # Прежняя формула deploy_at = leading_arrival - sweep_time осталась от
        # лотка-ВЕСЛА: там взмах должен завершиться к приходу товара. У
        # заслонки этот же взмах — возврат в покой, и она успевала уйти ДО
        # того, как товар доедет, то есть махала по пустому месту.
        ready_at = leading_arrival - raise_time - max(0.0, float(self.args.lead_margin))
        self.scheduled.append({
            "category": decision.category,
            "ready_at": ready_at,
            "retract_at": retract_at,
            "omega": push_omega,
        })
        print(
            f"[tray_controller x={self.trigger_x}] BASELINE класс={decision.category}: "
            f"путь={distance:.3f} м, L={length:.3f} м, v={speed:.3f} м/с, "
            f"толчок={sweep_time:.3f} с при omega={push_omega:.2f} рад/с, "
            f"след={swept:.3f} м -> подъём={ready_at:.3f} с, "
            f"проход до {retract_at:.3f} с"
        )

    def _update_simple_schedule(self, now: float) -> None:
        """BASELINE: разомкнутое исполнение готового расписания.

        idle(park) -> preparing(ready) -> толчок(park) -> idle. Скорость
        толчка берётся из расписания (её выдал планировщик), а не с предела
        привода.
        """
        if self.simple_state == "preparing":
            command = self.scheduled[0] if self.scheduled else None
            if command is None:
                self.simple_state = "idle"
                return
            # Держим стенку, пока товар идёт вдоль неё на ветвь.
            if now >= command["retract_at"]:
                self.scheduled.popleft()
                self.motor.setVelocity(float(command["omega"]))
                self.motor.setPosition(self.park_angle)
                self.simple_state = "pushing"
                self.simple_deadline = now + self._sweep_timeout(self.park_angle)
                print(
                    f"[tray_controller x={self.trigger_x}] BASELINE проход "
                    f"завершён, возврат в покой при omega={command['omega']:.2f} рад/с"
                )
            return
        if self.simple_state == "pushing":
            reached = abs(
                float(self.sensor.getValue()) - self.park_angle
            ) <= ANGLE_TOLERANCE_RAD
            timed_out = (
                self.simple_deadline is not None and now >= self.simple_deadline
            )
            if reached or timed_out:
                self.motor.setVelocity(float(self.motor.getMaxVelocity()))
                self.simple_state = "idle"
            return
        if self.simple_state == "deploying":
            reached = abs(
                float(self.sensor.getValue()) - self.deploy_angle
            ) <= ANGLE_TOLERANCE_RAD
            timed_out = (
                self.simple_deadline is not None and now >= self.simple_deadline
            )
            if reached or timed_out:
                self.simple_state = "holding"
            return
        if self.simple_state == "holding":
            if self.simple_retract_at is not None and now >= self.simple_retract_at:
                self.motor.setPosition(self.rest_angle)
                self.simple_state = "retracting"
                self.simple_deadline = now + self._sweep_timeout(self.rest_angle)
            return
        if self.simple_state == "retracting":
            reached = abs(
                float(self.sensor.getValue()) - self.rest_angle
            ) <= ANGLE_TOLERANCE_RAD
            timed_out = (
                self.simple_deadline is not None and now >= self.simple_deadline
            )
            if reached or timed_out:
                self.simple_state = "idle"
                self.simple_retract_at = None
            return

        # idle: запустить ближайшее расписание, просроченные — снять
        while self.scheduled:
            command = self.scheduled[0]
            if now >= command["retract_at"]:
                self.scheduled.popleft()
                print(
                    f"[tray_controller x={self.trigger_x}] BASELINE окно класса "
                    f"{command['category']} пропущено на "
                    f"{now - command['retract_at']:.3f} с"
                )
                continue
            # Ждём момента подъёма: до него лоток стоит вдоль ленты и не
            # мешает чужим товарам.
            if now < command["ready_at"]:
                return
            conflict = self._foreign_conflict(now, command["retract_at"])
            if conflict is not None:
                # Поднять сейчас — значит перехватить чужой товар и сломать
                # ЕГО маршрут. Свой пропускаем осознанно и говорим об этом.
                self.scheduled.popleft()
                print(
                    f"[tray_controller x={self.trigger_x}] BASELINE конфликт: "
                    f"чужой товар проходит {conflict[0]:.2f}-{conflict[1]:.2f} с, "
                    f"своё окно {now:.2f}-{command['retract_at']:.2f} с — "
                    f"класс {command['category']} пропущен, стенку не поднимаю"
                )
                return
            self.motor.setVelocity(float(self.motor.getMaxVelocity()))
            self.motor.setPosition(self.ready_angle)
            self.simple_state = "preparing"
            print(
                f"[tray_controller x={self.trigger_x}] BASELINE готовность: "
                f"стенка поднята до {command['retract_at']:.3f} с "
                f"(опоздание подъёма {max(0.0, now - command['ready_at']):.3f} с)"
            )
            return

    # --- Живая поза товара ----------------------------------------------

    def _product_x(self, node) -> float:
        """Вернуть X товара в системе self.reference_node."""
        pose = node.getPose(self.reference_node)
        return float(pose[3])

    def _product_state(self, node, contour: np.ndarray) -> tray_planner.ProductState:
        """Полная 2D-поза товара (x, y, yaw) в системе self.reference_node."""
        pose = node.getPose(self.reference_node)
        yaw = math.atan2(pose[4], pose[0])
        return tray_planner.ProductState(
            center=(float(pose[3]), float(pose[7])), yaw=yaw, contour=contour,
        )

    @staticmethod
    def _collision_footprint_local(node) -> np.ndarray:
        """Точный XY-footprint текущего ``Product.boundingObject``.

        ``Product.proto`` пока использует ``Box``. Смещение collisionCenter
        учитывается, поэтому функция останется корректной и для товара,
        чей физический центр не совпадает с началом визуального STL.
        """
        size_field = node.getField("collisionSize")
        center_field = node.getField("collisionCenter")
        if size_field is None or center_field is None:
            raise ValueError("Product не предоставляет collisionSize/collisionCenter")
        sx, sy, _ = (float(value) for value in size_field.getSFVec3f())
        cx, cy, _ = (float(value) for value in center_field.getSFVec3f())
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError("collisionSize товара должен быть положительным")
        hx, hy = 0.5 * sx, 0.5 * sy
        return np.array([
            [cx + hx, cy + hy],
            [cx - hx, cy + hy],
            [cx - hx, cy - hy],
            [cx + hx, cy - hy],
        ], dtype=float)

    def _distance_to_trigger(self, product_x: float) -> float:
        """Путь (м) до пересечения trigger_x: >0 — ещё едет, <=0 — уже прошёл."""
        if self.args.reverse:
            return product_x - self.trigger_x
        return self.trigger_x - product_x

    # --- Геометрический MPC ----------------------------------------------

    def _update_actuator_state(self, now: float) -> None:
        """Оценить знаковую текущую скорость шарнира по датчику положения.

        Это начальное состояние следующего rollout, но не новая паспортная
        граница привода. Предыдущая версия принимала первый отсчёт во время
        разгона за максимальную достижимую скорость. После команды на 2.9°
        она измеряла около 0.28 рад/с, урезала этим ``omega_max=4`` и на
        следующем такте сама объявляла продолжение взмаха недостижимым.
        """
        angle = float(self.sensor.getValue())
        self._current_angular_velocity = 0.0
        if self._last_angle_sample is not None:
            prev_angle, prev_t = self._last_angle_sample
            span_t = now - prev_t
            if span_t > 1e-6:
                signed_rate = (angle - prev_angle) / span_t
                limit = float(self.motor.getMaxVelocity())
                self._current_angular_velocity = float(np.clip(
                    signed_rate, -limit, limit,
                ))
        self._last_angle_sample = (angle, now)

    def _rate_limit_command(self, target_angle: float) -> float:
        """Ограничить уставку угла: не быстрее привода и НЕ НАЗАД.

        Монотонность внутри одного найденного плана гарантирует сама
        параметризация (``TrajectoryParams``), но между соседними тактами
        MPC — не гарантировала ничего: последовательность уставок могла быть
        60°→54°→63°, то есть механизм, который должен делать один ход,
        дёргался бы взад-вперёд. Здесь вводится глобальное ограничение
        ``phi_{k+1} >= phi_k`` (для хода в сторону убывания угла — наоборот),
        действующее до перехода в фазу возврата (``_start_mpc_retract`` ставит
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

    def _hold_position(self) -> None:
        """Зафиксировать именно измеренный угол шарнира.

        Удержание предыдущей уставки небезопасно: если команда была 60°, а
        нагруженный привод успел только до 42°, повтор команды 60° продолжит
        движение. Fail-safe обязан послать датчиковые 42°.
        """
        actual_angle = float(self.sensor.getValue())
        self.motor.setPosition(actual_angle)
        self._last_commanded_angle = actual_angle

    def _footprint_inside_target_safe(
        self, product: tray_planner.ProductState,
    ) -> bool:
        """Весь текущий footprint товара находится внутри target safe."""
        polygon = tray_planner.product_polygon(product)
        outside = tray_planner.max_outside_distance(
            polygon[None, ...], self.sorting_node.safe_polygon,
        )
        return bool(outside[0] <= GEOMETRY_EPS_M)

    def _tray_return_swept_area(self, current_angle: float):
        """Консервативная swept-area ковша при возврате к углу покоя.

        Проверяется не положение ковша в одной точке и не координата X
        товара, а объединение всех положений между фактическим углом и
        ``rest_angle``. Полученная геометрия кешируется по углу.
        """
        lo = min(self.rest_angle, self.deploy_angle)
        hi = max(self.rest_angle, self.deploy_angle)
        angle = float(np.clip(current_angle, lo, hi))
        relative = angle - self.rest_angle
        if relative >= 0.0:
            relative = math.ceil(
                relative / RETURN_SWEEP_CACHE_STEP_RAD,
            ) * RETURN_SWEEP_CACHE_STEP_RAD
        else:
            relative = math.floor(
                relative / RETURN_SWEEP_CACHE_STEP_RAD,
            ) * RETURN_SWEEP_CACHE_STEP_RAD
        # Округление всегда идёт наружу от rest, поэтому кешированная область
        # не меньше области для фактического угла.
        angle = float(np.clip(self.rest_angle + relative, lo, hi))
        cache = getattr(self, "_return_sweep_cache", None)
        if cache is None:
            cache = self._return_sweep_cache = {}
        key = round(angle, 8)
        cached = cache.get(key)
        if cached is not None:
            return cached

        span = abs(angle - self.rest_angle)
        steps = max(1, int(math.ceil(span / RETURN_SWEEP_MAX_STEP_RAD)))
        angles = np.linspace(self.rest_angle, angle, steps + 1)
        max_radius = max(
            float(np.linalg.norm(np.asarray(part, float), axis=1).max())
            for part in self.sorting_node.tray_polygon_local
        )
        pieces = []
        for start_angle, end_angle in zip(angles[:-1], angles[1:]):
            start_parts = tray_planner.tray_polygon_at(
                self.sorting_node, float(start_angle),
            )
            end_parts = tray_planner.tray_polygon_at(
                self.sorting_node, float(end_angle),
            )
            # Любая точка между двумя отсчётами удалена от ближайшего
            # отсчёта не более чем на r*Δφ/2. Buffer делает дискретизацию
            # консервативной, а не создающей опасные щели между позами.
            buffer_m = (
                max_radius * 0.5 * abs(float(end_angle - start_angle))
                + GEOMETRY_EPS_M
            )
            for start_part, end_part in zip(start_parts, end_parts):
                hull = MultiPoint(
                    np.vstack((start_part, end_part)),
                ).convex_hull
                pieces.append(hull.buffer(buffer_m))
        swept = unary_union(pieces) if pieces else Polygon()
        if len(cache) >= 16:
            cache.clear()
        cache[key] = swept
        return swept

    def _clear_for_retraction(
        self, product: tray_planner.ProductState,
    ) -> bool:
        """Товар не пересекает swept-area возврата от фактического угла."""
        footprint = Polygon(tray_planner.product_polygon(product))
        swept = self._tray_return_swept_area(float(self.sensor.getValue()))
        return not footprint.intersects(swept)

    def _geometrically_missed(
        self, product: tray_planner.ProductState,
    ) -> bool:
        """Товар целиком прошёл достижимую ковшом область по ходу source.

        Счётчик неудачных планов не является геометрическим доказательством
        недостижимости. Здесь доказательство строится проекцией полного
        footprint и полной swept-area ковша на направление исходной ленты.
        """
        velocity = np.asarray(self.sorting_node.source_velocity, dtype=float)
        speed = float(np.linalg.norm(velocity))
        if speed <= 1e-9:
            return False
        direction = velocity / speed
        footprint = tray_planner.product_polygon(product)
        capture = self._tray_return_swept_area(self.deploy_angle).convex_hull
        if capture.is_empty:
            return False
        capture_points = np.asarray(capture.exterior.coords, dtype=float)
        return bool(
            np.min(footprint @ direction)
            > np.max(capture_points @ direction) + GEOMETRY_EPS_M
        )

    def _sweep_has_started(self) -> bool:
        """Привод фактически, а не только по команде, покинул угол покоя."""
        return (
            abs(float(self.sensor.getValue()) - self.rest_angle)
            > ANGLE_TOLERANCE_RAD
        )

    def _enter_terminal_state(self, state: str, reason: str) -> None:
        """Остановить ход в TRANSFERRED/MISSED/FAULT до safe-clear."""
        if state not in (TRANSFERRED, MISSED, FAULT):
            raise ValueError(f"Недопустимое терминальное состояние {state!r}")
        self._hold_position()
        self.state = state
        label = "missed_sort" if state == MISSED else state.lower()
        print(
            f"[tray_controller x={self.trigger_x}] {label}: {reason}; "
            "удерживаю фактический угол до освобождения зоны возврата"
        )

    def _check_geometric_events(
        self, product: tray_planner.ProductState,
    ) -> bool:
        """Обработать SUCCESS/MISSED; вернуть True при смене состояния."""
        if self._footprint_inside_target_safe(product):
            self._enter_terminal_state(
                TRANSFERRED, "весь footprint внутри target safe",
            )
            return True
        if self._geometrically_missed(product):
            self._enter_terminal_state(
                MISSED, "товар полностью прошёл достижимую область ковша",
            )
            return True
        return False

    def _update_tracking(self, now: float) -> None:
        assert self.active_item is not None
        node = self.active_item["node"]
        product = self._product_state(node, self.active_item["contour"])
        if self._check_geometric_events(product):
            return

        distance = self._distance_to_trigger(self._product_x(node))
        horizon_distance = self.engage_lead_s * max(self.belt_speed_m_s, 1e-6)
        if distance > horizon_distance:
            return
        # getattr, а не self.active_sweep_enabled напрямую: несколько
        # unit-тестов автомата конструируют TrayController.__new__() в обход
        # __init__ и заполняют только нужные для конкретного теста поля —
        # отсутствующий атрибут должен читаться как «выключено», это и есть
        # корректный дефолт для опционального экспериментального режима.
        if getattr(self, "active_sweep_enabled", False):
            self._update_active_sweep(now, product)
            return
        if self._sweep_has_started():
            self.state = SWEEPING
        self._update_geometric_plan(now, product, distance)

    def _update_sweeping(self, now: float) -> None:
        assert self.active_item is not None
        node = self.active_item["node"]
        product = self._product_state(node, self.active_item["contour"])
        if self._check_geometric_events(product):
            return
        # getattr, а не self.active_sweep_enabled напрямую: несколько
        # unit-тестов автомата конструируют TrayController.__new__() в обход
        # __init__ и заполняют только нужные для конкретного теста поля —
        # отсутствующий атрибут должен читаться как «выключено», это и есть
        # корректный дефолт для опционального экспериментального режима.
        if getattr(self, "active_sweep_enabled", False):
            # После COMMIT повторной оптимизации здесь намеренно нет — это
            # чистый feed-forward. Но САМ БРОСОК — не setPosition(): пока
            # привод отстаёт от свободного профиля хода, каждый такт
            # подтверждается setTorque(maxTorque). См. _drive_active_sweep_knock.
            self._drive_active_sweep_knock(now)
            return
        self._update_geometric_plan(
            now, product, self._distance_to_trigger(self._product_x(node)),
        )

    def _update_active_sweep(
        self, now: float, product: tray_planner.ProductState,
    ) -> None:
        """Докрутка до cock_angle -> синхронизация -> COMMIT.

        До COMMIT ведём себя как обычный закрытый контур слежения (свежая
        живая поза товара на каждом такте, как и у MPC) — узкая часть,
        требующая feed-forward без обратной связи, это только сам БРОСОК
        (см. docstring simcv/active_sweep_planner.py), а не подход к нему.
        """
        assert self.active_sweep_planner is not None
        physics_dt = self.time_step / 1000.0

        if self._active_sweep_commit_at is not None:
            if now + 0.5 * physics_dt >= self._active_sweep_commit_at:
                self.state = SWEEPING
                self._active_sweep_knock_started_at = now
                self._drive_active_sweep_knock(now)
                print(
                    f"[tray_controller x={self.trigger_x}] active_sweep: "
                    "COMMIT — бросок в режиме максимального момента"
                )
            return

        cock_angle = self.active_sweep_planner.cock_angle
        actual_angle = float(self.sensor.getValue())
        if abs(actual_angle - cock_angle) > ANGLE_TOLERANCE_RAD:
            self.motor.setPosition(cock_angle)
            self._last_commanded_angle = cock_angle
            return

        if now < self.next_plan_t:
            return
        self.next_plan_t = now + CONTROL_PERIOD_S

        try:
            plan = self.active_sweep_planner.plan(product)
        except Exception:
            print(
                f"[tray_controller x={self.trigger_x}] active_sweep: "
                "ошибка синхронизации; переход в FAULT без броска:"
            )
            traceback.print_exc()
            self._enter_terminal_state(FAULT, "исключение active_sweep_planner")
            return

        if plan is None:
            # Согласованный контакт пока не найден: либо товар ещё слишком
            # далеко для честной continuous-SAT синхронизации, либо окно уже
            # упущено. Держим cock_angle и ждём следующего такта либо
            # MISSED от _check_geometric_events на входе в этот метод.
            return

        if os.environ.get("SIMCV_TRAY_DEBUG_ANGLE"):
            print(
                f"[active_sweep x={self.trigger_x}] старт через "
                f"{plan.start_delay_s:.3f} с, контакт через "
                f"{plan.contact_time_s:.3f} с, phi_контакт="
                f"{math.degrees(plan.contact_angle_rad):.1f}°, "
                f"omega_контакт={plan.contact_omega_rad_s:.2f} рад/с"
            )
        if plan.start_delay_s <= CONTROL_PERIOD_S:
            self._active_sweep_commit_at = now + plan.start_delay_s

    def _drive_active_sweep_knock(self, now: float) -> None:
        """Сам бросок: полный момент только пока привод реально отстаёт.

        ``setPosition()`` — это PID, отслеживающий трапецеидальный профиль
        скорости: пока привод не отстаёт от графика, закон управления не
        берёт весь запас `maxTorque`, а подаёт ровно столько, сколько нужно
        для слежения. Живой прогон это подтвердил: при броске по товару,
        который проскальзывает вдоль лопатки (а не увлекается ею), омега
        ровно выходит на `vmax` по расписанию — то есть регулятор ни разу не
        запросил больше момента, хотя запас не исчерпан.

        Прямой ``setTorque(±maxTorque)`` даёт больше нормальной силы прижима
        -> больше доступное трение -> меньше проскальзывание, товар едет
        ВМЕСТЕ с лопаткой, а не по ней. Потолок момента (PROTO ``maxTorque``)
        при этом не поднимается — используется то, что и так разрешено.

        ВАЖНО (найдено этим же прогоном): ``RotationalMotor.maxPosition`` —
        это диапазон, который проверяет ``setPosition()``, а НЕ физический
        стопор шарнира. При управлении моментом мимо этой проверки привод
        реально проезжает дальше `deploy_angle` (лог: `too big requested
        position: 3.87 > 3.14`). Поэтому момент подаётся только пока
        измеренный угол СТРОГО не достиг ``deploy_angle`` в направлении хода
        (не «близко», а «ещё не доехал») — направленная проверка, а не
        симметричный допуск, иначе перелёт мимо допуска остаётся неотловленным
        и продолжает расти. И момент разрешён только пока привод отстаёт от
        СВОБОДНОГО (ненагруженного) профиля хода (``predicted_knock_state``) —
        как только фактический угол догнал график, дальше решает штатный,
        уже проверенный ``setPosition()`` с его собственным торможением у
        цели: он не даёт перелёта ни для одного из уже подтверждённых
        случаев (box/pouf/plate), поэтому именно на нём и заканчивается
        разгон, а не на произвольном допуске.
        """
        self._update_actuator_state(now)
        direction = 1.0 if self.deploy_angle >= self.rest_angle else -1.0
        actual_angle = float(self.sensor.getValue())
        if direction * (actual_angle - self.deploy_angle) >= -ANGLE_TOLERANCE_RAD:
            self.motor.setPosition(self.deploy_angle)
            self._last_commanded_angle = self.deploy_angle
            return
        elapsed = now - (self._active_sweep_knock_started_at or now)
        predicted_phi, _predicted_omega = (
            self.active_sweep_planner.predicted_knock_state(elapsed)
        )
        lag = direction * (predicted_phi - actual_angle)
        if lag > ANGLE_TOLERANCE_RAD:
            self.motor.setTorque(direction * float(self.motor.getMaxTorque()))
        else:
            self.motor.setPosition(self.deploy_angle)
            self._last_commanded_angle = self.deploy_angle

    def _update_geometric_plan(
        self,
        now: float,
        product: tray_planner.ProductState,
        distance: float,
    ) -> None:
        """Один MPC-такт; после старта недостижимость никогда не retract."""
        if now < self.next_plan_t:
            return
        self.next_plan_t = now + CONTROL_PERIOD_S
        self._update_actuator_state(now)
        try:
            result = tray_planner.plan(
                self.sorting_node, product,
                omega_max=float(self.motor.getMaxVelocity()),
                # Сколько времени осталось до подхода товара: верхняя
                # граница осмысленной задержки старта взмаха.
                approach_time_s=max(0.0, distance) / max(self.belt_speed_m_s, 1e-6),
                # Фактический угол шарнира — часть состояния MPC. Без него
                # модель каждый такт прогнозирует систему из угла покоя,
                # даже когда ковш физически уже развёрнут.
                current_angle=float(self.sensor.getValue()),
                # Скорость шарнира столь же важна: при ненулевой phi_dot
                # привод не может мгновенно остановиться или разогнаться в
                # другую сторону. Она измерена по двум датчиковым отсчётам.
                current_omega=self._current_angular_velocity,
            )
        except Exception:
            print(
                f"[tray_controller x={self.trigger_x}] MPC: ошибка "
                "планировщика; переход в FAULT без полного взмаха:"
            )
            traceback.print_exc()
            self._enter_terminal_state(FAULT, "исключение планировщика")
            return
        self._draw_planner_view(product, result)

        if not result.feasible:
            # До старта ждём, после старта замораживаем фактический угол.
            # Ни счётчик, ни таймаут не имеют права инициировать обратный ход.
            self._hold_position()
            if self._last_plan_feasible is not False:
                print(
                    f"[tray_controller x={self.trigger_x}] MPC: допустимый "
                    f"план не найден (вынос {1000 * result.outside_distance_m:.0f} мм) "
                    "— удерживаю фактический угол, жду геометрического события"
                )
            self._last_plan_feasible = False
            if os.environ.get("SIMCV_TRAY_DEBUG_ANGLE"):
                print(
                    f"[tray_debug] distance={distance:.3f} "
                    f"pos=({product.center[0]:.3f},{product.center[1]:.3f}) "
                    f"yaw_deg={math.degrees(product.yaw):.2f} "
                    f"phi_deg={math.degrees(float(self.sensor.getValue())):.1f} "
                    f"feasible=False outside_mm={1000*result.outside_distance_m:.1f} "
                    f"n_feas={result.diagnostics.get('n_feasible_samples')}"
                )
            return

        self._last_plan_feasible = True
        if self.state == TRACKING:
            self.state = SWEEPING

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

    def _update_terminal_wait(self) -> None:
        """Ждать освобождения swept-area в TRANSFERRED/MISSED/FAULT."""
        self._hold_position()
        if self.active_item is None:
            return
        product = self._product_state(
            self.active_item["node"], self.active_item["contour"],
        )
        if self._clear_for_retraction(product):
            self._clear_origin_state = self.state
            self.state = CLEARING

    def _update_clearing(self, now: float) -> None:
        """Повторно подтвердить clear на следующем physics tick и retract."""
        self._hold_position()
        if self.active_item is None:
            return
        product = self._product_state(
            self.active_item["node"], self.active_item["contour"],
        )
        if not self._clear_for_retraction(product):
            self.state = self._clear_origin_state or FAULT
            self._clear_origin_state = None
            return
        self._start_mpc_retract(now)

    def _record_sysid_physics_step(self, now: float) -> None:
        """Снять ground truth на КАЖДОМ шаге физики Webots.

        Частота записи намеренно отвязана от частоты планировщика. При такте
        MPC 10 Гц один «одношаговый» интервал соответствовал бы 0.1 с, то
        есть 100 мм пути товара при 1 м/с — внутри такого интервала система
        успевает пройти последовательность «только источник -> контакт ->
        обе ленты», и сравнение мерило бы уже маленький rollout со сменой
        контактных режимов, а не локальную модель F(q,u).

        Сохраняется и ``phi1``, а не только вычисленная ``omega``: иначе
        нельзя потом проверить, насколько допущение phi(t)=phi0+omega*t
        соответствовало реальному ходу шарнира.
        """
        if not self._sysid_dir:
            return
        if self.active_item is None:
            self._sysid_prev = None
            return

        product = self._product_state(
            self.active_item["node"], self.active_item["contour"],
        )
        pose = (product.center[0], product.center[1], product.yaw)
        phi = float(self.sensor.getValue())

        prev = self._sysid_prev
        if prev is None:
            self._sysid_prev = (pose, phi, now, None)
            return
        (px, py, pyaw), phi0, t0, omega0 = prev
        dt = now - t0
        if dt <= 0.0:
            return
        dphi = math.atan2(math.sin(phi - phi0), math.cos(phi - phi0))
        omega1 = dphi / dt
        self._sysid_prev = (pose, phi, now, omega1)
        # Для q0 нужна скорость В НАЧАЛЕ интервала. На первом интервале она
        # ещё не наблюдалась, поэтому этот переход честно пропускается.
        if omega0 is None:
            return

        self._sysid_rows.append({
            "x0": px, "y0": py, "yaw0": pyaw,
            "x1": pose[0], "y1": pose[1], "yaw1": pose[2],
            "phi0": phi0, "phi1": phi,
            "omega0": omega0, "omega1": omega1,
            # Совместимость со старыми анализаторами: средняя скорость
            # текущего physics-step совпадает с omega1.
            "omega": omega1, "dt": dt,
            "contour_index": self._sysid_contour_index,
            "scan_id": str(self.active_item.get("scan_id", "")),
            "product_id": str(self.active_item.get("product_id", "")),
            "product_name": str(
                self.active_item.get("product_id", "")
            ).rsplit("#", 1)[0],
        })

    def _flush_sysid(self) -> None:
        """Сбросить накопленные наблюдения в .npz вместе с геометрией узла."""
        if not self._sysid_dir or not self._sysid_rows:
            return
        import numpy as _np

        out_dir = Path(self._sysid_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        label = "_".join(sorted(self.trigger_classes))
        path = out_dir / f"sysid_{label}_{len(list(out_dir.glob('sysid_*.npz')))}.npz"
        keys = ["x0", "y0", "yaw0", "x1", "y1", "yaw1",
                "phi0", "phi1", "omega0", "omega1", "omega", "dt",
                "contour_index"]
        data = {k: _np.array([r[k] for r in self._sysid_rows], float) for k in keys}
        data["scan_id"] = _np.asarray([r["scan_id"] for r in self._sysid_rows])
        data["product_id"] = _np.asarray([
            r["product_id"] for r in self._sysid_rows
        ])
        data["product_name"] = _np.asarray([
            r["product_name"] for r in self._sysid_rows
        ])
        # На первом этапе в sysid записывается именно footprint физического
        # Product.boundingObject (сейчас Box), а не лазерный контур. Так
        # one-step benchmark сравнивает только contact dynamics при одной и
        # той же геометрии Webots и predictive model.
        for i, contour in enumerate(self._sysid_contours):
            data[f"contour_{i}"] = _np.asarray(contour, float)
        data["contours_count"] = _np.array([len(self._sysid_contours)])
        node = self.sorting_node
        data["tray_pivot"] = _np.asarray(node.tray_pivot, float)
        data["source_polygon"] = self._sysid_geom["source"].polygon
        data["source_velocity"] = self._sysid_geom["source"].velocity
        data["source_centerline"] = self._sysid_geom["source"].centerline
        data["target_polygon"] = self._sysid_geom["target"].polygon
        data["target_velocity"] = self._sysid_geom["target"].velocity
        data["target_centerline"] = self._sysid_geom["target"].centerline
        for i, part in enumerate(node.tray_polygon_local):
            data[f"tray_part_{i}"] = _np.asarray(part, float)
        data["tray_parts_count"] = _np.array([len(node.tray_polygon_local)])
        _np.savez(path, **data)
        print(f"[sysid] {len(self._sysid_rows)} наблюдений -> {path}")
        self._sysid_rows = []

    def _ensure_planner_view(self) -> bool:
        """Открыть окно карты, если ещё не открыто. True — окно готово.

        Вынесено из ``_draw_planner_view``, чтобы карту можно было показать
        СРАЗУ при старте (пустая сцена: зоны, дорожка, ковш в покое), не
        дожидаясь первого товара — геометрию лотка видно до того, как
        появится что сортировать.
        """
        if not self.show_planner_view or self.sorting_node is None:
            return False
        if self.planner_view is not None:
            return True
        try:
            from simcv.tray_viz import PlannerView

            label = "/".join(sorted(self.trigger_classes))
            self.planner_view = PlannerView(
                self.sorting_node, f"Лоток {label}: геометрический MPC",
            )
            return True
        except Exception:
            print("[tray_controller] Не удалось открыть окно планировщика:")
            traceback.print_exc()
            self.show_planner_view = False
            return False

    def _draw_planner_view(self, product: tray_planner.ProductState, result) -> None:
        """Неблокирующее 2D-окно карты планировщика — диагностика для
        человека (``simcv.tray_viz``), как pyvista-окно 3D-реконструкции у
        ``reconstruction_controller.py``. Отключается той же переменной
        окружения (``SIMCV_WEBOTS_RECON_WINDOW=0``, см. ``scripts/webots/run.py``
        в batch-режиме), чтобы автоматические прогоны не плодили окна.
        """
        if not self._ensure_planner_view():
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

    def _start_mpc_retract(self, now: float) -> None:
        """Начать возврат только после подтверждённого CLEARING."""
        self._flush_sysid()
        self.motor.setPosition(self.rest_angle)
        self.state = RETRACTING
        self.state_deadline = now + self._sweep_timeout(self.rest_angle)
        self.active_item = None
        self._clear_origin_state = None

    def _update_mpc_retracting(self, now: float) -> None:
        reached = (
            abs(float(self.sensor.getValue()) - self.rest_angle)
            <= ANGLE_TOLERANCE_RAD
        )
        timed_out = self.state_deadline is not None and now >= self.state_deadline
        if reached:
            self.state = "idle"
            self.state_deadline = None
            self._last_commanded_angle = self.rest_angle
            return
        if timed_out:
            # Товар уже был геометрически clear, но привод не вернулся. Не
            # объявляем ложный idle и не запускаем следующий товар.
            self._hold_position()
            self.state = FAULT
            print(
                f"[tray_controller x={self.trigger_x}] fault: "
                "привод не вернулся в угол покоя до deadline"
            )

    def run(self) -> None:
        print(
            f"[tray_controller] classes={sorted(self.trigger_classes)} "
            f"trigger_x={self.trigger_x} reference={self.args.reference_def}"
        )
        node = self.sorting_node
        print(
            "[tray_controller] геометрия: "
            f"source_x={node.source_x_range}, "
            f"source_width={node.belt_width_m:.3f} м, "
            f"target_x={node.target_centerline_x:.6f}, "
            f"target_y={node.target_y_range}, "
            f"target_width={node.target_width_m:.3f} м, "
            f"v_source={node.source_velocity}, "
            f"v_target={node.target_velocity}"
        )
        if self._parked:
            print(
                "[tray_controller] РЕЖИМ НЕПОДВИЖНОГО ПЛУГА: лопатка выставлена "
                f"на {math.degrees(self.deploy_angle):.0f}°, планировщик отключён"
            )
        while self.robot.step(self.time_step) != -1:
            now = self.robot.getTime()
            self._record_sysid_physics_step(now)
            self._discover_products()
            self._consume_broadcasts()

            if self._parked:
                # Диагностический режим SIMCV_TRAY_PARK: лопатка стоит в
                # конечном положении, phi_dot=0, MPC не работает вовсе. Так
                # проверяется САМА механическая схема плуга — уводит ли лента
                # товар вдоль неподвижной наклонной грани на ветвь. Если нет,
                # то дефект в компоновке или в контактной физике, и никакой
                # подбор (t_start, omega, phi_end) его не исправит.
                #
                # Товар при этом продолжает отслеживаться, поэтому SIMCV_SYSID_OUT
                # в этом же прогоне пишет ground truth ровно того режима
                # (source + неподвижная лопатка), на котором надо сверять
                # локальную контактную модель.
                if self._sweep_test:
                    # SIMCV_TRAY_SWEEP_TEST: медленный проход 0 -> deploy и
                    # обратно с печатью ЗАДАННОГО и ФАКТИЧЕСКОГО угла. Отвечает
                    # на вопрос, крутится ли шарнир вообще, в какую сторону и
                    # не упирается ли ковш в раму конвейера: расхождение
                    # команда/датчик, которое не сходится со временем, — это
                    # механический упор, а не отставание привода.
                    period = 2.0 * self._sweep_test
                    phase = (now % period) / self._sweep_test
                    frac = phase if phase <= 1.0 else 2.0 - phase
                    target = self.rest_angle + frac * (self.deploy_angle - self.rest_angle)
                    self.motor.setPosition(target)
                    if now - self._sweep_test_last >= 0.25:
                        self._sweep_test_last = now
                        actual = self.sensor.getValue()
                        print(
                            f"[sweep_test] t={now:6.2f} c  задано={math.degrees(target):7.2f}° "
                            f"факт={math.degrees(actual):7.2f}° "
                            f"расхождение={math.degrees(target - actual):+7.2f}°"
                        )
                else:
                    self.motor.setPosition(self.deploy_angle)
                if self.state == "idle" and self.tracked:
                    self.active_item = self.tracked.popleft()
                    self._sysid_prev = None
                    if self._sysid_dir:
                        self._sysid_contours.append(
                            self._collision_footprint_local(self.active_item["node"])
                        )
                        self._sysid_contour_index = float(len(self._sysid_contours) - 1)
                continue

            if self._simple_schedule_enabled():
                self._update_simple_schedule(now)
                continue

            if self.state == TRACKING:
                self._update_tracking(now)
                continue
            if self.state == SWEEPING:
                self._update_sweeping(now)
                continue
            if self.state in (TRANSFERRED, MISSED, FAULT):
                self._update_terminal_wait()
                continue
            if self.state == CLEARING:
                self._update_clearing(now)
                continue
            if self.state == RETRACTING:
                self._update_mpc_retracting(now)
                continue

            # state == "idle"
            if self.tracked:
                self.active_item = self.tracked.popleft()
                self.state = TRACKING
                self.next_plan_t = now
                self._current_angular_velocity = 0.0
                self._last_angle_sample = None
                self._last_commanded_angle = float(self.sensor.getValue())
                self._last_plan_feasible = None
                self._clear_origin_state = None
                self._sysid_prev = None
                self._active_sweep_commit_at = None
                self._active_sweep_knock_started_at = None
                if self._sysid_dir:
                    self._sysid_contours.append(
                        self._collision_footprint_local(
                            self.active_item["node"],
                        )
                    )
                    self._sysid_contour_index = float(len(self._sysid_contours) - 1)
                if self.planner_view is not None:
                    self.planner_view.reset_trail()
                continue
            if not self.labeled:
                continue
            # Полный взмах по строковому протоколу (без контура) в
            # геометрическом MPC-режиме не подменяет ошибку входного
            # протокола потенциально опасным движением.
            _node, category = self.labeled.popleft()
            print(
                f"[tray_controller x={self.trigger_x}] класс={category}: "
                "сообщение без контура проигнорировано в MPC-режиме"
            )

        # При штатном завершении Webots сохранить и незавершённый sysid-
        # фрагмент. Без этого ранняя остановка мира теряла все строки после
        # последнего безопасного возврата.
        self._flush_sysid()


if __name__ == "__main__":
    TrayController().run()
