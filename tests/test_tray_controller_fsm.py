"""Unit-тесты автомата лотка без запуска Webots.

Тестируется только диспетчеризация состояний и геометрический interlock
возврата. Качество ``simcv.tray_planner`` проверяется отдельно.
"""
from __future__ import annotations

from collections import deque
import json
from types import SimpleNamespace

import numpy as np
import pytest

from simcv import tray_planner
from webots.controllers.tray_controller import tray_controller as controller_module


class FakeSensor:
    def __init__(self, angle: float = 0.0) -> None:
        self.angle = angle

    def getValue(self) -> float:
        return self.angle


class FakeMotor:
    def __init__(self) -> None:
        self.commands: list[float] = []

    def setPosition(self, angle: float) -> None:
        self.commands.append(float(angle))

    @staticmethod
    def getMaxVelocity() -> float:
        return 4.0

    @staticmethod
    def getAcceleration() -> float:
        return 10.0


class FakeNode:
    def __init__(self, node_id: int) -> None:
        self.node_id = int(node_id)

    def getId(self) -> int:
        return self.node_id


class FakeReceiver:
    def __init__(self, messages: list[str]) -> None:
        self.messages = deque(messages)

    def getQueueLength(self) -> int:
        return len(self.messages)

    def getString(self) -> str:
        return self.messages[0]

    def nextPacket(self) -> None:
        self.messages.popleft()


def _sorting_node() -> tray_planner.SortingNode:
    arm = np.array([
        [-0.05, 0.05], [0.05, 0.05], [0.05, 0.65], [-0.05, 0.65],
    ])
    return tray_planner.SortingNode(
        target_centerline_x=0.0,
        target_y_range=(0.0, 2.0),
        source_centerline_y=-0.5,
        source_x_range=(-2.0, 2.0),
        belt_width_m=0.6,
        safe_margin_m=0.05,
        tray_pivot=(0.0, 0.0),
        tray_polygon_local=[arm],
        angle_limits=(0.0, np.pi / 2),
        target_velocity=(0.0, 1.0),
        source_velocity=(1.0, 0.0),
        angular_rate_max=4.0,
        angular_acceleration=10.0,
    )


def _product(
    x: float,
    y: float,
    *,
    length: float = 0.2,
    width: float = 0.2,
) -> tray_planner.ProductState:
    return tray_planner.ProductState.from_box(
        center=(x, y), yaw=0.0, length=length, width=width,
    )


def _controller(product: tray_planner.ProductState, angle: float = 0.0):
    """Создать TrayController без Webots Supervisor и без вызова __init__."""
    instance = controller_module.TrayController.__new__(
        controller_module.TrayController,
    )
    holder = {"product": product}
    instance.args = SimpleNamespace(reverse=False)
    instance.trigger_x = 0.0
    instance.rest_angle = 0.0
    instance.deploy_angle = np.pi / 2
    instance.sensor = FakeSensor(angle)
    instance.motor = FakeMotor()
    instance.robot = SimpleNamespace(getTime=lambda: 0.0)
    instance.sorting_node = _sorting_node()
    instance.belt_speed_m_s = 1.0
    instance.engage_lead_s = 2.0
    instance.active_item = {
        "node": object(), "contour": product.contour.copy(),
    }
    instance.next_plan_t = 0.0
    instance._current_angular_velocity = 0.0
    instance._last_angle_sample = None
    instance._last_commanded_angle = angle
    instance._last_plan_feasible = None
    instance._return_sweep_cache = {}
    instance._clear_origin_state = None
    instance._sysid_dir = None
    instance._sysid_rows = []
    instance.state_deadline = None
    instance.show_planner_view = False
    instance.planner_view = None
    instance._product_state = lambda _node, _contour: holder["product"]
    instance._product_x = lambda _node: float(holder["product"].center[0])
    return instance, holder


def _laser_event(
    *,
    scan_id: str = "scan-1",
    product_id: str = "box-b#2",
    contour_m: list[list[float]] | None = None,
) -> dict:
    return {
        "type": "laser_decision",
        "version": 2,
        "scan_id": scan_id,
        "product_id": product_id,
        "category": "C",
        "contour_frame": "product_local",
        "contour_m": contour_m or [
            [-0.10, -0.05], [0.10, -0.05], [0.10, 0.05], [-0.10, 0.05],
        ],
        # Ненулевой yaw проверяет, что контроллер не поворачивает уже
        # product-local контур повторно.
        "yaw_rad": 0.73,
        # Кинематика скана: обязательная часть протокола v2, её потребляет
        # разомкнутый BASELINE-планировщик (--simple-schedule).
        "scan_ended_s": 1.5,
        "length_mm": 400.0,
        "speed_mm_s": 1000.0,
        "laser_x_m": 2.5,
        "direction": -1.0,
    }


def _protocol_controller(messages: list[dict]):
    """Минимальный контроллер для проверки маршрутизации протокола v2."""
    instance = controller_module.TrayController.__new__(
        controller_module.TrayController,
    )
    first = FakeNode(1)
    addressed = FakeNode(2)
    instance.receiver = FakeReceiver([json.dumps(event) for event in messages])
    instance.trigger_classes = {"C"}
    instance.trigger_x = 0.0
    instance.sorting_node = _sorting_node()
    # FIFO намеренно начинается с другого товара: v2 обязан выбрать узел по
    # product_id, а не связать решение с первым обнаруженным Product.
    instance.pending = deque([first, addressed])
    instance.products_by_tracking_id = {
        "box-a#1": first,
        "box-b#2": addressed,
    }
    instance.consumed_scan_ids = set()
    instance.pending_decisions = {}
    instance.labeled = deque()
    instance.tracked = deque()
    return instance, first, addressed


def test_v2_routes_by_product_id_without_fifo_and_keeps_local_contour():
    contour = [
        [-0.10, -0.05], [0.10, -0.05], [0.10, 0.05], [-0.10, 0.05],
    ]
    instance, first, addressed = _protocol_controller([
        _laser_event(contour_m=contour),
    ])

    instance._consume_broadcasts()

    assert len(instance.tracked) == 1
    item = instance.tracked[0]
    assert item["node"] is addressed
    assert item["node"] is not first
    assert item["scan_id"] == "scan-1"
    assert item["product_id"] == "box-b#2"
    # yaw_rad относится к позе товара и не должен повторно применяться к
    # contour_m: contract уже гарантирует frame=product_local.
    np.testing.assert_allclose(item["contour"], contour)
    assert list(instance.pending) == [first]


def test_v2_duplicate_scan_id_is_consumed_only_once():
    event = _laser_event(scan_id="scan-repeat")
    instance, _, _ = _protocol_controller([event, event])

    instance._consume_broadcasts()

    assert len(instance.tracked) == 1
    assert instance.tracked[0]["scan_id"] == "scan-repeat"
    assert instance.consumed_scan_ids == {"scan-repeat"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda event: (event.pop("contour_m"), event.update({
            "contour_mm": [[-100, -50], [100, -50], [0, 50]],
        })),
        lambda event: event.update({"contour_frame": "sensor_centered"}),
        lambda event: event.pop("yaw_rad"),
    ],
    ids=["ambiguous-contour-mm", "wrong-frame", "missing-yaw"],
)
def test_invalid_v2_geometry_is_rejected_without_touching_fifo(mutate):
    event = _laser_event(scan_id="scan-invalid")
    mutate(event)
    instance, first, addressed = _protocol_controller([event])

    instance._consume_broadcasts()

    assert not instance.tracked
    assert not instance.labeled
    assert not instance.consumed_scan_ids
    assert list(instance.pending) == [first, addressed]


def test_hold_position_uses_actual_sensor_angle_not_old_command():
    instance, _ = _controller(_product(-1.0, -0.5), angle=0.42)
    instance._last_commanded_angle = 1.1

    instance._hold_position()

    assert instance.motor.commands[-1] == pytest.approx(0.42)
    assert instance._last_commanded_angle == pytest.approx(0.42)


def test_planner_exception_enters_fault_without_full_swing(monkeypatch):
    instance, _ = _controller(_product(-1.0, -0.5), angle=0.31)
    instance.state = controller_module.TRACKING

    def fail(*_args, **_kwargs):
        raise RuntimeError("ошибка оптимизатора")

    monkeypatch.setattr(controller_module.tray_planner, "plan", fail)
    instance._update_tracking(now=0.0)

    assert instance.state == controller_module.FAULT
    assert instance.motor.commands[-1] == pytest.approx(0.31)
    assert instance.motor.commands[-1] != pytest.approx(instance.deploy_angle)
    assert instance.active_item is not None


def test_feasible_plan_moves_tracking_to_sweeping(monkeypatch):
    instance, _ = _controller(_product(-1.0, -0.5), angle=0.0)
    instance.state = controller_module.TRACKING
    params = tray_planner.TrajectoryParams(
        t_start=0.0, omega=1.0, phi_end=0.5, phi0=0.0,
    )
    feasible = SimpleNamespace(
        feasible=True, params=params, outside_distance_m=0.0,
        diagnostics={},
    )
    monkeypatch.setattr(
        controller_module.tray_planner, "plan", lambda *_a, **_kw: feasible,
    )
    monkeypatch.setattr(
        controller_module.tray_planner, "angle_at", lambda *_a, **_kw: 0.1,
    )

    instance._update_tracking(now=0.0)

    assert instance.state == controller_module.SWEEPING
    assert instance.motor.commands[-1] == pytest.approx(0.1)


def test_infeasible_after_sweep_never_causes_retraction(monkeypatch):
    instance, _ = _controller(_product(-0.2, -0.5), angle=0.4)
    instance.state = controller_module.SWEEPING
    infeasible = SimpleNamespace(
        feasible=False,
        outside_distance_m=0.2,
        diagnostics={},
    )
    monkeypatch.setattr(
        controller_module.tray_planner, "plan", lambda *_a, **_kw: infeasible,
    )

    # Намеренно намного больше прежнего max_infeasible_ticks.
    for tick in range(40):
        instance._update_sweeping(now=0.11 * tick)

    assert instance.state == controller_module.SWEEPING
    assert instance.active_item is not None
    assert instance.motor.commands
    assert all(command == pytest.approx(0.4) for command in instance.motor.commands)


def test_success_requires_entire_footprint_inside_target_safe():
    inside, _ = _controller(_product(0.0, 1.0), angle=0.7)
    inside.state = controller_module.SWEEPING
    inside.next_plan_t = float("inf")
    inside._update_sweeping(now=0.0)
    assert inside.state == controller_module.TRANSFERRED

    # Центр внутри safe-зоны, но длинный footprint выступает за обе границы X.
    partial, _ = _controller(
        _product(0.0, 1.0, length=0.7, width=0.2), angle=0.7,
    )
    partial.state = controller_module.SWEEPING
    partial.next_plan_t = float("inf")
    partial._update_sweeping(now=0.0)
    assert partial.state == controller_module.SWEEPING


def test_transferred_waits_for_return_swept_area_to_clear():
    instance, holder = _controller(_product(0.0, 0.3), angle=np.pi / 2)
    instance.state = controller_module.TRANSFERRED

    # Товар пересекает положение руки при rest и потому всю область возврата.
    instance._update_terminal_wait()
    assert instance.state == controller_module.TRANSFERRED
    assert instance.motor.commands[-1] == pytest.approx(np.pi / 2)

    holder["product"] = _product(2.0, 2.0)
    instance._update_terminal_wait()
    assert instance.state == controller_module.CLEARING

    instance._update_clearing(now=1.0)
    assert instance.state == controller_module.RETRACTING
    assert instance.motor.commands[-1] == pytest.approx(instance.rest_angle)
    assert instance.active_item is None


def test_clearing_is_revalidated_before_retraction():
    instance, holder = _controller(_product(2.0, 2.0), angle=np.pi / 2)
    instance.state = controller_module.TRANSFERRED
    instance._update_terminal_wait()
    assert instance.state == controller_module.CLEARING

    # Между двумя physics ticks footprint снова оказался в опасной области.
    holder["product"] = _product(0.0, 0.3)
    instance._update_clearing(now=1.0)
    assert instance.state == controller_module.TRANSFERRED
    assert instance.motor.commands[-1] == pytest.approx(np.pi / 2)


def test_geometrically_passed_product_enters_missed():
    instance, _ = _controller(_product(2.0, -0.5), angle=0.25)
    instance.state = controller_module.SWEEPING

    instance._update_sweeping(now=0.0)

    assert instance.state == controller_module.MISSED
    assert instance.motor.commands[-1] == pytest.approx(0.25)
    assert instance.active_item is not None

