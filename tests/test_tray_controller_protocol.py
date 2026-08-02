"""Контракт идентификации между SensorRig и контроллером лотка."""
from __future__ import annotations

from collections import deque
import json
from types import SimpleNamespace

import numpy as np

from webots.controllers.tray_controller import tray_controller as module


class _StringField:
    def __init__(self, value: str) -> None:
        self.value = value

    def getSFString(self) -> str:
        return self.value


class _Node:
    def __init__(self, node_id: int, name: str) -> None:
        self.node_id = node_id
        self.name = name

    def getId(self) -> int:
        return self.node_id

    def getField(self, name: str):
        return _StringField(self.name) if name == "name" else None

    @staticmethod
    def getTypeName() -> str:
        return "Product"


class _Receiver:
    def __init__(self, messages: list[str]) -> None:
        self.messages = deque(messages)

    def getQueueLength(self) -> int:
        return len(self.messages)

    def getString(self) -> str:
        return self.messages[0]

    def nextPacket(self) -> None:
        self.messages.popleft()


def _event(product_id: str, scan_id: str = "scan-7") -> str:
    return json.dumps({
        "type": "laser_decision",
        "version": 2,
        "scan_id": scan_id,
        "product_id": product_id,
        "category": "C",
        "contour_frame": "product_local",
        "contour_m": [[-0.1, -0.05], [0.1, -0.05], [0.0, 0.1]],
        "yaw_rad": 0.0,
        "scan_ended_s": 1.5,
        "length_mm": 400.0,
        "speed_mm_s": 1000.0,
        "laser_x_m": 2.5,
        "direction": -1.0,
    })


def _controller(messages: list[str], first: _Node, second: _Node):
    instance = module.TrayController.__new__(module.TrayController)
    instance.receiver = _Receiver(messages)
    instance.pending = deque([first, second])
    instance.products_by_tracking_id = {
        module.TrayController._tracking_id(first): first,
        module.TrayController._tracking_id(second): second,
    }
    instance.consumed_scan_ids = set()
    instance.pending_decisions = {}
    instance.trigger_classes = {"C"}
    instance.trigger_x = 0.0
    instance.sorting_node = SimpleNamespace()
    instance.tracked = deque()
    instance.labeled = deque()
    return instance


def test_v2_event_uses_product_id_instead_of_fifo_order():
    first = _Node(11, "first")
    second = _Node(22, "second")
    controller = _controller(
        [_event(module.TrayController._tracking_id(second))], first, second,
    )

    controller._consume_broadcasts()

    assert len(controller.tracked) == 1
    item = controller.tracked[0]
    assert item["node"] is second
    assert item["scan_id"] == "scan-7"
    np.testing.assert_allclose(
        item["contour"],
        [[-0.1, -0.05], [0.1, -0.05], [0.0, 0.1]],
    )
    # Первый товар остаётся для старого строкового протокола; второй удалён.
    assert list(controller.pending) == [first]


def test_duplicate_scan_id_does_not_enqueue_product_twice():
    first = _Node(11, "first")
    second = _Node(22, "second")
    product_id = module.TrayController._tracking_id(second)
    payload = _event(product_id)
    controller = _controller([payload, payload], first, second)

    controller._consume_broadcasts()

    assert len(controller.tracked) == 1


def test_unknown_product_is_retried_after_tracker_discovers_node():
    first = _Node(11, "first")
    second = _Node(22, "second")
    product_id = module.TrayController._tracking_id(second)
    controller = _controller([_event(product_id)], first, second)
    controller.products_by_tracking_id.pop(product_id)

    controller._consume_broadcasts()

    assert not controller.tracked
    assert "scan-7" in controller.pending_decisions
    assert "scan-7" not in controller.consumed_scan_ids

    controller.products_by_tracking_id[product_id] = second
    controller._consume_broadcasts()

    assert len(controller.tracked) == 1
    assert controller.tracked[0]["node"] is second
    assert "scan-7" not in controller.pending_decisions
    assert "scan-7" in controller.consumed_scan_ids


def test_collision_footprint_matches_product_box_fields():
    class _VecField:
        def __init__(self, value):
            self.value = value

        def getSFVec3f(self):
            return self.value

    node = _Node(1, "box")
    fields = {
        "collisionSize": _VecField((0.4, 0.2, 0.3)),
        "collisionCenter": _VecField((0.02, -0.01, 0.15)),
    }
    node.getField = fields.get

    contour = module.TrayController._collision_footprint_local(node)

    np.testing.assert_allclose(
        contour,
        [[0.22, 0.09], [-0.18, 0.09], [-0.18, -0.11], [0.22, -0.11]],
    )


def test_sysid_flush_writes_physics_step_schema(tmp_path):
    controller = module.TrayController.__new__(module.TrayController)
    controller._sysid_dir = str(tmp_path)
    controller.trigger_classes = {"C"}
    controller._sysid_rows = [{
        "x0": 0.0, "y0": 0.0, "yaw0": 0.0,
        "x1": 0.001, "y1": -0.002, "yaw1": 0.003,
        "phi0": 0.1, "phi1": 0.11,
        "omega0": 0.9, "omega1": 1.0, "omega": 1.0,
        "dt": 0.01, "contour_index": 0.0,
        "scan_id": "scan-1", "product_id": "box_0#42",
        "product_name": "box_0",
    }]
    contour = np.array([
        [-0.2, -0.1], [0.2, -0.1], [0.2, 0.1], [-0.2, 0.1],
    ])
    controller._sysid_contours = [contour]
    belt = SimpleNamespace(
        polygon=np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float),
        velocity=np.array([1.0, 0.0]),
        centerline=np.array([[-1.0, 0.0], [1.0, 0.0]]),
    )
    controller._sysid_geom = {"source": belt, "target": belt}
    controller.sorting_node = SimpleNamespace(
        tray_pivot=(0.0, 0.0), tray_polygon_local=[contour],
    )

    controller._flush_sysid()

    paths = list(tmp_path.glob("sysid_C_*.npz"))
    assert len(paths) == 1
    with np.load(paths[0], allow_pickle=False) as data:
        assert data["phi0"] == [0.1]
        assert data["phi1"] == [0.11]
        assert data["omega0"] == [0.9]
        assert data["omega1"] == [1.0]
        assert data["scan_id"].tolist() == ["scan-1"]
        assert data["product_id"].tolist() == ["box_0#42"]
        assert data["product_name"].tolist() == ["box_0"]
        np.testing.assert_allclose(data["contour_0"], contour)
