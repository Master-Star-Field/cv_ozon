import numpy as np
import pytest

from simcv import tray_protocol


def test_contour_frame_round_trip_with_rotated_sensor_and_product():
    contour_sensor = np.array([
        [-0.10, -0.04], [0.10, -0.04], [0.10, 0.04], [-0.10, 0.04],
    ])
    sensor_yaw = np.deg2rad(180.0)
    product_yaw = np.deg2rad(35.0)
    local = tray_protocol.contour_to_product_local(
        contour_sensor,
        sensor_yaw_world=sensor_yaw,
        product_yaw_world=product_yaw,
    )
    world = tray_protocol.product_local_to_world(
        local, np.zeros(2), product_yaw,
    )
    expected_world = contour_sensor @ tray_protocol.rotation_2d(sensor_yaw).T
    np.testing.assert_allclose(world, expected_world, atol=1e-12)


def test_v2_decision_accepts_only_explicit_product_local_meters():
    event = {
        "type": "laser_decision",
        "version": 2,
        "scan_id": 7,
        "product_id": "box_0#42",
        "category": "C",
        "contour_frame": "product_local",
        "contour_m": [[-0.1, -0.05], [0.1, -0.05], [0.0, 0.1]],
        "yaw_rad": 0.2,
        "scan_ended_s": 1.5,
        "length_mm": 400.0,
        "speed_mm_s": 1000.0,
        "laser_x_m": 2.5,
        "direction": -1.0,
    }
    parsed = tray_protocol.LaserDecision.from_mapping(event)
    assert parsed.scan_id == "7"
    assert parsed.product_id == "box_0#42"
    assert parsed.category == "C"
    assert parsed.contour_local_m.shape == (3, 2)


@pytest.mark.parametrize(
    "change",
    [
        {"version": 1},
        {"contour_frame": "conveyor"},
        {"contour_m": None, "contour_mm": [[0, 0], [1, 0], [0, 1]]},
        {"scan_id": ""},
        {"scan_id": None},
        {"product_id": ""},
        {"product_id": None},
        {"category": None},
        {"contour_m": [[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]]},
        {"contour_m": [[-0.1, -0.1], [0.1, -0.1], [0.0, 0.0],
                       [0.1, 0.1], [-0.1, 0.1]]},
        {"contour_m": [[-0.1, -0.1], [0.1, 0.1], [-0.1, 0.1],
                       [0.1, -0.1]]},
        {"contour_m": [[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]]},
    ],
)
def test_ambiguous_or_unidentified_decision_is_rejected(change):
    event = {
        "type": "laser_decision",
        "version": 2,
        "scan_id": "scan-1",
        "product_id": "product-1",
        "category": "D",
        "contour_frame": "product_local",
        "contour_m": [[-0.05, -0.05], [0.05, -0.05], [0.0, 0.1]],
        "yaw_rad": 0.0,
    }
    event.update(change)
    with pytest.raises((TypeError, ValueError)):
        tray_protocol.LaserDecision.from_mapping(event)
