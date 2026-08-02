"""Контракт чтения старого и physics-step sysid форматов."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.benchmarks.one_step_model_benchmark import (
    classify_mode,
    contours_from_dataset,
    initial_twists_from_dataset,
    tray_motion_from_dataset,
)
from simcv import projected_kinematics as pk
from simcv.rollout_models import Pose2D


def test_exact_contour_schema_selects_contour_for_each_row():
    triangle = np.array([[0.0, 0.1], [-0.1, -0.1], [0.1, -0.1]])
    rectangle = np.array([[-0.2, -0.1], [0.2, -0.1], [0.2, 0.1], [-0.2, 0.1]])
    data = {
        "x0": np.zeros(3),
        "contour_index": np.array([1.0, 0.0, 1.0]),
        "contour_0": triangle,
        "contour_1": rectangle,
        "contours_count": np.array([2]),
    }
    rows, indices, schema = contours_from_dataset(data)
    assert indices.tolist() == [1, 0, 1]
    assert rows[0] == pytest.approx(rectangle)
    assert rows[1] == pytest.approx(triangle)
    assert rows[2] == pytest.approx(rectangle)
    assert schema == "exact contour_N"


def test_legacy_half_extents_schema_remains_supported():
    data = {
        "x0": np.zeros(2),
        "hl": np.array([0.2, 0.3]),
        "hw": np.array([0.1, 0.15]),
    }
    rows, indices, schema = contours_from_dataset(data)
    assert indices.tolist() == [0, 0]
    assert rows[0] == pytest.approx(np.array([
        [0.2, 0.1], [-0.2, 0.1], [-0.2, -0.1], [0.2, -0.1],
    ]))
    assert np.ptp(rows[1][:, 0]) == pytest.approx(0.6)
    assert schema == "legacy hl/hw"


def test_phi0_phi1_are_primary_and_wrap_across_pi():
    data = {
        "phi0": np.array([3.10, 0.2]),
        "phi1": np.array([-3.10, 0.3]),
        "omega": np.array([-999.0, -999.0]),
        "dt": np.array([0.1, 0.2]),
    }
    phi0, omega, schema = tray_motion_from_dataset(data)
    expected_first = np.arctan2(np.sin(-6.2), np.cos(-6.2)) / 0.1
    assert phi0 == pytest.approx(data["phi0"])
    assert omega == pytest.approx([expected_first, 0.5])
    assert schema == "measured phi0/phi1"


def test_legacy_phi0_omega_schema_remains_supported():
    data = {
        "phi0": np.array([0.1]),
        "omega": np.array([1.25]),
        "dt": np.array([0.02]),
    }
    _, omega, schema = tray_motion_from_dataset(data)
    assert omega == pytest.approx([1.25])
    assert schema == "legacy phi0/omega"


def test_initial_twist_uses_previous_completed_physics_step_only():
    data = {
        "x0": np.array([0.0, 0.02, 5.0]),
        "y0": np.array([0.0, -0.01, 0.0]),
        "yaw0": np.array([0.0, 0.04, 0.0]),
        "x1": np.array([0.02, 0.03, 5.5]),
        "y1": np.array([-0.01, -0.02, 0.0]),
        "yaw1": np.array([0.04, 0.05, 0.0]),
        "dt": np.array([0.02, 0.02, 0.02]),
    }
    indices = np.array([0, 0, 1])
    twists = initial_twists_from_dataset(data, indices, np.array([1.0, 0.0]))
    assert twists[0] == pytest.approx([1.0, 0.0, 0.0])
    assert twists[1] == pytest.approx([1.0, -0.5, 2.0])
    # Новый contour_index не наследует скорость другого товара.
    assert twists[2] == pytest.approx([1.0, 0.0, 0.0])


def test_mode_a_is_only_source_belt_without_tray_contact():
    source = pk.BeltRegion(
        polygon=np.array([[-2.0, -0.5], [0.0, -0.5],
                          [0.0, 0.5], [-2.0, 0.5]]),
        velocity=np.array([1.0, 0.0]),
        centerline=np.array([[-2.0, 0.0], [0.0, 0.0]]),
    )
    target = pk.BeltRegion(
        polygon=np.array([[0.0, -0.5], [2.0, -0.5],
                          [2.0, 0.5], [0.0, 0.5]]),
        velocity=np.array([1.0, 0.0]),
        centerline=np.array([[0.0, 0.0], [2.0, 0.0]]),
    )
    node = pk.KinematicNode(
        belts=(source, target), source_index=0, target_index=1,
        tray_pivot=np.array([10.0, 10.0]),
        tray_parts_local=(np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]]),),
        angle_limits=(0.0, np.pi),
    )
    contour = np.array([
        [-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1],
    ])

    assert classify_mode(node, contour, Pose2D(-1.0, 0.0, 0.0), 0.0) == "A"
    assert classify_mode(node, contour, Pose2D(1.0, 0.0, 0.0), 0.0) == "T"
    assert classify_mode(node, contour, Pose2D(3.0, 0.0, 0.0), 0.0) == "U"
