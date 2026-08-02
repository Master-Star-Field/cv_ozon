"""Юнит-тесты планировщика синхронизированного активного броска.

Синтетический узел ниже — не геометрия C/D (для неё есть офлайн-смоук на
реальном мире), а руками проверяемый случай: лопатка в покое (``phi=0``)
направлена вдоль local −X (заведомо НЕ в сторону target), а при взмахе к
``deploy=pi`` проходит через угол, где проекция скорости кромки на target
меняет знак. Числа подобраны так, чтобы порог считался в уме (см. комментарии
у каждого теста), а не только сверялся с самим кодом.
"""
from __future__ import annotations

import numpy as np
import pytest

from simcv import active_sweep_planner as asp
from simcv import tray_planner as tp


def _blade_polygon(length: float = 0.5, thickness: float = 0.02) -> np.ndarray:
    """В покое (``phi=0``) занимает local x∈[-length,0] — растёт от pivot
    вдоль −X, поэтому ``_blade_outward_axis`` должна вернуть (-1, 0)."""
    half_t = 0.5 * thickness
    return np.array([
        [-length, -half_t], [0.0, -half_t],
        [0.0, half_t], [-length, half_t],
    ])


def _node(**overrides) -> tp.SortingNode:
    base = dict(
        target_centerline_x=0.0,
        target_y_range=(0.0, 2.0),
        source_centerline_y=0.0,
        source_x_range=(-3.0, 3.0),
        belt_width_m=0.4,
        safe_margin_m=0.03,
        tray_pivot=(0.0, 0.0),
        tray_polygon_local=[_blade_polygon()],
        angle_limits=(0.0, np.pi),
        target_velocity=(0.0, 1.0),
        source_velocity=(-1.0, 0.0),
        angular_rate_max=4.0,
        angular_acceleration=10.0,
    )
    base.update(overrides)
    return tp.SortingNode(**base)


# --- translating_overlap_interval -------------------------------------------


def test_translating_overlap_interval_matches_hand_computed_arrival():
    """Квадрат 0.2×0.2 подходит к неподвижному квадрату со скоростью 1 м/с."""
    moving = np.array([[1.0, -0.1], [1.2, -0.1], [1.2, 0.1], [1.0, 0.1]])
    static = np.array([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]])
    interval = asp.translating_overlap_interval(
        moving, np.array([-1.0, 0.0]), static,
    )
    assert interval is not None
    enter, exit_ = interval
    # Ближний край movable (x=1.0) должен дойти до дальнего края static
    # (x=0.1) за 0.9 с; уйти — когда дальний край movable (x=1.2) проходит
    # ближний край static (x=-0.1), то есть за 1.3 с.
    assert enter == pytest.approx(0.9)
    assert exit_ == pytest.approx(1.3)


def test_translating_overlap_interval_none_when_permanently_offset():
    """Смещение по Y без Y-компоненты скорости: по этой оси SAT разделяет
    полигоны на любой t, включая отрицательные — значит пересечения нет
    НИКОГДА, а не только не в будущем (в отличие от «уезжает по той же
    прямой», где пересечение есть, просто в прошлом — это не баг: конечный
    интервал ``[t_enter, t_exit]`` включает отрицательные t по построению,
    у функции нет понятия «уже поздно», это решает вызывающая сторона)."""
    moving = np.array([[1.0, 1.0], [1.2, 1.0], [1.2, 1.2], [1.0, 1.2]])
    static = np.array([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]])
    assert asp.translating_overlap_interval(
        moving, np.array([-1.0, 0.0]), static,
    ) is None


# --- actuator_sweep_samples --------------------------------------------------


def test_actuator_sweep_samples_ends_at_deploy_at_rest():
    node = _node()
    samples = asp.actuator_sweep_samples(node, phi0=0.0, omega0=0.0, dt=0.005)
    assert samples[0].phi == pytest.approx(0.0)
    assert samples[-1].phi == pytest.approx(np.pi)
    assert samples[-1].omega == pytest.approx(0.0, abs=1e-6)
    phis = np.array([s.phi for s in samples])
    assert np.all(np.diff(phis) >= -1e-12)  # монотонно вперёд


def test_actuator_sweep_samples_respects_velocity_and_acceleration_limits():
    node = _node(angular_rate_max=2.0, angular_acceleration=8.0)
    samples = asp.actuator_sweep_samples(node, phi0=0.0, omega0=0.0, dt=0.002)
    omegas = np.array([s.omega for s in samples])
    assert omegas.max() <= 2.0 + 1e-6
    times = np.array([s.t for s in samples])
    accel = np.diff(omegas) / np.diff(times)
    assert np.all(accel <= 8.0 + 1e-6)


# --- first_favorable_hinge_angle --------------------------------------------


def test_first_favorable_hinge_angle_matches_hand_derivation():
    """axis0=(-1,0), target=(0,1) -> проекция = cos(pi+phi), ноль при phi=90°.

    projection(phi) = target . (R(phi+90°) axis0) = cos(pi + phi) (см. docstring
    модуля-теста). Отрицательна на [0°,90°), положительна на (90°,180°].
    """
    node = _node()
    threshold = asp.first_favorable_hinge_angle(node, margin_rad=0.0)
    assert threshold == pytest.approx(np.pi / 2, abs=1e-2)

    with_margin = asp.first_favorable_hinge_angle(
        node, margin_rad=np.radians(5.0),
    )
    assert with_margin > threshold


def test_first_favorable_hinge_angle_raises_when_never_favorable():
    """axis0=(1,0) (растёт вдоль +X) -> projection(phi)=cos(phi); на диапазоне
    [100°,170°] cos отрицателен всюду (пересекает ноль только у 90° и 270°),
    то есть благоприятного угла в этом ходу нет вовсе."""
    node = _node(
        tray_polygon_local=[np.array([
            [0.0, -0.01], [0.5, -0.01], [0.5, 0.01], [0.0, 0.01],
        ])],
        angle_limits=(np.radians(100.0), np.radians(170.0)),
    )
    with pytest.raises(ValueError, match="благоприятн"):
        asp.first_favorable_hinge_angle(node)


# --- swept_x_extent / geometric_cycle_deadline_s -----------------------------


def test_swept_x_extent_matches_hand_computed_bounding_box():
    """Практически невесомый (толщина 1e-6) отрезок длины 0.5 из pivot=(0,0),
    качели [0°, 90°]: в 0° кромка на x=-0.5, в 90° кромка ушла на +Y (x≈0),
    весь отрезок всегда в x∈[-0.5, 0] с точностью до толщины — экстент ≈0.5 м.

    Ненулевая толщина даёт поправку порядка самой толщины (см. соседний
    более крупный ``_blade_polygon()``, где при толщине 0.02 м экстент растёт
    до ≈0.510 м за счёт слегка выступающих углов прямоугольника, а не только
    его продольной оси) — здесь толщина взята заведомо меньше допуска теста.
    """
    node = _node(tray_polygon_local=[np.array([
        [-0.5, -1e-6], [0.0, -1e-6], [0.0, 1e-6], [-0.5, 1e-6],
    ])])
    width = asp.swept_x_extent(node, 0.0, np.pi / 2, n_samples=200)
    assert width == pytest.approx(0.5, abs=1e-3)


def test_geometric_cycle_deadline_matches_formula():
    node = _node()
    width = asp.swept_x_extent(node, 0.0, np.pi / 2)
    deadline = asp.geometric_cycle_deadline_s(
        node, gap_edge_to_edge_m=1.0, belt_speed_m_s=2.0,
        angle_lo=0.0, angle_hi=np.pi / 2,
    )
    assert deadline == pytest.approx((1.0 - width) / 2.0)


def test_geometric_cycle_deadline_negative_when_gap_narrower_than_sweep():
    node = _node()
    deadline = asp.geometric_cycle_deadline_s(
        node, gap_edge_to_edge_m=0.1, belt_speed_m_s=1.0,
        angle_lo=0.0, angle_hi=np.pi,
    )
    assert deadline < 0.0


# --- ActiveSweepPlanner ------------------------------------------------------


def test_active_sweep_planner_cock_angle_defaults_to_first_favorable():
    node = _node()
    planner = asp.ActiveSweepPlanner(node, physics_dt_s=0.005)
    expected = asp.first_favorable_hinge_angle(node)
    assert planner.cock_angle == pytest.approx(expected)
    assert planner.cock_duration_s > 0.0
    assert planner.sweep_duration_s > 0.0


def test_active_sweep_planner_finds_plan_for_approaching_product():
    node = _node()
    planner = asp.ActiveSweepPlanner(node, physics_dt_s=0.005, cock_angle=np.pi / 2)
    product = tp.ProductState.from_box(
        center=(1.0, 0.0), yaw=0.0, length=0.2, width=0.2,
    )
    plan = planner.plan(product)
    assert plan is not None
    assert plan.start_delay_s > 0.0
    assert plan.contact_angle_rad >= planner.cock_angle
    assert plan.target_speed_projection > 0.0


def test_active_sweep_planner_start_delay_grows_with_distance():
    node = _node()
    planner = asp.ActiveSweepPlanner(node, physics_dt_s=0.005, cock_angle=np.pi / 2)
    near = planner.plan(
        tp.ProductState.from_box(center=(0.6, 0.0), yaw=0.0, length=0.2, width=0.2),
    )
    far = planner.plan(
        tp.ProductState.from_box(center=(1.5, 0.0), yaw=0.0, length=0.2, width=0.2),
    )
    assert near is not None and far is not None
    assert far.start_delay_s > near.start_delay_s


def test_active_sweep_planner_none_when_product_already_departed():
    node = _node()
    planner = asp.ActiveSweepPlanner(node, physics_dt_s=0.005, cock_angle=np.pi / 2)
    # Товар уже далеко ЗА лотком (едет в -X, значит был здесь и уехал).
    product = tp.ProductState.from_box(
        center=(-5.0, 0.0), yaw=0.0, length=0.2, width=0.2,
    )
    assert planner.plan(product) is None


# --- predicted_knock_state ---------------------------------------------------


def test_predicted_knock_state_clamps_and_matches_endpoints():
    node = _node()
    planner = asp.ActiveSweepPlanner(node, physics_dt_s=0.005, cock_angle=0.0)

    phi0, omega0 = planner.predicted_knock_state(-1.0)
    assert phi0 == pytest.approx(0.0)
    assert omega0 == pytest.approx(0.0)

    phi_end, omega_end = planner.predicted_knock_state(planner.sweep_duration_s + 5.0)
    assert phi_end == pytest.approx(np.pi)
    assert omega_end == pytest.approx(0.0, abs=1e-6)


def test_predicted_knock_state_monotonic_and_within_range():
    node = _node()
    planner = asp.ActiveSweepPlanner(node, physics_dt_s=0.005, cock_angle=0.0)
    times = np.linspace(0.0, planner.sweep_duration_s, 50)
    phis = [planner.predicted_knock_state(t)[0] for t in times]
    assert np.all(np.diff(phis) >= -1e-9)
    assert phis[0] == pytest.approx(0.0)
    assert phis[-1] == pytest.approx(np.pi)


def test_predicted_knock_state_rejects_non_finite():
    node = _node()
    planner = asp.ActiveSweepPlanner(node, physics_dt_s=0.005, cock_angle=0.0)
    with pytest.raises(ValueError):
        planner.predicted_knock_state(float("nan"))
