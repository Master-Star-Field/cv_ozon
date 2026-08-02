"""Проверка Projected-Kinematic модели на аналитически известных случаях.

Модель не подгоняется под данные, поэтому и проверять её надо не «похоже на
правду», а точными равенствами там, где ответ выводится на бумаге.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from simcv import projected_kinematics as pk


def _rect(cx, cy, hx, hy) -> np.ndarray:
    return np.array([
        [cx - hx, cy - hy], [cx + hx, cy - hy],
        [cx + hx, cy + hy], [cx - hx, cy + hy],
    ], dtype=float)


def _belt(polygon, velocity) -> pk.BeltRegion:
    return pk.BeltRegion(
        polygon=np.asarray(polygon, dtype=float),
        velocity=np.asarray(velocity, dtype=float),
        centerline=np.zeros((0, 2)),
    )


# --- Моменты площади --------------------------------------------------------


def test_area_moments_of_centered_square_match_closed_form():
    """Для квадрата 2a×2a вокруг центра: A=4a², mx=my=0, polar=8a⁴/3."""
    a = 0.3
    square = _rect(0.0, 0.0, a, a)
    m = pk.polygon_area_moments(square, np.zeros(2))
    assert m.area == pytest.approx(4 * a * a)
    assert m.mx == pytest.approx(0.0, abs=1e-12)
    assert m.my == pytest.approx(0.0, abs=1e-12)
    # ∫(x²+y²)dA = 2·∫x²dA = 2·(2a)·(2a)³/12 = 8a⁴/3
    assert m.polar == pytest.approx(8 * a ** 4 / 3.0)


def test_area_moments_shift_with_origin():
    """Первый момент относительно смещённого начала равен -A·смещение."""
    a = 0.25
    square = _rect(0.0, 0.0, a, a)
    shift = np.array([0.1, -0.2])
    m = pk.polygon_area_moments(square, shift)
    area = 4 * a * a
    assert m.mx == pytest.approx(-area * shift[0])
    assert m.my == pytest.approx(-area * shift[1])


# --- Пересечение полигонов --------------------------------------------------


def test_convex_intersection_area_of_overlapping_squares():
    a = _rect(0.0, 0.0, 1.0, 1.0)
    b = _rect(1.0, 0.0, 1.0, 1.0)
    inter = pk.convex_intersection(a, b)
    m = pk.polygon_area_moments(inter, np.zeros(2))
    assert m.area == pytest.approx(1.0 * 2.0)   # полоса шириной 1, высотой 2


def test_convex_intersection_empty_when_disjoint():
    a = _rect(0.0, 0.0, 0.5, 0.5)
    b = _rect(5.0, 0.0, 0.5, 0.5)
    assert len(pk.convex_intersection(a, b)) == 0


# --- Свободное движение от полотен ------------------------------------------


def test_single_belt_gives_pure_translation_at_belt_speed():
    """Товар целиком на одной ленте обязан ехать ровно со скоростью ленты,
    без вращения — это базовая проверка всей квадратичной формы."""
    belt = _belt(_rect(0.0, 0.0, 5.0, 5.0), [-1.0, 0.0])
    contour = _rect(0.0, 0.0, 0.2, 0.15)
    pose = pk.Pose2D(0.0, 0.0, 0.0)
    world = pk.product_polygon(contour, pose)
    H, b = pk.belt_quadratic(world, np.array([pose.x, pose.y]), (belt,))
    xi = np.linalg.solve(H, b)
    assert xi[0] == pytest.approx(-1.0)
    assert xi[1] == pytest.approx(0.0, abs=1e-12)
    assert xi[2] == pytest.approx(0.0, abs=1e-12)


def test_symmetric_straddle_of_opposing_belts_is_a_pure_couple():
    r"""Симметричное перекрытие ВСТРЕЧНЫХ лент даёт чистую пару: сдвиг равен
    нулю, вращение — нет.

    Считается на бумаге целиком. Товар :math:`1.0\times0.4`, центр на границе
    лент. Половины площади по :math:`0.2`, их первые моменты
    :math:`m_x=\mp0.05`, поэтому

    .. math::
        H=\mathrm{diag}(0.4,\ 0.4,\ I),\qquad b=(0,\ 0,\ -0.1),

    .. math::
        I=\int(x^2+y^2)dA=\tfrac{0.4\cdot1^3}{12}+\tfrac{1\cdot0.4^3}{12}
          =0.038\overline{6},

    откуда :math:`\omega=-0.1/I=-2.5862\ldots` Точное совпадение с этим
    числом — сильная проверка всей квадратичной формы (площади, первые
    моменты, полярный момент и сборка ``b``), а не только «вращение есть».
    """
    left = _belt(_rect(-1.0, 0.0, 1.0, 5.0), [0.0, +1.0])
    right = _belt(_rect(+1.0, 0.0, 1.0, 5.0), [0.0, -1.0])
    contour = _rect(0.0, 0.0, 0.5, 0.2)      # ровно пополам по x=0
    pose = pk.Pose2D(0.0, 0.0, 0.0)
    world = pk.product_polygon(contour, pose)
    H, b = pk.belt_quadratic(world, np.array([pose.x, pose.y]), (left, right))
    xi = np.linalg.solve(H, b)

    polar = 0.4 * 1.0 ** 3 / 12.0 + 1.0 * 0.4 ** 3 / 12.0
    assert xi[0] == pytest.approx(0.0, abs=1e-12)
    assert xi[1] == pytest.approx(0.0, abs=1e-12)
    assert xi[2] == pytest.approx(-0.1 / polar, rel=1e-9)


def test_asymmetric_straddle_of_opposing_belts_induces_rotation():
    """Несимметричное перекрытие встречных лент ОБЯЗАНО дать вращение.

    Это то, чего принципиально не было в прежней модели (переключение
    скорости по центроиду): разворот товара на стыке возникает здесь из
    геометрии, без единого подобранного коэффициента.
    """
    left = _belt(_rect(-1.0, 0.0, 1.0, 5.0), [0.0, +1.0])
    right = _belt(_rect(+1.0, 0.0, 1.0, 5.0), [0.0, -1.0])
    # Товар смещён вправо: правая (движущаяся вниз) часть больше.
    contour = _rect(0.0, 0.0, 0.5, 0.2)
    pose = pk.Pose2D(0.2, 0.0, 0.0)
    world = pk.product_polygon(contour, pose)
    H, b = pk.belt_quadratic(world, np.array([pose.x, pose.y]), (left, right))
    xi = np.linalg.solve(H, b)
    assert abs(xi[2]) > 1e-3, "ожидалось вращение от несимметричного перекрытия"


# --- Зазор -------------------------------------------------------------------


def test_signed_gap_positive_and_equals_true_distance_when_separated():
    prod = _rect(0.0, 0.0, 0.1, 0.1)
    tray = _rect(0.5, 0.0, 0.1, 0.1)
    gap, normal, p_prod, p_tray = pk.signed_polygon_gap(prod, tray)
    assert gap == pytest.approx(0.3)          # 0.5 - 0.1 - 0.1
    # Нормаль направлена от ковша к товару, т.е. в -x.
    assert normal[0] == pytest.approx(-1.0, abs=1e-9)


def test_signed_gap_negative_when_penetrating():
    prod = _rect(0.0, 0.0, 0.2, 0.2)
    tray = _rect(0.3, 0.0, 0.2, 0.2)
    gap, normal, _, _ = pk.signed_polygon_gap(prod, tray)
    assert gap == pytest.approx(-0.1)         # перекрытие 0.1
    assert normal[0] == pytest.approx(-1.0, abs=1e-9)


def test_signed_gap_containment_uses_translation_depth_not_overlap_length():
    """При вложении глубина — путь до выхода, а не длина малого интервала."""
    prod = _rect(0.5, 0.0, 0.2, 0.1)       # x=[0.3, 0.7]
    tray = _rect(0.0, 0.0, 1.0, 0.8)       # x=[-1.0, 1.0]
    gap, normal, p_prod, p_tray = pk.signed_polygon_gap(prod, tray)
    # Ближайший выход направо: левая грань товара 0.3 должна пройти x=1.0.
    assert gap == pytest.approx(-0.7)
    assert normal == pytest.approx([1.0, 0.0], abs=1e-12)
    assert p_prod[0] == pytest.approx(0.3)
    assert p_tray[0] == pytest.approx(1.0)


def test_signed_gap_touch_has_sat_normal_from_tray_to_product():
    """Точное касание не должно получать произвольную нормаль [1, 0]."""
    prod = _rect(0.0, 0.0, 0.1, 0.1)
    tray = _rect(0.2, 0.0, 0.1, 0.1)
    gap, normal, p_prod, p_tray = pk.signed_polygon_gap(prod, tray)
    assert gap == pytest.approx(0.0, abs=1e-12)
    assert normal == pytest.approx([-1.0, 0.0], abs=1e-12)
    assert p_prod[0] == pytest.approx(0.1)
    assert p_tray[0] == pytest.approx(0.1)


# --- QP ----------------------------------------------------------------------


def test_qp_returns_free_solution_when_constraint_inactive():
    H = np.diag([1.0, 1.0, 0.1])
    b = np.array([1.0, 0.0, 0.0])
    C = np.array([[1.0, 0.0, 0.0]])
    d = np.array([-10.0])                     # заведомо выполнено
    xi = pk.solve_velocity_qp(H, b, C, d)
    assert xi == pytest.approx(np.linalg.solve(H, b))


def test_qp_activates_constraint_exactly_when_violated():
    H = np.eye(3)
    b = np.array([-1.0, 0.0, 0.0])            # свободное решение vx=-1
    C = np.array([[1.0, 0.0, 0.0]])
    d = np.array([0.0])                       # требуем vx >= 0
    xi = pk.solve_velocity_qp(H, b, C, d)
    assert xi[0] == pytest.approx(0.0, abs=1e-9)   # ограничение активно


def test_qp_solution_is_feasible_with_multiple_constraints():
    rng = np.random.default_rng(0)
    for _ in range(20):
        M = rng.normal(size=(3, 3))
        H = M @ M.T + np.eye(3) * 0.5         # положительно определена
        b = rng.normal(size=3)
        C = rng.normal(size=(4, 3))
        d = rng.normal(size=4)
        try:
            xi = pk.solve_velocity_qp(H, b, C, d)
        except ValueError:
            continue                          # несовместная система — законно
        assert np.all(C @ xi >= d - 1e-6)


# --- Модель целиком ----------------------------------------------------------


def _simple_node() -> pk.KinematicNode:
    source = _belt(_rect(0.0, 0.0, 3.0, 0.26), [-1.0, 0.0])
    target = _belt(_rect(0.0, 1.0, 0.26, 1.0), [0.0, 1.0])
    return pk.KinematicNode(
        belts=(source, target), source_index=0, target_index=1,
        tray_pivot=np.array([0.0, 0.0]),
        tray_parts_local=(_rect(0.0, 0.6, 0.03, 0.3),),
        angle_limits=(0.0, math.pi),
    )


def test_model_step_without_contact_matches_belt_speed():
    node = _simple_node()
    contour = _rect(0.0, 0.0, 0.1, 0.1)
    pose = pk.Pose2D(1.0, 0.0, 0.0)
    out = pk.ProjectedKinematicModel().step(
        node, contour, pose, tray_angle=0.0, tray_omega=0.0, dt=0.02,
    )
    assert out.x == pytest.approx(1.0 - 1.0 * 0.02)
    assert out.y == pytest.approx(0.0, abs=1e-9)
    assert out.yaw == pytest.approx(0.0, abs=1e-9)


def test_model_step_is_deterministic_and_finite():
    node = _simple_node()
    contour = _rect(0.0, 0.0, 0.15, 0.1)
    pose = pk.Pose2D(0.2, 0.05, 0.3)
    m = pk.ProjectedKinematicModel()
    a = m.step(node, contour, pose, 0.5, 2.0, 0.02)
    b = m.step(node, contour, pose, 0.5, 2.0, 0.02)
    assert (a.x, a.y, a.yaw) == (b.x, b.y, b.yaw)
    assert all(math.isfinite(v) for v in (a.x, a.y, a.yaw))


def test_state_step_preserves_explicit_twist_in_gap_between_belts():
    """Без площади опоры состояние продолжает входную скорость, не падает."""
    source = _belt(_rect(-1.0, 0.0, 0.35, 1.0), [1.0, 0.0])
    target = _belt(_rect(+1.0, 0.0, 0.35, 1.0), [0.0, 1.0])
    node = pk.KinematicNode(
        belts=(source, target), source_index=0, target_index=1,
        tray_pivot=np.zeros(2), tray_parts_local=(),
        angle_limits=(0.0, math.pi),
    )
    contour = _rect(0.0, 0.0, 0.1, 0.1)
    state = pk.KinematicState(
        pose=pk.Pose2D(0.0, 0.0, 0.2),
        twist=(0.7, -0.25, 0.4),
    )
    out = pk.ProjectedKinematicModel().step_state(
        node, contour, state, tray_angle=0.0, tray_omega=0.0, dt=0.05,
    )
    assert out.pose.x == pytest.approx(0.035)
    assert out.pose.y == pytest.approx(-0.0125)
    assert out.pose.yaw == pytest.approx(0.22)
    assert out.twist == pytest.approx(state.twist)


def test_pose_only_step_has_finite_source_velocity_fallback_in_gap():
    """Старый API остаётся устойчивым, но state API предпочтителен."""
    source = _belt(_rect(-1.0, 0.0, 0.35, 1.0), [0.8, 0.1])
    target = _belt(_rect(+1.0, 0.0, 0.35, 1.0), [0.0, 1.0])
    node = pk.KinematicNode(
        belts=(source, target), source_index=0, target_index=1,
        tray_pivot=np.zeros(2), tray_parts_local=(),
        angle_limits=(0.0, math.pi),
    )
    out = pk.ProjectedKinematicModel().step(
        node, _rect(0.0, 0.0, 0.1, 0.1), pk.Pose2D(0.0, 0.0, 0.0),
        tray_angle=0.0, tray_omega=0.0, dt=0.1,
    )
    assert out.x == pytest.approx(0.08)
    assert out.y == pytest.approx(0.01)
    assert out.yaw == pytest.approx(0.0, abs=1e-12)
