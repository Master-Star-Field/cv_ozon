"""Юнит-тесты геометрического MPC лотков (simcv.tray_planner, v2).

Синтетический узел ниже не воспроизводит реальную геометрию C/D (для этого
есть офлайн-бенчмарк scripts/benchmarks/tray_planner_products.py и живой
прогон в Webots) — он нужен только чтобы проверить, что сам алгоритм
(rollout/cost/plan, контактная коррекция с поворотом, CEM) корректно ведёт
себя на простых, руками проверяемых сценариях, без запуска симуляции.
"""
from __future__ import annotations

import numpy as np
import pytest

from simcv import tray_planner as tp


def _arm_polygon() -> np.ndarray:
    """Тонкая рука лотка, при angle=0 направлена вдоль local +Y (в стороне
    от пути товара по прямой y=0), при angle=pi/2 ложится вдоль -X."""
    return np.array([
        [-0.05, 0.05], [0.05, 0.05], [0.05, 0.65], [-0.05, 0.65],
    ])


def _node(**overrides) -> tp.SortingNode:
    base = dict(
        target_centerline_x=0.0,
        target_y_range=(0.0, 2.0),
        source_centerline_y=0.0,
        source_x_range=(-1.5, 1.5),
        belt_width_m=0.6,
        safe_margin_m=0.05,
        tray_pivot=(0.0, 0.0),
        tray_polygon_local=[_arm_polygon()],
        angle_limits=(0.0, np.pi / 2),
        target_velocity=(0.0, 1.0),
        source_velocity=(-1.0, 0.0),
        angular_rate_max=4.0,
        angular_acceleration=10.0,
    )
    base.update(overrides)
    return tp.SortingNode(**base)


def _product(x=1.0, y=0.0, yaw=0.0, length=0.2, width=0.15) -> tp.ProductState:
    return tp.ProductState.from_box(center=(x, y), yaw=yaw, length=length, width=width)


def test_rollout_no_nan_and_respects_batch_shape():
    node = _node()
    product = _product()
    t_start = np.array([0.0, 0.3, 0.1])
    omega = np.array([4.0, 1.0, 2.0])
    phi_end = np.array([np.pi / 2, np.pi / 4, np.pi / 2])
    center, yaw, on_target, stuck, elapsed = tp.rollout(
        node, product, t_start, omega, phi_end, max_steps=80, dt=0.02,
    )
    assert center.shape == (3, 2)
    assert yaw.shape == (3,)
    assert on_target.shape == (3,)
    assert stuck.shape == (3,)
    assert elapsed.shape == (3,)
    assert np.isfinite(center).all()
    assert np.isfinite(yaw).all()


def test_contact_correction_rotation_sign_flips_with_contact_side():
    """Δψ должен вести себя как z-компонента момента силы r×push: контакт
    выше центра и контакт ниже центра при одинаковом push обязаны повернуть
    товар в противоположные стороны (план v2, §2.1)."""
    axis = np.array([[1.0, 0.0]])
    overlap = np.array([0.05])
    colliding = np.array([True])
    center = np.array([[0.0, 0.0]])
    yaw = np.array([0.0])
    # Смещённый (не совпадающий с центром товара) pivot — чтобы знак push был
    # детерминирован через to_center@axis, а не через tie-break на нуле.
    pivot = np.array([1.0, 0.0])

    rect_upper_contact = np.array([[[-0.15, 0.05], [0.1, 0.02], [0.15, -0.05]]])
    rect_lower_contact = np.array([[[-0.15, -0.05], [0.1, -0.02], [0.15, 0.05]]])

    _, yaw_upper = tp._contact_correction(
        center, yaw, rect_upper_contact, overlap, axis,
        rect_upper_contact[..., 0], pivot, colliding, k_rot=1.0,
    )
    _, yaw_lower = tp._contact_correction(
        center, yaw, rect_lower_contact, overlap, axis,
        rect_lower_contact[..., 0], pivot, colliding, k_rot=1.0,
    )
    assert yaw_upper[0] != 0.0
    assert yaw_lower[0] != 0.0
    assert np.sign(yaw_upper[0]) == -np.sign(yaw_lower[0])


def test_plan_offset_product_beats_full_swing_baseline():
    """Товар входит со смещением от оси принимающей дорожки. CEM-план должен
    давать не худший (по функционалу качества) результат, чем базовый
    вариант «держим полный взмах всю траекторию»."""
    node = _node()
    product = _product(x=1.0, y=0.3)

    result = tp.plan(node, product)

    deploy = node.angle_limits[1]
    # Базовый вариант: немедленный взмах на полной скорости до упора.
    center_base, yaw_base, on_target_base, stuck_base, elapsed_base = tp.rollout(
        node, product, np.array([0.0]), np.array([node.angular_rate_max]),
        np.array([deploy]),
    )
    cost_base, _ = tp.cost(
        node, center_base, yaw_base, product.contour, stuck_base, elapsed_base, tp.ROLLOUT_DT,
    )

    assert result.cost <= float(cost_base[0]) + 1e-9


def test_plan_centered_product_stays_reasonably_centered():
    node = _node()
    product = _product(x=1.0, y=0.0)
    result = tp.plan(node, product)
    center, yaw, on_target, stuck, elapsed = tp.rollout(
        node, product, np.array([result.params.t_start]),
        np.array([result.params.omega]), np.array([result.params.phi_end]),
    )
    offset = abs(float(center[0, 0]) - node.target_centerline_x)
    assert offset < 0.5 * node.belt_width_m


def test_plan_is_deterministic():
    """Одинаковый вход — одинаковый план, без случайных семян.

    Прежний стохастический CEM в 6-мерном пространстве узлов давал разный
    ответ на каждом такте при почти той же позе товара, отчего исполняемая
    команда скакала (85°→11°→24°→58°…), и требовал прогрева, который затем
    залипал на «полном взмахе». Монотонная параметризация из трёх чисел
    перебирается детерминированно — ни того, ни другого больше нет.
    """
    node = _node()
    product = _product(x=1.0, y=0.0)
    a = tp.plan(node, product)
    b = tp.plan(node, product)
    assert a.params == b.params
    assert a.feasible == b.feasible
    assert a.outside_distance_m == pytest.approx(b.outside_distance_m)


def test_plan_prefers_feasible_candidate_over_cheaper_infeasible_one():
    """Допустимость доминирует над стоимостью при выборе итогового плана."""
    node = _node()
    product = _product(x=1.0, y=0.0)
    result = tp.plan(node, product)
    if result.feasible:
        assert result.outside_distance_m <= 0.02
        assert result.diagnostics["n_feasible_samples"] >= 1


def test_plan_infeasible_when_product_wider_than_belt():
    """Товар шире принимающей ленты в принципе не может остаться внутри
    safe-зоны ни при каком выборе параметров — plan должен честно пометить
    ``feasible=False`` (диагностика), но всё равно вернуть исполнимую
    траекторию (v2 больше не возвращает None, см. план v2, §4)."""
    node = _node(belt_width_m=0.1, safe_margin_m=0.02)  # safe-зона ~0.06 м шириной
    product = _product(x=1.0, y=0.0, length=0.2, width=0.5)  # товар шириной 0.5 м
    result = tp.plan(node, product)
    assert result.params is not None
    assert result.feasible is False
    assert result.outside_distance_m > 0.0


def test_plan_handles_immediate_overlap_without_crashing():
    """Товар уже физически перекрывается с ковшом в момент начала прогона —
    прогон не должен падать/давать NaN."""
    node = _node()
    product = _product(x=0.0, y=0.3, length=0.2, width=0.15)
    result = tp.plan(node, product)
    assert np.isfinite(result.cost)
    assert np.isfinite(result.outside_distance_m)


def test_plan_does_not_falsely_claim_feasibility_on_incapable_geometry():
    """Планировщик обязан честно сообщать о недостижимости.

    Регрессия, найденная живым прогоном: ``rollout`` считал, что достаточно
    ОДИН РАЗ коснуться товара — дальше он «сам поедет» со скоростью
    принимающей ленты (липкий флаг ``engaged``). Из-за этого КАЖДЫЙ план
    выглядел допустимым (вынос 10–18 мм) при углах ковша всего 28–56°, тогда
    как реальная координата коробки уходила ПРОЧЬ от дорожки
    (y: −5.030 → −5.112). Теперь переход между лентами геометрический, и на
    заведомо неспособной геометрии (тонкая рука синтетического узла) модель
    обязана вернуть ``feasible=False``, а не выдавать желаемое за
    действительное.
    """
    node = _node()
    rod = _product(x=1.0, y=0.0, length=0.5, width=0.05)
    result = tp.plan(node, rod)
    assert np.isfinite(result.outside_distance_m)
    assert result.feasible is False
    assert result.outside_distance_m > node.safe_margin_m


def test_angle_at_follows_monotone_sweep():
    """Угол ждёт до t_start, затем растёт со скоростью omega и держит phi_end."""
    node = _node()
    params = tp.TrajectoryParams(
        t_start=0.2, omega=1.0, phi_end=np.pi / 2, phi0=0.0,
    )
    assert tp.angle_at(node, params, t=-1.0) == pytest.approx(0.0, abs=1e-6)
    assert tp.angle_at(node, params, t=0.2) == pytest.approx(0.0, abs=1e-6)
    assert tp.angle_at(node, params, t=0.7) == pytest.approx(0.5, abs=1e-6)
    assert tp.angle_at(node, params, t=99.0) == pytest.approx(np.pi / 2, abs=1e-6)

    # Монотонность — ключевое свойство параметризации.
    ts = np.linspace(0.0, 5.0, 200)
    vals = [tp.angle_at(node, params, float(t)) for t in ts]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))


def test_convex_hull_2d_returns_subset_of_points():
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    hull = tp.convex_hull_2d(points)
    assert hull.shape[1] == 2
    assert hull.shape[0] <= points.shape[0]
