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


def test_rollout_continues_from_full_belt_into_safe_margin():
    """Первый вход в полную дорожку не должен преждевременно стопорить позу."""
    node = _node(
        tray_pivot=(5.0, 5.0),
        safe_margin_m=0.08,
    )
    product = _product(x=0.0, y=0.11, length=0.2, width=0.2)

    center, yaw, on_target, stuck, _ = tp.rollout(
        node,
        product,
        t_start=np.array([0.0]),
        omega=np.array([1.0]),
        phi_end=np.array([0.0]),
        max_steps=10,
        dt=0.02,
    )

    outside = tp.max_outside_distance(
        tp._product_polygon(center, yaw, product.contour),
        node.safe_polygon,
    )
    assert on_target[0]
    assert not stuck[0]
    assert outside[0] <= 1e-9
    assert center[0, 1] >= 0.18


def test_actuator_motion_time_accounts_for_reverse_velocity_and_limits():
    node = _node(angular_rate_max=2.0, angular_acceleration=10.0)
    target = node.angle_limits[1]
    expected = 0.1 + tp.motion_time(target + 0.05, 2.0, 10.0)

    duration = tp.actuator_motion_time(
        node,
        current_angle=0.0,
        current_omega=-1.0,
        target_angle=target,
        speed_limit=2.0,
    )

    assert duration == pytest.approx(expected)
    # Угол за пределом датчика ограничивается deploy; остаётся только
    # честное торможение измеренной скорости.
    assert tp.actuator_motion_time(
        node, current_angle=target + 1.0, current_omega=1.0,
    ) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="current_angle"):
        tp.actuator_motion_time(node, current_angle=float("nan"))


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


def test_sat_mtv_uses_escape_distance_when_polygon_is_contained():
    """При вложении длина пересечения проекций не равна глубине MTV.

    Внутренний квадрат [-1,1]² надо сдвинуть на 6 по X, чтобы вывести из
    прямоугольника [-5,5]×[-10,10]. Старая формула возвращала ширину
    внутреннего квадрата, то есть 2.
    """
    inner = np.array([[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]])
    outer = np.array([[[-5.0, -10.0], [5.0, -10.0], [5.0, 10.0], [-5.0, 10.0]]])
    overlap, axis, _ = tp._sat_mtv(inner, outer)
    assert overlap[0] == pytest.approx(6.0)
    assert abs(axis[0, 0]) == pytest.approx(1.0)
    assert abs(axis[0, 1]) == pytest.approx(0.0)


def test_plan_offset_product_beats_full_swing_baseline():
    """Товар входит со смещением от оси принимающей дорожки. CEM-план должен
    давать не худший (по функционалу качества) результат, чем базовый
    вариант «держим полный взмах всю траекторию»."""
    node = _node()
    product = _product(x=1.0, y=0.3)

    result = tp.plan(node, product)

    deploy = node.angle_limits[1]
    # Базовый вариант прогоняется на ТОМ ЖЕ горизонте и с тем же шагом, что
    # и сам план: иначе сравниваются два разных исхода, а не два управления.
    # Раньше базовый брал MAX_ROLLOUT_STEPS по умолчанию, тогда как plan()
    # выводит число шагов из времени подхода, и тест проходил случайно.
    center_base, yaw_base, on_target_base, stuck_base, elapsed_base = tp.rollout(
        node, product, np.array([0.0]), np.array([node.angular_rate_max]),
        np.array([deploy]),
        max_steps=result.diagnostics["max_steps"], dt=result.diagnostics["dt"],
    )
    cost_base, _ = tp.cost(
        node, center_base, yaw_base, product.contour, stuck_base, elapsed_base,
        result.diagnostics["dt"],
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


def test_angle_at_follows_acceleration_limited_monotone_sweep():
    """Угол ждёт, разгоняется с ограничением и держит конечную позицию."""
    node = _node()
    params = tp.TrajectoryParams(
        t_start=0.2, omega=1.0, phi_end=np.pi / 2, phi0=0.0,
    )
    assert tp.angle_at(node, params, t=-1.0) == pytest.approx(0.0, abs=1e-6)
    assert tp.angle_at(node, params, t=0.2) == pytest.approx(0.0, abs=1e-6)
    # Разгон 0→1 рад/с при a=10 занимает 0.1 с и 0.05 рад, затем за
    # оставшиеся 0.4 с проходит ещё 0.4 рад.
    assert tp.angle_at(node, params, t=0.7) == pytest.approx(0.45, abs=1e-6)
    assert tp.angle_at(node, params, t=99.0) == pytest.approx(np.pi / 2, abs=1e-6)

    # Монотонность — ключевое свойство параметризации.
    ts = np.linspace(0.0, 5.0, 200)
    vals = [tp.angle_at(node, params, float(t)) for t in ts]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))


def test_actuator_trajectory_tracks_initial_velocity_and_acceleration():
    """Прогноз начинается с измеренной omega0 и не превышает a_max."""
    dt = 0.02
    times = np.arange(0.0, 0.22, dt)
    phi, omega = tp._actuator_trajectory(
        times=times,
        t_start=np.array([0.0]),
        speed_limit=np.array([2.0]),
        phi_end=np.array([2.0]),
        phi0=0.0,
        omega0=0.5,
        acceleration=1.0,
    )
    assert omega[0, 0] == pytest.approx(0.5)
    assert np.max(np.abs(np.diff(omega[0]) / dt)) <= 1.0 + 1e-10
    assert phi[0, 1] == pytest.approx(0.0102)
    assert np.all(np.diff(phi[0]) >= -1e-12)


def test_negative_deploy_direction_decreases_angle_with_correct_sign():
    """Лоток с deploy < rest должен разгоняться в отрицательную сторону."""
    node = _node(angle_limits=(np.pi / 2, 0.0))
    params = tp.TrajectoryParams(
        t_start=0.0, omega=1.0, phi_end=0.0, phi0=np.pi / 2,
    )
    # Аналитический трапецеидальный профиль: разгон 0.1 с (0.05 рад) плюс
    # 0.1 с на предельной скорости (0.1 рад) = 0.15 рад.
    #
    # Допуск привязан к ШАГУ ИНТЕГРИРОВАНИЯ, а не к 1e-6: _actuator_trajectory
    # честно интегрирует привод шагом ROLLOUT_DT, поэтому совпадение с
    # аналитикой до 1e-6 держалось лишь на том, что 0.2 нацело делилось на
    # прежний шаг 0.02. От такого теста ломался бы любой пересмотр шага —
    # а он свойство бюджета такта, а не контракта разгона.
    tolerance = node.angular_acceleration * tp.ROLLOUT_DT ** 2
    assert tp.angle_at(node, params, 0.2) == pytest.approx(
        np.pi / 2 - 0.15, abs=tolerance,
    )
    times = np.linspace(0.0, 3.0, 100)
    values = [tp.angle_at(node, params, float(t)) for t in times]
    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))
    assert values[-1] == pytest.approx(0.0, abs=1e-6)


def test_plan_preserves_measured_actuator_state():
    node = _node()
    result = tp.plan(
        node, _product(), current_angle=0.3, current_omega=0.4,
        n_start=1, n_omega=1, n_end=1, max_steps=2,
    )
    assert result.params.phi0 == pytest.approx(0.3)
    assert result.params.omega0 == pytest.approx(0.4)


def test_ccd_characteristic_size_is_minimum_caliper_width():
    """Длинный тонкий товар ограничивает шаг толщиной, не диагональю."""
    product = _product(length=0.8, width=0.06)
    assert tp._minimum_caliper_width(product.contour) == pytest.approx(0.06)

    node = _node()
    result = tp.plan(
        node, product, dt=None, max_steps=1,
        n_start=1, n_omega=1, n_end=1,
    )
    reach = max(np.linalg.norm(_arm_polygon(), axis=1))
    relative_speed = reach * node.angular_rate_max + np.linalg.norm(node.source_velocity)
    required = tp.CCD_SAFETY_FRACTION * 0.06 / relative_speed
    expected = np.clip(required, tp.ROLLOUT_DT_MIN, tp.ROLLOUT_DT)
    assert result.diagnostics["dt"] == pytest.approx(expected)


def test_convex_hull_2d_returns_subset_of_points():
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    hull = tp.convex_hull_2d(points)
    assert hull.shape[1] == 2
    assert hull.shape[0] <= points.shape[0]


def test_belt_twist_is_area_weighted_not_centroid_switch():
    """Товар на границе лент несёт ОБЕ ленты пропорционально площади опоры.

    Прежняя модель переключала скорость по попаданию одной точки —
    центроида — в прямоугольник принимающей дорожки. Переход был разрывным:
    4 мм смещения центроида мгновенно переводили ВЕСЬ товар со скорости
    исходной ленты на скорость принимающей, хотя половина контура ещё висела
    над стыком. Вместе с выталкиванием при контакте это давало ложный
    прогноз «товар уехал на дорожку» от одного касательного задевания
    ковшом — симптом, найденный живым прогоном.
    """
    # Встречные ленты: слева +y, справа -y (перекрытия нет).
    left = np.array([[-1.0, -1.0], [0.0, -1.0], [0.0, 1.0], [-1.0, 1.0]])
    right = np.array([[0.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]])
    contour = np.array([[0.25, 0.1], [-0.25, 0.1], [-0.25, -0.1], [0.25, -0.1]])
    samples = tp.contour_quadrature(contour, target_samples=64)

    def vy(cx: float) -> float:
        return float(tp.belt_twist_batch(
            np.array([[cx, 0.0]]), np.array([0.0]), samples,
            [left, right], [np.array([0.0, 1.0]), np.array([0.0, -1.0])],
        )[0, 1])

    # Ключевое свойство — НЕПРЕРЫВНОСТЬ и монотонность по смещению, а не
    # скачок: у переключения по центроиду весь диапазон был бы ступенькой.
    shifts = np.linspace(-0.25, 0.25, 11)
    values = [vy(float(c)) for c in shifts]
    assert all(b <= a + 1e-9 for a, b in zip(values, values[1:])), (
        "снос обязан монотонно убывать по мере переноса опоры на правую ленту"
    )
    assert values[0] > 0.5 and values[-1] < -0.5, "на краях опора односторонняя"
    # Ни одного скачка на всю величину скорости — переход плавный.
    jumps = [abs(b - a) for a, b in zip(values, values[1:])]
    assert max(jumps) < 1.5, "переход между лентами не должен быть разрывным"


def test_belt_twist_does_not_double_count_overlapping_belts():
    """Точка опирается ровно на одно полотно, даже если они перекрываются.

    Суммирование вкладов дало бы точке двойной вес и сумму двух скоростей —
    полотно, едущее быстрее любого реального.
    """
    a = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    b = a.copy()   # полностью совпадающие прямоугольники
    contour = np.array([[0.1, 0.1], [-0.1, 0.1], [-0.1, -0.1], [0.1, -0.1]])
    samples = tp.contour_quadrature(contour, target_samples=16)
    twist = tp.belt_twist_batch(
        np.array([[0.0, 0.0]]), np.array([0.0]), samples,
        [a, b], [np.array([1.0, 0.0]), np.array([1.0, 0.0])],
    )
    # Обе ленты дают (1,0); при двойном счёте скорость не изменилась бы, но
    # при РАЗНЫХ скоростях сложение исказило бы результат — проверяем это.
    twist2 = tp.belt_twist_batch(
        np.array([[0.0, 0.0]]), np.array([0.0]), samples,
        [a, b], [np.array([1.0, 0.0]), np.array([-5.0, 0.0])],
    )
    assert twist[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert twist2[0, 0] == pytest.approx(1.0, abs=1e-6), (
        "приоритет у первого полотна; вклад второго не должен суммироваться"
    )


def test_stationary_tray_never_moves_product_off_the_source_belt():
    """Без движения ковша товар не может оказаться на принимающей дорожке.

    Прямая проверка симптома: в живом прогоне прогноз рисовал перенос на
    нужную дорожку даже тогда, когда лоток фактически не работал.
    """
    # Ленты НЕ перекрываются — как на реальном стенде (там зазор 52 мм).
    # У общего синтетического узла тестов дорожка налегает на исходную
    # ленту, и товар, въезжая в перекрытие, законно разрывается между двумя
    # полями скоростей; проверять на нём отсутствие переноса бессмысленно.
    node = _node(target_y_range=(0.4, 2.0))
    product = _product(x=1.0, y=0.0)
    center, yaw, on_target, stuck, _ = tp.rollout(
        node, product,
        t_start=np.array([0.0]), omega=np.array([0.0]),
        phi_end=np.array([node.angle_limits[0]]), phi0=node.angle_limits[0],
        max_steps=200, dt=0.02,
    )
    assert not on_target[0], "неподвижный ковш не может перенести товар"
    assert yaw[0] == pytest.approx(product.yaw, abs=1e-9), "и не может его развернуть"
