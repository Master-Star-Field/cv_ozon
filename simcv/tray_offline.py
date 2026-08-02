"""Детерминированный офлайн-поиск и трассировка манёвра лотка.

Модуль не запускает Webots и не подменяет рабочий планировщик. Он использует
тот же ``tray_planner.rollout`` на более плотной двумерной сетке управления,
чтобы отделить два разных вопроса:

1. существует ли качественный манёвр при данной геометрии;
2. находит ли его укладывающийся в online-бюджет редкий поиск.

По умолчанию проверяется один физически естественный монотонный ход до
``deploy_angle``. Все границы поиска выражены как доли параметров привода,
а не координаты конкретного мира.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from . import tray_planner as tp


@dataclass(frozen=True)
class OfflinePlan:
    """Результат плотного поиска вместе с состоянием выбранного кандидата."""

    result: tp.PlanResult
    final_center: np.ndarray
    final_yaw: float
    reached_target: bool
    stuck_junction: bool
    elapsed_steps: int


@dataclass(frozen=True)
class PlanTrace:
    """Потактовая трасса одного найденного манёвра."""

    times_s: np.ndarray
    product_pose: np.ndarray  # (T,3): x, y, yaw
    tray_angle: np.ndarray
    tray_omega: np.ndarray


def search_full_sweep(
    node: tp.SortingNode,
    product: tp.ProductState,
    *,
    approach_time_s: float,
    current_angle: float | None = None,
    current_omega: float = 0.0,
    start_delay_limit_s: float = 0.5,
    omega_min_fraction: float = 0.125,
    omega_max_fraction: float = 0.5,
    n_start: int = 101,
    n_omega: int = 61,
    feasibility_tol_m: float = 1e-6,
) -> OfflinePlan:
    """Найти полный монотонный взмах плотной 2D-сеткой.

    Это диагностический поиск, поэтому его бюджет измеряется секундами, а
    не одним ``CONTROL_PERIOD_S``. Он намеренно не используется внутри
    ``tray_controller``: сначала найденные области управления должны быть
    сведены к быстрому online-поиску и проверены по физике Webots.
    """
    values = (
        approach_time_s,
        current_omega,
        start_delay_limit_s,
        omega_min_fraction,
        omega_max_fraction,
        feasibility_tol_m,
    )
    if not np.isfinite(values).all():
        raise ValueError("параметры поиска должны быть конечными")
    if approach_time_s < 0.0 or start_delay_limit_s < 0.0:
        raise ValueError("время подхода и предел задержки не могут быть отрицательными")
    if not (0.0 < omega_min_fraction <= omega_max_fraction <= 1.0):
        raise ValueError("доли скорости должны удовлетворять 0 < min <= max <= 1")
    if n_start < 2 or n_omega < 2:
        raise ValueError("для плотного поиска требуется не менее двух отсчётов по каждой оси")
    if feasibility_tol_m < 0.0:
        raise ValueError("допуск не может быть отрицательным")

    _, deploy = node.angle_limits
    phi0 = tp.clamp_actuator_angle(node, current_angle)
    speed_limit = float(node.angular_rate_max)

    # Один дешёвый кандидат нужен только как единый источник адаптивного dt
    # и горизонта. Сами его параметры в плотном поиске не используются.
    probe = tp.plan(
        node,
        product,
        approach_time_s=approach_time_s,
        current_angle=phi0,
        current_omega=current_omega,
        n_start=1,
        n_omega=1,
        n_end=1,
    )
    dt = float(probe.diagnostics["dt"])
    delay_max = min(float(approach_time_s), float(start_delay_limit_s))
    delays = np.linspace(0.0, delay_max, int(n_start))
    omegas = np.linspace(
        omega_min_fraction * speed_limit,
        omega_max_fraction * speed_limit,
        int(n_omega),
    )
    # dt определяется самым быстрым кандидатом через probe, а горизонт —
    # самым медленным: иначе отрицательный результат для полного взмаха был
    # бы недостоверным именно в нижней части диапазона скоростей.
    slowest_sweep_s = tp.actuator_motion_time(
        node,
        current_angle=phi0,
        current_omega=float(current_omega),
        target_angle=float(deploy),
        speed_limit=float(omegas[0]),
    )
    max_steps = int(np.ceil(
        (float(approach_time_s) + slowest_sweep_s + tp.TRAVEL_BUFFER_S) / dt
    ))
    delay_grid, omega_grid = np.meshgrid(delays, omegas, indexing="ij")
    t_start = delay_grid.ravel()
    omega = omega_grid.ravel()
    phi_end = np.full_like(t_start, deploy)

    started = time.perf_counter()
    center, yaw, on_target, stuck, elapsed = tp.rollout(
        node,
        product,
        t_start,
        omega,
        phi_end,
        phi0=phi0,
        omega0=float(current_omega),
        max_steps=max_steps,
        dt=dt,
    )
    objective, outside = tp.cost(
        node,
        center,
        yaw,
        product.contour,
        stuck,
        elapsed,
        dt,
    )
    final_polygons = tp._product_polygon(center, yaw, product.contour)
    clearance = tp.axis_rect_clearance(final_polygons, node.safe_polygon)
    feasible = on_target & (~stuck) & (outside <= feasibility_tol_m)

    if feasible.any():
        candidates = np.flatnonzero(feasible)
        # Диагностический режим отвечает на вопрос «можно ли сделать
        # качественно», поэтому среди строгих решений сначала максимизирует
        # физический запас до границ и лишь затем минимизирует обычную
        # стоимость/время. Номинальное первое попадание здесь недостаточно.
        order = np.lexsort((objective[candidates], -clearance[candidates]))
        best = int(candidates[order[0]])
    else:
        # При доказанном отсутствии строгого решения диагностике важнее
        # минимальный геометрический выступ, а уже затем исходный cost.
        best = int(np.lexsort((objective, outside))[0])

    diagnostics = {
        "mode": "offline_dense_full_sweep",
        "n_evaluated": int(len(t_start)),
        "n_feasible_samples": int(feasible.sum()),
        "n_reached_target": int(on_target.sum()),
        "max_steps": max_steps,
        "dt": dt,
        "search_time_s": float(time.perf_counter() - started),
        "start_delay_range_s": (float(delays[0]), float(delays[-1])),
        "omega_range_rad_s": (float(omegas[0]), float(omegas[-1])),
        "feasibility_tol_m": float(feasibility_tol_m),
        "selected_safe_clearance_m": float(clearance[best]),
        "max_safe_clearance_m": float(clearance[feasible].max()) if feasible.any() else None,
        "dt_undersampled": bool(probe.diagnostics.get("dt_undersampled", False)),
    }
    params = tp.TrajectoryParams(
        t_start=float(t_start[best]),
        omega=float(omega[best]),
        phi_end=float(phi_end[best]),
        phi0=phi0,
        omega0=float(current_omega),
    )
    result = tp.PlanResult(
        params=params,
        cost=float(objective[best]),
        outside_distance_m=float(outside[best]),
        feasible=bool(feasible[best]),
        diagnostics=diagnostics,
    )
    return OfflinePlan(
        result=result,
        final_center=np.asarray(center[best], dtype=float),
        final_yaw=float(yaw[best]),
        reached_target=bool(on_target[best]),
        stuck_junction=bool(stuck[best]),
        elapsed_steps=int(elapsed[best]),
    )


def trace_plan(
    node: tp.SortingNode,
    product: tp.ProductState,
    plan: OfflinePlan | tp.PlanResult,
) -> PlanTrace:
    """Повторить один выбранный кандидат и вернуть его полную 2D-трассу."""
    result = plan.result if isinstance(plan, OfflinePlan) else plan
    params = result.params
    dt = float(result.diagnostics["dt"])
    max_steps = int(result.diagnostics["max_steps"])
    *_, path = tp.rollout(
        node,
        product,
        np.array([params.t_start]),
        np.array([params.omega]),
        np.array([params.phi_end]),
        phi0=params.phi0,
        omega0=params.omega0,
        max_steps=max_steps,
        dt=dt,
        return_path=True,
    )
    pose = path[:, 0]
    if isinstance(plan, OfflinePlan):
        # rollout возвращает лучшую промежуточную позу, а не обязательно
        # последний кадр горизонта. Карта должна завершаться ровно в ней.
        pose = pose[:max(int(plan.elapsed_steps), 0)]
    valid = np.isfinite(pose).all(axis=1)
    pose = pose[valid]
    # path[i] получен при положении привода в i*dt, после интегрирования
    # перемещения товара за этот шаг. Для отображения контакта используем
    # тот же отсчёт угла, а не сдвинутый на один dt.
    times = np.arange(len(pose), dtype=float) * dt
    angle, angular_velocity = tp._actuator_trajectory(
        times,
        np.array([params.t_start]),
        np.array([params.omega]),
        np.array([params.phi_end]),
        params.phi0,
        params.omega0,
        node.angular_acceleration,
    )
    return PlanTrace(
        times_s=times,
        product_pose=pose,
        tray_angle=angle[0],
        tray_omega=angular_velocity[0],
    )
