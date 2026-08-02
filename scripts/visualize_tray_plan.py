#!/usr/bin/env python3
"""Рассчитать и показать в 2D перенос одного товара поворотным лотком.

Webots не запускается. Геометрия читается непосредственно из указанного
``.wbt``, подключённого ``MvpSortingTray.proto`` и физического STL лотка.
Размер товара читается из каталога. Окно показывает полную и безопасную
зоны, точный лоток, траекторию центра и последовательные позы товара.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simcv import tray_planner as tp
from simcv.tray_offline import search_full_sweep, trace_plan
from simcv.tray_scene import load_tray_scene


DEFAULT_WORLD = ROOT / "webots" / "worlds" / "mvp.wbt"
CATALOG = ROOT / "webots" / "assets" / "products" / "catalog.json"


def _product_from_catalog(
    node: tp.SortingNode,
    slug: str,
    yaw_rad: float,
) -> tuple[tp.ProductState, float]:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    try:
        collision = catalog[slug]["collision"]
    except KeyError as error:
        known = ", ".join(sorted(catalog))
        raise ValueError(f"нет товара {slug!r}; доступны: {known}") from error
    if collision.get("type") != "Box":
        raise ValueError(
            f"офлайн-контур {slug!r}: поддержан collision.type='Box', "
            f"получено {collision.get('type')!r}"
        )
    size = np.asarray(collision["size_m"], dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0.0):
        raise ValueError(f"{slug}: неверный collision.size_m")

    lead_time = tp.engage_lead_time(node)
    source_velocity = np.asarray(node.source_velocity, dtype=float)
    source_speed = float(np.linalg.norm(source_velocity))
    if source_speed <= 1e-9 or abs(source_velocity[1]) > 1e-9:
        raise ValueError("SortingNode ожидает прямую исходную ленту вдоль X")
    source_direction = source_velocity / source_speed
    center = (
        float(node.tray_pivot[0] - source_direction[0] * source_speed * lead_time),
        float(node.source_centerline_y),
    )
    return tp.ProductState.from_box(
        center=center,
        yaw=yaw_rad,
        length=float(size[0]),
        width=float(size[1]),
    ), lead_time


def _patch(points: np.ndarray, **kwargs):
    from matplotlib.patches import Polygon

    return Polygon(np.asarray(points), closed=True, **kwargs)


def _draw_scene(ax, node: tp.SortingNode) -> None:
    ax.add_patch(_patch(
        node.source_polygon,
        facecolor="#eeeeee",
        edgecolor="#777777",
        label="окно исходной дорожки",
        zorder=0,
    ))
    ax.add_patch(_patch(
        node.target_full_polygon,
        facecolor="#dceeff",
        edgecolor="#1976d2",
        label="полная зона ветки",
        zorder=0,
    ))
    ax.add_patch(_patch(
        node.safe_polygon,
        facecolor="#d7f2d7",
        edgecolor="#2e7d32",
        alpha=0.8,
        label="безопасная зона",
        zorder=1,
    ))
    ax.axvline(
        node.target_centerline_x,
        color="#2e7d32",
        linestyle="--",
        linewidth=1,
        zorder=1,
    )
    for index, part in enumerate(tp.tray_polygon_at(node, node.angle_limits[0])):
        ax.add_patch(_patch(
            part,
            facecolor="none",
            edgecolor="#777777",
            linestyle=":",
            linewidth=1,
            label="лоток в покое" if index == 0 else None,
            zorder=2,
        ))


def _static_overview(
    ax,
    node: tp.SortingNode,
    product: tp.ProductState,
    trace,
    plan,
) -> None:
    _draw_scene(ax, node)
    poses = np.vstack((
        np.array([[product.center[0], product.center[1], product.yaw]]),
        trace.product_pose,
    ))
    ax.plot(
        poses[:, 0], poses[:, 1],
        color="#0d47a1",
        linewidth=1.5,
        label="путь центра",
        zorder=4,
    )
    count = min(12, len(poses))
    indices = np.unique(np.linspace(0, len(poses) - 1, count).astype(int))
    for order, index in enumerate(indices):
        pose = poses[index]
        state = tp.ProductState(
            center=(float(pose[0]), float(pose[1])),
            yaw=float(pose[2]),
            contour=product.contour,
        )
        is_last = index == indices[-1]
        ax.add_patch(_patch(
            tp.product_polygon(state),
            facecolor="#64b5f6" if is_last else "#90caf9",
            edgecolor="#0d47a1",
            alpha=0.8 if is_last else 0.18 + 0.35 * order / max(len(indices) - 1, 1),
            linewidth=1.4 if is_last else 0.7,
            label="товар (итог)" if is_last else None,
            zorder=5,
        ))

    final_tray_angle = (
        float(trace.tray_angle[-1])
        if len(trace.tray_angle) else float(plan.result.params.phi0)
    )
    for index, part in enumerate(tp.tray_polygon_at(node, final_tray_angle)):
        ax.add_patch(_patch(
            part,
            facecolor="#ffcc80",
            edgecolor="#e65100",
            alpha=0.55,
            label="лоток при итоговой позе" if index == 0 else None,
            zorder=3,
        ))


def _limits(node: tp.SortingNode, product: tp.ProductState, trace) -> tuple:
    points = [
        node.source_polygon,
        node.target_full_polygon,
        node.safe_polygon,
        np.asarray(product.center, dtype=float)[None, :],
        trace.product_pose[:, :2],
    ]
    for angle in (node.angle_limits[0], node.angle_limits[1]):
        points.extend(tp.tray_polygon_at(node, angle))
    all_points = np.vstack(points)
    margin = 0.18
    return (
        (float(all_points[:, 0].min() - margin), float(all_points[:, 0].max() + margin)),
        (float(all_points[:, 1].min() - margin), float(all_points[:, 1].max() + margin)),
    )


def _safe_clearance_m(
    node: tp.SortingNode,
    product: tp.ProductState,
    center: np.ndarray,
    yaw: float,
) -> float:
    """Минимальный знаковый запас footprint до границы safe-зоны."""
    state = tp.ProductState(
        center=(float(center[0]), float(center[1])),
        yaw=float(yaw),
        contour=product.contour,
    )
    return float(tp.axis_rect_clearance(
        tp.product_polygon(state), node.safe_polygon,
    )[0])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=DEFAULT_WORLD)
    parser.add_argument("--tray", default="C", help="категория обслуживаемого лотка")
    parser.add_argument("--product", default="box_400_400_300")
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument("--start-samples", type=int, default=101)
    parser.add_argument("--omega-samples", type=int, default=61)
    parser.add_argument("--start-delay-limit", type=float, default=0.5)
    parser.add_argument("--omega-min-fraction", type=float, default=0.125)
    parser.add_argument("--omega-max-fraction", type=float, default=0.5)
    parser.add_argument("--save", type=Path, default=None, help="сохранить статичную PNG-карту")
    parser.add_argument("--no-show", action="store_true", help="не открывать интерактивное окно")
    args = parser.parse_args(argv)

    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scene = load_tray_scene(args.world, args.tray)
    product, approach_time = _product_from_catalog(
        scene.node,
        args.product,
        math.radians(args.yaw_deg),
    )
    plan = search_full_sweep(
        scene.node,
        product,
        approach_time_s=approach_time,
        start_delay_limit_s=args.start_delay_limit,
        omega_min_fraction=args.omega_min_fraction,
        omega_max_fraction=args.omega_max_fraction,
        n_start=args.start_samples,
        n_omega=args.omega_samples,
    )
    trace = trace_plan(scene.node, product, plan)

    params = plan.result.params
    diagnostics = plan.result.diagnostics
    status = (
        "ДОПУСТИМ В 2D-МОДЕЛИ"
        if plan.result.feasible else "НЕ НАЙДЕН В 2D-МОДЕЛИ"
    )
    safe_clearance_m = _safe_clearance_m(
        scene.node, product, plan.final_center, plan.final_yaw,
    )
    print(
        f"{status}: {args.product} -> {args.tray}; "
        f"t_start={params.t_start:.3f} с, omega={params.omega:.3f} рад/с, "
        f"phi_end={math.degrees(params.phi_end):.1f}°, "
        f"центр=({plan.final_center[0]:.4f}, {plan.final_center[1]:.4f}) м, "
        f"yaw={math.degrees(plan.final_yaw):.2f}°, "
        f"выступ={1000.0 * plan.result.outside_distance_m:.2f} мм, "
        f"запас safe={1000.0 * safe_clearance_m:.2f} мм"
    )
    print(
        f"Проверено {diagnostics['n_evaluated']} траекторий за "
        f"{diagnostics['search_time_s']:.2f} с; строгих допустимых: "
        f"{diagnostics['n_feasible_samples']}"
    )

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    _static_overview(ax, scene.node, product, trace, plan)
    xlim, ylim = _limits(scene.node, product, trace)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X, м")
    ax.set_ylabel("Y, м")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8)
    ax.set_title(
        f"{args.product} → {args.tray}: {status}\n"
        f"старт +{params.t_start:.3f} с, ω={params.omega:.3f} рад/с, "
        f"итог yaw={math.degrees(plan.final_yaw):.2f}°, "
        f"выступ={1000.0 * plan.result.outside_distance_m:.2f} мм, "
        f"запас={1000.0 * safe_clearance_m:.2f} мм"
    )
    fig.tight_layout()

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=150)
        print(f"2D-карта сохранена: {args.save}")
    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)
    return 0 if plan.result.feasible else 2


if __name__ == "__main__":
    raise SystemExit(main())
