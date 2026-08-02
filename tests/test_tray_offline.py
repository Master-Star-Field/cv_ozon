import numpy as np

from simcv import tray_planner as tp
from simcv.tray_offline import search_full_sweep, trace_plan


def _node() -> tp.SortingNode:
    return tp.SortingNode(
        target_centerline_x=0.0,
        target_y_range=(0.0, 1.0),
        source_centerline_y=0.0,
        source_x_range=(-1.0, 1.0),
        belt_width_m=0.5,
        safe_margin_m=0.02,
        tray_pivot=(5.0, 5.0),
        tray_polygon_local=[np.array([
            [-0.02, 0.0], [0.02, 0.0], [0.02, 0.2], [-0.02, 0.2],
        ])],
        angle_limits=(0.0, np.pi / 2),
        target_velocity=(0.0, 1.0),
        source_velocity=(-1.0, 0.0),
        angular_rate_max=2.0,
        angular_acceleration=5.0,
    )


def test_dense_search_and_trace_have_consistent_shapes():
    node = _node()
    product = tp.ProductState.from_box(
        center=(0.0, 0.1), yaw=0.0, length=0.1, width=0.1,
    )
    plan = search_full_sweep(
        node,
        product,
        approach_time_s=0.2,
        n_start=2,
        n_omega=2,
    )
    trace = trace_plan(node, product, plan)

    assert plan.result.diagnostics["n_evaluated"] == 4
    assert trace.product_pose.ndim == 2
    assert trace.product_pose.shape[1] == 3
    assert trace.times_s.shape == trace.tray_angle.shape
    assert trace.times_s.shape == trace.tray_omega.shape
    assert np.isfinite(trace.product_pose).all()


def test_dense_horizon_covers_slowest_full_sweep():
    node = _node()
    product = tp.ProductState.from_box(
        center=(0.0, 0.0), yaw=0.0, length=0.1, width=0.1,
    )
    approach_s = 0.2
    min_fraction = 0.125

    plan = search_full_sweep(
        node,
        product,
        approach_time_s=approach_s,
        omega_min_fraction=min_fraction,
        omega_max_fraction=0.5,
        n_start=2,
        n_omega=2,
    )

    slowest_sweep_s = tp.actuator_motion_time(
        node,
        speed_limit=min_fraction * node.angular_rate_max,
    )
    covered_s = (
        plan.result.diagnostics["max_steps"]
        * plan.result.diagnostics["dt"]
    )
    assert covered_s >= approach_s + slowest_sweep_s + tp.TRAVEL_BUFFER_S


def test_trace_ends_at_the_best_pose_returned_by_rollout():
    node = _node()
    product = tp.ProductState.from_box(
        center=(0.0, 0.0), yaw=0.0, length=0.1, width=0.1,
    )
    plan = search_full_sweep(
        node,
        product,
        approach_time_s=0.2,
        n_start=2,
        n_omega=2,
    )
    trace = trace_plan(node, product, plan)

    assert len(trace.product_pose) == plan.elapsed_steps
    assert trace.times_s[0] == 0.0
    np.testing.assert_allclose(trace.product_pose[-1, :2], plan.final_center)
    np.testing.assert_allclose(trace.product_pose[-1, 2], plan.final_yaw)
