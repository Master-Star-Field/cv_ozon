import numpy as np

from simcv import classify
from simcv.estimate import Estimate
from simcv.pipeline import needs_surface_refinement


def _estimate(k: float, is_round: bool = False) -> Estimate:
    dims = np.array([200.0, 100.0, 50.0])
    return Estimate(
        aabb_dims=dims,
        obb_dims=dims,
        max_K=k,
        is_round=is_round,
        decision=classify.classify(dims, k if is_round else min(k, 0.8)),
    )


def test_auto_refinement_only_for_negative_near_threshold():
    assert needs_surface_refinement(_estimate(0.77), size_ok=True)
    assert not needs_surface_refinement(_estimate(0.70), size_ok=True)
    assert not needs_surface_refinement(_estimate(0.85, is_round=True), size_ok=True)
    assert not needs_surface_refinement(_estimate(0.79), size_ok=False)
