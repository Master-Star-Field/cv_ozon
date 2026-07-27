import numpy as np

from simcv import classify
from simcv.estimate import Estimate
from simcv.pipeline import infer_readings, needs_surface_refinement
from simcv.sensors.base import HeightmapReading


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


def test_category_c_skips_camera_reconstruction(monkeypatch):
    x_coords = np.arange(0.0, 502.0, 2.0)
    y_coords = np.arange(0.0, 102.0, 2.0)
    heightmap = HeightmapReading(
        height=np.full((len(y_coords), len(x_coords)), 50.0),
        x_coords=x_coords,
        y_coords=y_coords,
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("visual_hull не должен запускаться для категории C")

    monkeypatch.setattr("simcv.pipeline.reconstruct.visual_hull", fail_if_called)
    timings = {}
    recon, result = infer_readings([heightmap], timings=timings)

    assert result.decision.category == "C"
    assert recon.refinement_status == "skipped_size_gate"
    assert len(recon.surface_points) == 0
    assert timings["reconstruct"] == 0.0
