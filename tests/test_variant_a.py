import numpy as np
import trimesh

from simcv import groundtruth
from simcv.poses import PoseSpec, apply_pose
from simcv.reconstruct import visual_hull
from simcv.reconstruction import aggregate_camera_fields, sample_camera_evidence
from simcv.sensors.base import HeightmapReading, SilhouetteReading


def _reading(mask, name="camera"):
    K = np.array([[100.0, 0.0, 5.0], [0.0, 100.0, 5.0], [0.0, 0.0, 1.0]])
    Rt = np.c_[np.eye(3), np.zeros(3)]
    return SilhouetteReading(
        mask=np.asarray(mask, bool), P=K @ Rt, K=K, Rt=Rt,
        cam_position=np.zeros(3), size=(11, 11), name=name,
    )


def test_jacobian_normalized_distance_matches_pinhole_at_principal_axis():
    reading = _reading(np.ones((11, 11), bool))
    u = np.arange(11, dtype=np.float32)
    sdf = np.tile(u - 3.0, (11, 1))
    grad_u = np.ones_like(sdf)
    grad_v = np.zeros_like(sdf)
    point = np.array([[0.0, 0.0, 10.0]], np.float32)  # principal point, d=2px

    values, scale, uncertainty, in_view = sample_camera_evidence(
        point, [(reading, sdf, grad_u, grad_v)],
        calibration_uncertainty_mm=0.0,
    )

    assert in_view[0, 0]
    assert np.isclose(scale[0, 0], 10.0 / 100.0, atol=1e-5)
    assert np.isclose(values[0, 0], 2.0 * 10.0 / 100.0, atol=1e-5)
    assert np.isclose(uncertainty[0, 0], 10.0 / 100.0, atol=1e-5)


def test_robust_consensus_ignores_one_camera_outlier():
    values = np.array([[-4.0], [2.0], [3.0]], np.float32)
    sigma = np.ones_like(values)
    strict, _ = aggregate_camera_fields(values, sigma, "strict", 2)
    robust, _ = aggregate_camera_fields(values, sigma, "robust", 2)
    assert strict[0] == -4.0
    assert robust[0] == 2.0


def test_visual_hull_robust_mode_requires_two_camera_vetoes():
    hm = HeightmapReading(
        height=np.full((5, 5), 10.0), x_coords=np.arange(5.0),
        y_coords=np.arange(5.0),
    )
    # Проекция всех кандидатов в центр изображения с положительной глубиной.
    P = np.array([[0, 0, 0, 5], [0, 0, 0, 5], [0, 0, 0, 1]], float)
    Rt = np.c_[np.eye(3), np.zeros(3)]
    K = np.eye(3)

    def camera(mask, name):
        return SilhouetteReading(
            mask=mask, P=P, K=K, Rt=Rt, cam_position=np.zeros(3),
            size=(10, 10), name=name,
        )

    readings = [
        camera(np.zeros((10, 10), bool), "bad"),
        camera(np.ones((10, 10), bool), "good1"),
        camera(np.ones((10, 10), bool), "good2"),
        hm,
    ]
    strict = visual_hull(
        readings, voxel=2.0, margin=0.0, taubin_iterations=0,
        camera_fusion_mode="strict",
    )
    robust = visual_hull(
        readings, voxel=2.0, margin=0.0, taubin_iterations=0,
        camera_fusion_mode="robust", camera_consensus_vetoes=2,
    )
    assert not np.any(strict.occ)
    assert np.any(robust.occ)
    assert robust.surface_uncertainty_mm is not None
    assert np.all(robust.surface_uncertainty_mm >= 0.0)


def test_pose_rotation_rests_object_and_applies_xy_translation():
    mesh = trimesh.creation.box(extents=(20.0, 10.0, 5.0))
    posed = apply_pose(
        mesh, PoseSpec("test", euler_deg=(90.0, 0.0, 45.0), xy_mm=(30.0, -20.0))
    )
    assert np.isclose(posed.bounds[0, 2], 0.0)
    assert np.allclose(posed.bounding_box.centroid[:2], [30.0, -20.0])


def test_groundtruth_size_category_is_pose_invariant_via_obb():
    mesh = trimesh.creation.box(extents=(300.0, 200.0, 200.0))
    rotated = apply_pose(mesh, PoseSpec("yaw45", euler_deg=(0.0, 0.0, 45.0)))
    result = groundtruth.analyze_mesh(rotated, n_slices=6, min_run=2)
    assert result.decision.category == "B"
    assert np.allclose(result.decision.dims_sorted, [300.0, 200.0, 200.0], atol=1.0)
