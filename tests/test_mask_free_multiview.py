import numpy as np

from simcv.reconstruction.multiview import (
    DepthEstimate,
    _homography,
    reconstruct_from_depth_constraints,
)
from simcv.sensors.base import HeightmapReading, RGBReading


def _rgb_reading(name, center):
    K = np.array([
        [100.0, 0.0, 5.0],
        [0.0, 100.0, 5.0],
        [0.0, 0.0, 1.0],
    ])
    R = np.eye(3)
    center = np.asarray(center, float)
    Rt = np.c_[R, -R @ center]
    return RGBReading(
        rgb=np.zeros((11, 11, 3), np.uint8), K=K, Rt=Rt,
        cam_position=center, size=(11, 11), name=name,
    )


def test_plane_homography_maps_same_world_point_between_cameras():
    reference = _rgb_reading("reference", (0.0, 0.0, 0.0))
    source = _rgb_reading("source", (1.0, 0.0, 0.0))
    world = np.array([0.1, -0.05, 10.0, 1.0])
    p_ref = reference.K @ (reference.Rt @ world)
    p_ref /= p_ref[2]
    p_src = source.K @ (source.Rt @ world)
    p_src /= p_src[2]

    mapped = _homography(reference, source, depth=10.0) @ p_ref
    mapped /= mapped[2]
    assert np.allclose(mapped, p_src)


def test_depth_constraint_carves_free_space_without_silhouette():
    reading = _rgb_reading("camera", (0.0, 0.0, 0.0))
    # Wide synthetic FOV keeps the complete tested principal-column neighbourhood
    # in view even at the first voxel centre.
    reading.K[0, 0] = reading.K[1, 1] = 1.0
    depth = np.full((11, 11), 5.0, np.float32)
    estimate = DepthEstimate(
        reading=reading, depth=depth,
        confidence=np.ones_like(depth), best_cost=np.zeros_like(depth),
    )
    coords = np.linspace(-2.0, 2.0, 9)
    heightmap = HeightmapReading(
        height=np.full((9, 9), 10.0),
        x_coords=coords, y_coords=coords,
    )

    recon = reconstruct_from_depth_constraints(
        [estimate], heightmap, voxel=1.0, margin=0.0,
        depth_hole_radius_px=0.0,
    )

    z = recon.origin[2] + (np.arange(recon.occ.shape[2]) + 0.5) * recon.voxel
    x = recon.origin[0] + (np.arange(recon.occ.shape[0]) + 0.5) * recon.voxel
    y = recon.origin[1] + (np.arange(recon.occ.shape[1]) + 0.5) * recon.voxel
    ix, iy = np.argmin(np.abs(x)), np.argmin(np.abs(y))
    # Along the principal ray the calibrated depth explicitly clears z < 5.
    assert not np.any(recon.occ[ix, iy, z < 5.0])
    assert np.any(recon.occ[ix, iy, (z >= 5.0) & (z <= 10.0)])
    assert recon.refinement_status == "mask_free_depth_fusion"


def test_rgb_reading_has_no_mask_or_depth_payload():
    reading = _rgb_reading("camera", (0.0, 0.0, 0.0))
    assert reading.kind == "rgb"
    assert not hasattr(reading, "mask")
    assert not hasattr(reading, "depth")
