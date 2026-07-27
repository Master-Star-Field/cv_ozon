import cv2
import numpy as np
import trimesh

from simcv.estimate import profiler_dims_from_heightmap, surface_mesh_roundness
from simcv.reconstruct import Reconstruction
from simcv.sensors.base import HeightmapReading


def test_profiler_oriented_dims_do_not_grow_with_yaw():
    step = 2.0
    x_coords = np.arange(-220.0, 222.0, step)
    y_coords = np.arange(-220.0, 222.0, step)
    mask = np.zeros((len(y_coords), len(x_coords)), np.uint8)
    box = cv2.boxPoints(((110.0, 110.0), (150.0, 50.0), 37.0))
    cv2.fillConvexPoly(mask, np.rint(box).astype(np.int32), 1)
    height = np.full(mask.shape, np.nan)
    height[mask.astype(bool)] = 40.0
    reading = HeightmapReading(
        height=height,
        x_coords=x_coords,
        y_coords=y_coords,
    )

    dims = np.sort(profiler_dims_from_heightmap(reading))

    assert np.allclose(dims, [40.0, 102.0, 302.0], atol=5.0)


def test_surface_roundness_uses_obb_axes_for_rotated_cylinder():
    mesh = trimesh.creation.cylinder(radius=20.0, height=100.0, sections=64)
    transform = trimesh.transformations.euler_matrix(0.41, 0.57, 0.23)
    mesh.apply_transform(transform)
    recon = Reconstruction(
        origin=np.zeros(3), voxel=3.0,
        occ=np.zeros((1, 1, 1), dtype=bool),
        points=np.asarray(mesh.vertices),
        surface_points=np.asarray(mesh.vertices),
        surface_faces=np.asarray(mesh.faces),
    )

    is_round, max_k, spans = surface_mesh_roundness(
        recon, min_span_mm=15.0, max_slices_per_axis=20,
    )

    assert is_round
    assert max_k > 0.8
    assert max(spans) >= 15
