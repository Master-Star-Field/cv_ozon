import numpy as np
import trimesh

from simcv.estimate import surface_mesh_roundness
from simcv.reconstruct import Reconstruction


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
