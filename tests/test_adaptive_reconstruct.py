import numpy as np
from skimage.measure import marching_cubes

from simcv.reconstruction import adaptive_marching_cubes


def test_adaptive_blocks_improve_implicit_sphere_surface():
    origin = np.array([-6.0, -6.0, -6.0])
    coarse_step = 2.0
    axis = np.arange(-6.0, 6.0 + coarse_step, coarse_step)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    radius = 4.3
    field = radius - np.sqrt(x * x + y * y + z * z)

    coarse_vertices, _, _, _ = marching_cubes(
        field, level=0.0, spacing=(coarse_step,) * 3
    )
    coarse_vertices += origin
    coarse_error = np.mean(np.abs(np.linalg.norm(coarse_vertices, axis=1) - radius))

    def evaluator(points):
        return radius - np.linalg.norm(points, axis=1)

    vertices, faces, normals, blocks = adaptive_marching_cubes(
        field, origin, coarse_step=coarse_step, fine_step=0.5,
        block_cells=2, evaluator=evaluator, max_blocks=100,
    )
    refined_error = np.mean(np.abs(np.linalg.norm(vertices, axis=1) - radius))

    assert blocks > 0
    assert len(faces) > 0
    assert normals.shape == vertices.shape
    assert refined_error < coarse_error * 0.5
