import numpy as np
import trimesh

from simcv import config
from simcv.sensors.base import WorldState
from simcv.sensors.camera import DepthCamera


def test_silhouette_does_not_depend_on_triangle_winding():
    vertices = np.array([
        [-10.0, 0.0, -10.0],
        [10.0, 0.0, -10.0],
        [0.0, 0.0, 10.0],
    ])
    front = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2]], process=False)
    back = trimesh.Trimesh(vertices=vertices, faces=[[0, 2, 1]], process=False)
    cfg = config.CameraConfig(
        name="test", width_px=200, height_px=200, focal_mm=4.0,
        position=(0.0, -100.0, 0.0), look_at=(0.0, 0.0, 0.0),
    )
    camera = DepthCamera(cfg, carve_width=200)

    a = camera.capture(WorldState(front)).mask
    b = camera.capture(WorldState(back)).mask

    assert np.array_equal(a, b)
    assert np.any(a)


def test_overlapping_triangles_are_unioned_not_even_odd_cancelled():
    vertices = np.array([
        [-10.0, 0.0, -10.0],
        [10.0, 0.0, -10.0],
        [0.0, 0.0, 10.0],
    ])
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=[[0, 1, 2], [0, 1, 2]], process=False
    )
    cfg = config.CameraConfig(
        name="test", width_px=200, height_px=200, focal_mm=4.0,
        position=(0.0, -100.0, 0.0), look_at=(0.0, 0.0, 0.0),
    )
    mask = DepthCamera(cfg, carve_width=200).capture(WorldState(mesh)).mask

    assert np.count_nonzero(mask) > 100


def test_top_camera_covers_allowed_footprint_at_max_laser_height():
    top_cfg = next(c for c in config.CAMERAS_NEW if c.name == "cam_top")
    camera = DepthCamera(top_cfg, carve_width=config.RECON.carve_width)
    corners = np.array([
        [x, y, z]
        for x in (-225.0, 225.0)
        for y in (-160.0, 160.0)
        for z in (0.0, config.LASER.max_height)
    ])
    uv, depth = camera.project(corners)

    assert np.all(depth > 0)
    assert np.all((uv[:, 0] >= 0) & (uv[:, 0] < camera.W))
    assert np.all((uv[:, 1] >= 0) & (uv[:, 1] < camera.H))
