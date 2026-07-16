import numpy as np

from simcv.reconstruct import FREE, OCCUPIED, UNKNOWN, visual_hull
from simcv.sensors.base import HeightmapReading, SilhouetteReading


def test_heightmap_only_distinguishes_surface_from_unknown_interior():
    hm = HeightmapReading(
        height=np.full((5, 5), 10.0),
        x_coords=np.arange(5.0),
        y_coords=np.arange(5.0),
    )
    recon = visual_hull([hm], voxel=2.0, margin=0.0,
                        taubin_iterations=0)

    assert recon.state is not None
    assert np.any(recon.state == OCCUPIED)
    assert np.any(recon.state == UNKNOWN)
    assert np.all(recon.occ == (recon.state != FREE))
    # Верхняя полоса измерена лазером, внутренность лишь допустима.
    assert np.all(recon.state[recon.laser_support & recon.occ] == OCCUPIED)
    assert recon.measured_points.shape == (25, 3)
    assert np.allclose(recon.measured_points[:, 2], 10.0)


def _silhouette(P, mask):
    return SilhouetteReading(
        mask=np.asarray(mask, dtype=bool),
        P=np.asarray(P, dtype=float),
        K=np.eye(3),
        Rt=np.c_[np.eye(3), np.zeros(3)],
        cam_position=np.zeros(3),
        size=(mask.shape[1], mask.shape[0]),
        name="test_camera",
    )


def test_out_of_fov_is_unknown_and_does_not_carve_volume():
    hm = HeightmapReading(
        height=np.full((5, 5), 10.0),
        x_coords=np.arange(5.0),
        y_coords=np.arange(5.0),
    )
    baseline = visual_hull([hm], voxel=2.0, margin=0.0,
                           taubin_iterations=0)
    # Все точки проецируются далеко за пределы изображения: u=v=1000.
    P = np.array([[0, 0, 0, 1000], [0, 0, 0, 1000], [0, 0, 0, 1]])
    camera = _silhouette(P, np.zeros((10, 10), dtype=bool))
    recon = visual_hull([camera, hm], voxel=2.0, margin=0.0,
                        taubin_iterations=0, camera_fusion_mode="strict")

    assert np.array_equal(recon.occ, baseline.occ)
    assert not np.any(recon.free_evidence)


def test_in_frame_background_carves_volume():
    hm = HeightmapReading(
        height=np.full((5, 5), 10.0),
        x_coords=np.arange(5.0),
        y_coords=np.arange(5.0),
    )
    # Все точки попадают в пиксель (5,5), который является background.
    P = np.array([[0, 0, 0, 5], [0, 0, 0, 5], [0, 0, 0, 1]])
    camera = _silhouette(P, np.zeros((10, 10), dtype=bool))
    recon = visual_hull([camera, hm], voxel=2.0, margin=0.0,
                        taubin_iterations=0, camera_fusion_mode="strict")

    assert not np.any(recon.occ)
    assert np.any(recon.free_evidence)
