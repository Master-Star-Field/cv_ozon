from dataclasses import replace

import cv2
import numpy as np

from simcv import config, estimate
from simcv.reconstruct import Reconstruction
from simcv.sensors.base import SilhouetteReading
from simcv.topview import TopViewRoundness, analyze_top_view


def _reading(mask: np.ndarray, name: str = "cam_top") -> SilhouetteReading:
    height, width = mask.shape
    K = np.array([
        [100.0, 0.0, width / 2],
        [0.0, 100.0, height / 2],
        [0.0, 0.0, 1.0],
    ])
    Rt = np.c_[np.eye(3), np.zeros(3)]
    return SilhouetteReading(
        mask=mask.astype(bool),
        P=K @ Rt,
        K=K,
        Rt=Rt,
        cam_position=np.zeros(3),
        size=(width, height),
        name=name,
    )


def test_top_view_accepts_clean_circle():
    mask = np.zeros((256, 256), np.uint8)
    cv2.circle(mask, (128, 128), 55, 1, -1)

    result = analyze_top_view([_reading(mask)], config.TOP_VIEW)

    assert result.available
    assert result.is_round
    assert result.K > 0.95
    assert result.compactness > 0.85


def test_top_view_rejects_rectangle_and_clipped_circle():
    rectangle = np.zeros((256, 256), np.uint8)
    cv2.rectangle(rectangle, (48, 88), (208, 168), 1, -1)
    clipped = np.zeros((256, 256), np.uint8)
    cv2.circle(clipped, (8, 128), 55, 1, -1)

    assert not analyze_top_view(
        [_reading(rectangle)], config.TOP_VIEW
    ).is_round
    assert not analyze_top_view(
        [_reading(clipped)], config.TOP_VIEW
    ).is_round


def test_top_view_ignores_small_disconnected_noise():
    mask = np.zeros((256, 256), np.uint8)
    cv2.circle(mask, (128, 128), 55, 1, -1)
    for x, y in ((20, 20), (230, 25), (25, 225), (230, 230)):
        cv2.circle(mask, (x, y), 2, 1, -1)

    result = analyze_top_view([_reading(mask)], config.TOP_VIEW)

    assert result.is_round
    assert result.component_dominance == 1.0


def test_top_view_camera_and_thresholds_come_from_configuration():
    mask = np.zeros((256, 256), np.uint8)
    cv2.circle(mask, (128, 128), 55, 1, -1)
    parameters = replace(
        config.TOP_VIEW,
        camera_name="overhead",
        min_compactness=0.99,
    )

    result = analyze_top_view(
        [_reading(mask, name="overhead")], parameters
    )

    assert result.available
    assert not result.is_round


def test_positive_top_view_evidence_is_fused_into_estimate():
    occ = np.ones((30, 20, 10), dtype=bool)
    grid = np.argwhere(occ).astype(float) * 3.0
    recon = Reconstruction(
        origin=np.zeros(3),
        voxel=3.0,
        occ=occ,
        points=grid,
    )
    top_view = TopViewRoundness(
        available=True,
        is_round=True,
        K=0.96,
        reason="тест",
    )

    result = estimate.estimate(recon, top_view=top_view)

    assert result.top_view_round
    assert result.top_view_K == 0.96
    assert result.is_round
    assert result.decision.category == "D"
