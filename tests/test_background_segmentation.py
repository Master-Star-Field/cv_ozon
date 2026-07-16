import numpy as np

from simcv.segmentation import BackgroundSegmenter
from simcv.sensors.base import HeightmapReading, RGBReading


def _reading(rgb):
    K = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]])
    Rt = np.c_[np.eye(3), np.zeros(3)]
    return RGBReading(
        rgb=rgb, K=K, Rt=Rt, cam_position=np.zeros(3),
        size=(64, 64), name="camera",
    )


def test_background_segmenter_extracts_unknown_coloured_object_from_rgb():
    background = np.full((64, 64, 3), 45, np.uint8)
    current = background.copy()
    expected = np.zeros((64, 64), bool)
    expected[20:44, 22:42] = True
    current[expected] = np.array([180, 70, 35], np.uint8)
    coords = np.linspace(-10.0, 10.0, 21)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    heights = np.full((21, 21), np.nan)
    heights[(np.abs(xx) <= 4.0) & (np.abs(yy) <= 4.8)] = 20.0
    heightmap = HeightmapReading(
        height=heights,
        x_coords=coords, y_coords=coords,
    )

    result = BackgroundSegmenter(
        color_threshold=12.0, soft_width=2.0, roi_margin_px=3,
        min_component_px=8,
    ).segment(_reading(current), _reading(background), heightmap)

    intersection = np.count_nonzero(result.mask & expected)
    union = np.count_nonzero(result.mask | expected)
    assert intersection / union > 0.80
    assert result.source_rgb is not None
    assert result.background_rgb is not None
    assert result.foreground_probability.shape == expected.shape
