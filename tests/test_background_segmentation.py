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


class _FixedLaserGeometrySegmenter(BackgroundSegmenter):
    """Изолирует проверку принадлежности компоненты текущему профилю."""

    def _laser_geometry(self, reading, heightmap):
        shape = reading.rgb.shape[:2]
        roi = np.zeros(shape, bool)
        roi[2:-2, 2:-2] = True
        seed = np.zeros(shape, bool)
        prior = np.zeros(shape, bool)
        seed[28:32, 28:32] = True
        prior[20:40, 20:40] = True
        return roi, seed, prior


def test_background_segmenter_rejects_unrelated_object_without_laser_support():
    background = np.full((64, 64, 3), 45, np.uint8)
    current = background.copy()
    current[18:42, 18:42] = np.array([180, 70, 35], np.uint8)
    current[8:16, 48:60] = np.array([35, 160, 190], np.uint8)
    heightmap = HeightmapReading(
        height=np.array([[20.0]]),
        x_coords=np.array([0.0]),
        y_coords=np.array([0.0]),
    )

    result = _FixedLaserGeometrySegmenter(
        color_threshold=12.0,
        soft_width=2.0,
        roi_margin_px=0,
        min_component_px=8,
        component_support_margin_px=0,
        min_laser_support_px=1,
    ).segment(_reading(current), _reading(background), heightmap)

    assert np.count_nonzero(result.mask[20:40, 20:40]) > 350
    assert not np.any(result.mask[8:16, 48:60])
