import numpy as np

from simcv.webots_adapter import (
    ProfileAccumulator,
    bgra_to_rgb,
    camera_intrinsics,
    profile_from_lidar_pose,
    rgb_reading_from_webots_pose,
)


def test_bgra_and_camera_intrinsics():
    bgra = bytes([3, 2, 1, 255, 6, 5, 4, 255])
    rgb = bgra_to_rgb(bgra, 2, 1)
    assert rgb.tolist() == [[[1, 2, 3], [4, 5, 6]]]
    K = camera_intrinsics(612, 512, 0.9713571584832836)
    assert K[0, 0] == K[1, 1]
    assert np.allclose(K[:2, 2], [306, 256])


def test_webots_side_camera_pose_uses_local_plus_x_as_forward():
    image = np.zeros((512, 612, 3), np.uint8)
    # Поворот на +120° вокруг (1, 1, 1) направляет локальную +X по мировой +Y,
    # как у левой камеры, настроенной в интерфейсе Webots.
    orientation = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    reading = rgb_reading_from_webots_pose(
        image,
        name="left",
        horizontal_fov=0.9713571584832836,
        position_m=(0.0, -0.45, 0.1025333333333),
        orientation=orientation,
    )
    projected = (reading.K @ reading.Rt) @ np.array([
        0.0, 0.0, 102.5333333333, 1.0,
    ])
    projected = projected[:2] / projected[2]
    assert np.allclose(projected, [306.0, 256.0], atol=1e-6)


def test_webots_camera_pixel_axes_match_documented_y_left_z_up():
    image = np.zeros((512, 612, 3), np.uint8)
    reading = rgb_reading_from_webots_pose(
        image,
        name="identity",
        horizontal_fov=0.9713571584832836,
        position_m=(0.0, 0.0, 0.0),
        orientation=np.eye(3),
    )
    P = reading.K @ reading.Rt
    center = P @ np.array([1.0, 0.0, 0.0, 1.0])
    right = P @ np.array([1.0, -0.1, 0.0, 1.0])
    down = P @ np.array([1.0, 0.0, -0.1, 1.0])
    center = center[:2] / center[2]
    right = right[:2] / right[2]
    down = down[:2] / down[2]
    assert right[0] > center[0]
    assert down[1] > center[1]


def test_moving_heightmap():
    acc = ProfileAccumulator(
        belt_z_mm=0.0, object_threshold_mm=1.0,
        x_step_mm=1.0, y_step_mm=1.0, y_min_mm=-5, y_max_mm=5,
    )
    acc.add(10.0, np.array([-1.0, 0.0, 1.0]), np.array([10.0, 12.0, 10.0]))
    acc.add(11.0, np.array([-1.0, 0.0, 1.0]), np.array([9.0, 11.0, 9.0]))
    result = acc.finalize(reference_encoder_mm=10.5)
    assert result.height.shape == (3, 2)
    assert np.allclose(np.diff(result.x_coords), 1.0)
    assert np.nanmax(result.height) == 12.0


def test_profiler_threshold_keeps_two_millimeter_product():
    acc = ProfileAccumulator(
        belt_z_mm=0.0,
        object_threshold_mm=0.5,
        y_min_mm=-5.0,
        y_max_mm=5.0,
    )
    y = np.array([-1.0, 0.0, 1.0])
    z = np.array([0.49, 2.0, 0.51])

    mask = acc.object_mask(y, z)

    assert mask.tolist() == [False, True, True]


def test_single_layer_lidar_fan_maps_to_flat_belt():
    fov = 0.2
    height = 5.0
    angles = np.linspace(-fov / 2.0, fov / 2.0, 5)
    ranges = height / np.cos(angles)
    # Поворот на +90° вокруг Y направляет центральный локальный луч +X вниз,
    # вдоль -Z системы SensorRig.
    orientation = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ])
    points = profile_from_lidar_pose(
        ranges,
        horizontal_fov=fov,
        position_m=(0.0, 0.0, height),
        orientation=orientation,
    )
    expected_y = height * np.tan(angles) * 1000.0
    np.testing.assert_allclose(points[:, 1], expected_y)
    np.testing.assert_allclose(points[:, 2], 0.0, atol=1e-9)
