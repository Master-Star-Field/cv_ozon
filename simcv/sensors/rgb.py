"""Виртуальная RGB-камера для mask-free multi-view stereo.

STL используется только внутри ``capture`` как физический объект симуляции.
Наружу возвращаются RGB, intrinsics и extrinsics; z-buffer, mask и mesh в
реконструктор не передаются.
"""
from __future__ import annotations

import numpy as np

from .base import RGBReading, Sensor, WorldState


def _camera_axes(position, target, up) -> np.ndarray:
    """Cam->world axes в OpenCV convention: x right, y down, z forward."""
    position = np.asarray(position, float)
    target = np.asarray(target, float)
    up = np.asarray(up, float)
    z = target - position
    z /= np.linalg.norm(z) + 1e-12
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, np.array([1.0, 0.0, 0.0]))
    x /= np.linalg.norm(x) + 1e-12
    y = np.cross(z, x)
    y /= np.linalg.norm(y) + 1e-12
    return np.stack((x, y, z), axis=1)


def _object_texture(size: int = 256, seed: int = 0) -> np.ndarray:
    """Разнообразный, но view-invariant материал неизвестного товара."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    palette = np.array([
        [42, 45, 48], [210, 210, 205], [35, 85, 155], [170, 55, 45],
        [220, 155, 35], [55, 135, 85], [115, 75, 145], [90, 90, 85],
    ], float)
    base = palette[seed % len(palette)]
    fine = np.sin((0.045 + 0.02 * rng.random()) * x
                  + (0.035 + 0.02 * rng.random()) * y)
    bands = ((x + 2 * y + seed) // 55) % 2
    variation = 12.0 * fine[..., None] + 7.0 * bands[..., None]
    image = base + variation
    # Небольшая этикетка/печать: она помогает stereo, но не делает каждый
    # товар искусственно высокотекстурным.
    label = (x > size * 0.28) & (x < size * 0.72) \
        & (y > size * 0.38) & (y < size * 0.62)
    image[label] = 0.65 * image[label] + 0.35 * np.array([225, 225, 215])
    return np.clip(image, 0, 255).astype(np.uint8)


def _belt_texture(size: int = 512) -> np.ndarray:
    """Матовая лента с неоднородностью и продольными следами."""
    y, x = np.mgrid[0:size, 0:size]
    grain = 5.0 * np.sin(0.17 * x + 0.07 * y) + 3.0 * np.sin(0.43 * y)
    seam = 8.0 * (((x // 96) % 2) == 0)
    base = 42.0 + grain + seam
    return np.clip(np.stack((base * 0.95, base, base * 1.04), axis=2), 0, 255).astype(np.uint8)


class RGBCamera(Sensor):
    """Рендер текущей calibrated camera без экспорта silhouette/depth."""

    def __init__(self, cfg, noise_cfg=None, image_width: int = 384):
        self.cfg = cfg
        self.name = cfg.name
        self.noise = noise_cfg
        scale = float(image_width) / float(cfg.width_px)
        self.W = int(round(cfg.width_px * scale))
        self.H = int(round(cfg.height_px * scale))
        self.K = np.asarray(cfg.K, float).copy()
        self.K[0, :] *= scale
        self.K[1, :] *= scale
        self.K[2, 2] = 1.0
        self.R_cw = _camera_axes(cfg.position, cfg.look_at, cfg.up)
        R_wc = self.R_cw.T
        position = np.asarray(cfg.position, float)
        self.Rt = np.c_[R_wc, -R_wc @ position]

    def _postprocess(self, rgb: np.ndarray) -> np.ndarray:
        """Экспозиция, виньетирование и sensor noise без доступа к mesh."""
        image = rgb.astype(np.float32)
        yy, xx = np.mgrid[-1:1:complex(self.H), -1:1:complex(self.W)]
        vignette = 1.0 - 0.10 * (xx * xx + yy * yy)
        image *= vignette[..., None]
        if self.noise is not None and getattr(self.noise, "enable", False):
            gain = 1.0 + np.random.normal(
                0.0, float(getattr(self.noise, "rgb_exposure_gain_std", 0.02))
            )
            bias = np.random.normal(
                0.0, float(getattr(self.noise, "rgb_exposure_bias_std", 1.5))
            )
            std = float(getattr(self.noise, "rgb_sensor_std", 2.0))
            image = gain * image + bias + np.random.normal(0.0, std, image.shape)
        return np.clip(image, 0, 255).astype(np.uint8)

    def _render(self, mesh=None) -> RGBReading:
        import pyvista as pv

        plotter = pv.Plotter(off_screen=True, window_size=(self.W, self.H))
        plotter.set_background((0.08, 0.09, 0.10))
        belt = pv.Plane(
            center=(0.0, 0.0, -0.5), direction=(0.0, 0.0, 1.0),
            i_size=1600.0, j_size=700.0,
        )
        belt.texture_map_to_plane(inplace=True)
        plotter.add_mesh(
            belt, texture=pv.numpy_to_texture(_belt_texture()),
            ambient=0.45, diffuse=0.55, specular=0.02,
        )

        if mesh is not None:
            faces = np.hstack((
                np.full((len(mesh.faces), 1), 3, dtype=np.int64), mesh.faces
            )).ravel()
            poly = pv.PolyData(np.asarray(mesh.vertices, float), faces)
            vertices = np.asarray(mesh.vertices, float)
            center = np.asarray(mesh.bounding_box.centroid, float)
            local = vertices - center
            period = 70.0
            uv = np.column_stack((
                np.mod((local[:, 0] + 0.37 * local[:, 2]) / period, 1.0),
                np.mod((local[:, 1] + 0.23 * local[:, 2]) / period, 1.0),
            )).astype(np.float32)
            poly.active_texture_coordinates = uv
            material_seed = (len(mesh.vertices) * 73856093
                             + len(mesh.faces) * 19349663) & 0xFFFFFFFF
            texture = pv.numpy_to_texture(_object_texture(seed=material_seed))
            plotter.add_mesh(
                poly, texture=texture, smooth_shading=True,
                ambient=0.35, diffuse=0.65, specular=0.12, specular_power=18,
            )

        plotter.remove_all_lights()
        key = pv.Light(
            position=(-350.0, -250.0, 850.0), focal_point=(0.0, 0.0, 0.0),
            intensity=0.85,
        )
        fill = pv.Light(
            position=(450.0, 300.0, 550.0), focal_point=(0.0, 0.0, 80.0),
            intensity=0.45,
        )
        plotter.add_light(key)
        plotter.add_light(fill)
        try:
            plotter.enable_shadows()
        except Exception:
            pass

        camera = plotter.camera
        camera.position = tuple(self.cfg.position)
        camera.focal_point = tuple(self.cfg.look_at)
        camera.up = tuple(self.cfg.up)
        fy = float(self.K[1, 1])
        camera.view_angle = float(np.rad2deg(2.0 * np.arctan(self.H / (2.0 * fy))))
        plotter.reset_camera_clipping_range()
        plotter.render()
        rgb = np.asarray(plotter.screenshot(return_img=True))[:, :, :3].copy()
        plotter.close()
        rgb = self._postprocess(rgb)
        return RGBReading(
            rgb=rgb.astype(np.uint8), K=self.K.copy(), Rt=self.Rt.copy(),
            cam_position=np.asarray(self.cfg.position, float),
            size=(self.W, self.H), name=self.name,
        )

    def capture(self, world: WorldState) -> RGBReading:
        return self._render(world.mesh)

    def capture_background(self) -> RGBReading:
        """Калибровочный кадр пустой ленты; STL сюда не передаётся."""
        return self._render(None)
