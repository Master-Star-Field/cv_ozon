"""Offscreen RGB-рендер меша с виртуальных камер — ЕДИНСТВЕННЫЙ вход нейросетей.

Никакого лазера: сети получают только RGB. Возвращаем вместе с картинкой
интринсики рендера (fx, fy, cx, cy для данного разрешения) и экстринсики
(поза камеры), чтобы можно было метрически back-project'ить предсказанную сетью
глубину/нормали в мировые координаты.

Соглашение камеры — OpenCV: x вправо, y вниз, z вперёд (вдоль взгляда).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RenderView:
    rgb: np.ndarray            # (H, W, 3) uint8 — вход сети
    depth: np.ndarray          # (H, W) float32 — GT-глубина (метры→мм), для оракула/масштаба; NaN где фон
    K: np.ndarray              # (3, 3) интринсики рендера
    R_cw: np.ndarray           # (3, 3) cam->world (столбцы = оси камеры в мире)
    position: np.ndarray       # (3,) позиция камеры в мире, мм
    size: tuple[int, int]      # (W, H)
    view_angle_deg: float
    name: str = "view"

    def backproject(self, depth: np.ndarray | None = None) -> np.ndarray:
        """Депроекция карты глубины (мм, вдоль оси z камеры) в облако точек (мир).

        depth=None → используется GT-глубина рендера (оракул). Возвращает (N, 3).
        """
        d = self.depth if depth is None else depth
        H, W = d.shape
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        vs, us = np.where(np.isfinite(d) & (d > 0))
        z = d[vs, us].astype(np.float64)
        x = (us - cx) / fx * z
        y = (vs - cy) / fy * z
        pts_cam = np.stack([x, y, z], axis=1)
        return self.position[None, :] + pts_cam @ self.R_cw.T


def look_at_axes(position, target, up_world=(0, 0, 1)):
    """Оси камеры (OpenCV) в мире: возвращает R_cw (столбцы = x_cam,y_cam,z_cam)."""
    position = np.asarray(position, float)
    target = np.asarray(target, float)
    up_world = np.asarray(up_world, float)
    z_cam = target - position
    z_cam /= (np.linalg.norm(z_cam) + 1e-12)
    x_cam = np.cross(z_cam, up_world)
    if np.linalg.norm(x_cam) < 1e-9:                 # взгляд || up
        x_cam = np.cross(z_cam, np.array([1.0, 0, 0]))
    x_cam /= (np.linalg.norm(x_cam) + 1e-12)
    y_cam = np.cross(z_cam, x_cam)                    # вниз
    y_cam /= (np.linalg.norm(y_cam) + 1e-12)
    return np.stack([x_cam, y_cam, z_cam], axis=1)


def _intrinsics(width, height, view_angle_deg):
    """K из вертикального FOV (квадратный пиксель, cx/cy в центре)."""
    fy = (height / 2.0) / np.tan(np.deg2rad(view_angle_deg) / 2.0)
    fx = fy
    return np.array([[fx, 0, width / 2.0], [0, fy, height / 2.0], [0, 0, 1.0]])


def render_view(mesh, position, target=(0, 0, 60.0), up=(0, 0, 1),
                width=512, height=512, view_angle_deg=None, fit=1.25,
                bg=(0.02, 0.02, 0.02), name="view") -> RenderView:
    """Рендерит меш offscreen из заданной позы. Возвращает RenderView.

    view_angle_deg=None → авто-подбор, чтобы объект занимал ~1/fit кадра.
    """
    import pyvista as pv

    target = np.asarray(target, float)
    position = np.asarray(position, float)

    # авто-FOV: угловой размер объекта из позиции камеры
    if view_angle_deg is None:
        radius = float(np.linalg.norm(mesh.extents) / 2.0)
        dist = float(np.linalg.norm(position - mesh.bounding_box.centroid))
        view_angle_deg = float(np.rad2deg(2 * np.arctan(fit * radius / max(dist, 1e-3))))
        view_angle_deg = float(np.clip(view_angle_deg, 5.0, 120.0))

    faces = np.hstack([np.full((len(mesh.faces), 1), 3, np.int64),
                       mesh.faces]).ravel()
    pd = pv.PolyData(mesh.vertices, faces)

    pl = pv.Plotter(off_screen=True, window_size=(width, height))
    pl.set_background(bg)
    pl.add_mesh(pd, color=(0.72, 0.72, 0.75), smooth_shading=True,
                specular=0.3, specular_power=15)
    pl.enable_lightkit()
    cam = pl.camera
    cam.position = tuple(position)
    cam.focal_point = tuple(target)
    cam.up = tuple(up)
    cam.view_angle = view_angle_deg
    pl.render()

    rgb = np.asarray(pl.screenshot(return_img=True))[:, :, :3].astype(np.uint8)
    # GT-глубина (для оракула/масштаба): pyvista даёт z-буфер вдоль взгляда, отриц.
    try:
        zbuf = pl.get_image_depth()  # (H, W), NaN на фоне, отрицательные (вперёд -z)
        depth = np.abs(zbuf).astype(np.float32)
        depth[~np.isfinite(zbuf)] = np.nan
    except Exception:
        depth = np.full((height, width), np.nan, np.float32)
    pl.close()

    K = _intrinsics(width, height, view_angle_deg)
    R_cw = look_at_axes(position, target, up)
    return RenderView(rgb=rgb, depth=depth, K=K, R_cw=R_cw, position=position,
                      size=(width, height), view_angle_deg=view_angle_deg, name=name)


def conveyor_rig(mesh, n_side=5, elevation_deg=18.0, width=384, height=384):
    """Стандартный набор камер для нейро-трека: кольцо боковых видов + вид сверху.

    Боковые (низкая элевация) дают силуэт полного контура (в т.ч. круглого у
    лежащих тел); верхний — карту высот. Никакого лазера — только камеры.
    """
    c = np.asarray(mesh.bounding_box.centroid, float)
    views = default_views(mesh, n_azimuth=n_side, elevation_deg=elevation_deg,
                           width=width, height=height)
    top = render_view(mesh, position=c + np.array([0.0, 0.0, 900.0]),
                      target=c, up=(1, 0, 0), width=width, height=height,
                      name="top")
    views.append(top)
    return views


def default_views(mesh, n_azimuth=3, elevation_deg=35.0, width=512, height=512):
    """Кольцо ракурсов вокруг объекта сверху-сбоку (только камеры, без лазера)."""
    c = np.asarray(mesh.bounding_box.centroid, float)
    radius = float(np.linalg.norm(mesh.extents)) * 1.6 + 200.0
    el = np.deg2rad(elevation_deg)
    views = []
    for k in range(n_azimuth):
        az = 2 * np.pi * k / n_azimuth
        pos = c + radius * np.array([np.cos(az) * np.cos(el),
                                     np.sin(az) * np.cos(el),
                                     np.sin(el)])
        views.append(render_view(mesh, position=pos, target=c,
                                  width=width, height=height, name=f"view{k}"))
    return views
