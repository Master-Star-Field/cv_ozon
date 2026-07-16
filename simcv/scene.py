"""Первое окно: 3-D среда — чёрный конвейер, движущийся объект, датчики.

Показывает конвейер как чёрный горизонтальный меш, объект, едущий со скоростью
ленты через зону распознавания, гизмо камер и линию лазера, а также текстовый
оверлей с оценёнными и реальными габаритами и итоговой категорией.
"""
from __future__ import annotations

import time

import numpy as np
import pyvista as pv

from . import config
from .estimate import Estimate
from .groundtruth import GroundTruth

CAT_COLOR = {"B": "#2e7d32", "C": "#c62828", "D": "#f9a825"}


def trimesh_to_pv(mesh) -> pv.PolyData:
    faces = np.hstack(
        [np.full((len(mesh.faces), 1), 3, dtype=np.int64), mesh.faces]
    ).ravel()
    return pv.PolyData(np.asarray(mesh.vertices), faces)


class SimulationScene:
    def __init__(self, plotter: pv.Plotter, mesh, gt: GroundTruth, est: Estimate,
                 cameras=None):
        self.p = plotter
        self.mesh = mesh
        self.gt = gt
        self.est = est
        self.cameras = cameras or config.CAMERAS
        self.actor = None
        self._build()

    def _build(self):
        p = self.p
        p.set_background("#1b1f24")

        # Конвейер — чёрный горизонтальный меш.
        belt = pv.Plane(
            center=(0, 0, 0),
            direction=(0, 0, 1),
            i_size=config.CONVEYOR_LENGTH,
            j_size=config.CONVEYOR_WIDTH,
            i_resolution=30,
            j_resolution=10,
        )
        p.add_mesh(belt, color=config.CONVEYOR_COLOR, show_edges=True,
                   edge_color="#2a2f36", ambient=0.3)

        # Зона распознавания.
        zone = pv.Plane(center=(config.RECOG_X, 0, 0.5), direction=(0, 0, 1),
                        i_size=60, j_size=config.CONVEYOR_WIDTH)
        p.add_mesh(zone, color="#112233", opacity=0.35)

        # Гизмо камер: тело камеры, усечённая пирамида обзора, «отвес» на ленту.
        for cfg in self.cameras:
            self._add_camera_gizmo(cfg)

        # Линия и «плоскость» лазера + гизмо излучателя над лентой.
        lx = config.LASER.x_position
        w = config.CONVEYOR_WIDTH / 2
        p.add_mesh(pv.Line((lx, -w, 0.5), (lx, w, 0.5)), color="red",
                   line_width=5)
        sheet = pv.Plane(center=(lx, 0, 130), direction=(1, 0, 0),
                         i_size=260, j_size=config.CONVEYOR_WIDTH)
        p.add_mesh(sheet, color="red", opacity=0.12)
        # излучатель лазера сверху по центру + луч-веер к линии
        emitter = np.array([lx, 0.0, 260.0])
        p.add_mesh(pv.Sphere(radius=12, center=emitter), color="red")
        for yy in (-w, -w / 2, 0, w / 2, w):
            p.add_mesh(pv.Line(emitter, (lx, yy, 0.5)), color="red",
                       line_width=1, opacity=0.35)
        p.add_point_labels([emitter], ["laser profiler"], font_size=11,
                           text_color="red", shape=None, always_visible=True)

        # Объект.
        poly = trimesh_to_pv(self.mesh)
        color = CAT_COLOR[self.gt.decision.category]
        self.actor = p.add_mesh(poly, color=color, smooth_shading=True,
                                specular=0.3)

        p.add_text("Conveyor - recognition zone", position="upper_edge",
                   font_size=12, color="white")
        self.update_overlay()
        p.show_axes()
        # Ракурс подобран так, чтобы в кадр попадали и лента, и приподнятые камеры.
        p.camera_position = [
            (1500, -1750, 1250), (0, 0, 220), (0, 0, 1),
        ]

    def _add_camera_gizmo(self, cfg):
        """Рисует ориентировочное расположение камеры: корпус + пирамида обзора."""
        p = self.p
        pos = np.asarray(cfg.position, float)
        tgt = np.asarray(cfg.look_at, float)
        fwd = tgt - pos
        dist = float(np.linalg.norm(fwd))
        fwd /= max(dist, 1e-9)
        up_w = np.asarray(cfg.up, float)
        right = np.cross(fwd, up_w)
        if np.linalg.norm(right) < 1e-9:
            up_w = np.array([0.0, 1.0, 0.0])
            right = np.cross(fwd, up_w)
        right /= max(np.linalg.norm(right), 1e-9)
        cam_up = np.cross(right, fwd)

        # тело камеры
        p.add_mesh(pv.Cube(center=pos, x_length=40, y_length=40, z_length=40),
                   color="#90caf9")
        p.add_mesh(pv.Cone(center=pos + fwd * 30, direction=fwd, height=35,
                           radius=18, resolution=20), color="#64b5f6")

        # усечённая пирамида обзора к прямоугольнику в зоне распознавания
        hw, hh = 130.0, 90.0
        corners = [
            tgt + right * hw + cam_up * hh,
            tgt - right * hw + cam_up * hh,
            tgt - right * hw - cam_up * hh,
            tgt + right * hw - cam_up * hh,
        ]
        for c in corners:
            p.add_mesh(pv.Line(pos, c), color="#90caf9", line_width=1,
                       opacity=0.5)
        for i in range(4):
            p.add_mesh(pv.Line(corners[i], corners[(i + 1) % 4]),
                       color="#90caf9", line_width=1, opacity=0.5)

        # «отвес» — проекция камеры на ленту (наглядно, где она стоит по XY)
        ground = np.array([pos[0], pos[1], 0.0])
        p.add_mesh(pv.Line(pos, ground), color="#90caf9", line_width=1,
                   opacity=0.3)
        p.add_mesh(pv.Sphere(radius=8, center=ground), color="#90caf9")
        p.add_point_labels([pos + np.array([0, 0, 45])], [cfg.name],
                           font_size=11, text_color="#90caf9", shape=None,
                           always_visible=True)

    def update_overlay(self):
        e, g = self.est.decision.dims_sorted, self.gt.decision.dims_sorted
        txt = "\n".join([
            "              EST         GT(STL)",
            f"dims(mm)  {e[0]:5.0f}/{e[1]:3.0f}/{e[2]:3.0f}  "
            f"{g[0]:5.0f}/{g[1]:3.0f}/{g[2]:3.0f}",
            f"K          {self.est.max_K:5.2f}       {self.gt.max_K:5.2f}",
            f"category  {self.est.decision.category:>5}       "
            f"{self.gt.decision.category:>5}   "
            f"[{'OK' if self.est.decision.category==self.gt.decision.category else 'XX'}]",
        ])
        self.p.add_text(txt, position="lower_left", font_size=11,
                        font="courier", color="white", name="overlay")

    def set_object_x(self, x: float):
        if self.actor is not None:
            self.actor.position = (x, 0.0, 0.0)


def animate(scene: SimulationScene, off_screen=False, gif_path=None,
            n_frames=90, fps=30):
    """Прогоняет объект через участок.

    В offscreen-режиме собирает кадры (screenshot) и сохраняет GIF через Pillow
    (без зависимости от imageio). Возвращает список кадров (numpy RGB).
    """
    p = scene.p
    x0 = -config.CONVEYOR_LENGTH / 2 + 100
    x1 = config.CONVEYOR_LENGTH / 2 - 100
    xs = np.linspace(x0, x1, n_frames)

    frames = []
    p.show(interactive_update=True, auto_close=False)
    for x in xs:
        scene.set_object_x(float(x))
        p.update()
        if off_screen:
            frames.append(p.screenshot(return_img=True))
        else:
            # Без ограничения частоты цикл завершается быстрее, чем macOS/VTK
            # успевает показать первые кадры, и движение визуально не видно.
            time.sleep(1.0 / fps)
    scene.set_object_x(0.0)  # оставить объект в зоне
    p.update()

    if off_screen and gif_path and frames:
        _save_gif(frames, gif_path)
    return frames


def _save_gif(frames, path, fps=20):
    from PIL import Image

    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)
