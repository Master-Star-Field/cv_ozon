"""Второе окно: 3-D представление объекта, восстановленное из датчиков.

Показывает воксельную реконструкцию (visual hull), наложенный оценённый
bounding box и таблицу сравнения «оценка ↔ эталон».
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from .estimate import Estimate
from .groundtruth import GroundTruth
from .reconstruct import Reconstruction

CAT_COLOR = {"B": "#2e7d32", "C": "#c62828", "D": "#f9a825"}


def reconstruction_grid(recon: Reconstruction) -> pv.DataSet:
    """Воксельная заполненность -> блочная поверхность занятых вокселей."""
    nx, ny, nz = recon.occ.shape
    grid = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=(recon.voxel, recon.voxel, recon.voxel),
        origin=tuple(recon.origin),
    )
    grid.cell_data["occ"] = recon.occ.flatten(order="F").astype(np.uint8)
    return grid.threshold(0.5, scalars="occ")


def add_reconstruction(
    p: pv.Plotter,
    recon: Reconstruction,
    est: Estimate,
    gt: GroundTruth | None = None,
) -> None:
    if (recon.surface_points is not None and recon.surface_faces is not None
            and len(recon.surface_faces)):
        faces = np.hstack([
            np.full((len(recon.surface_faces), 1), 3, dtype=np.int64),
            recon.surface_faces,
        ]).ravel()
        body = pv.PolyData(recon.surface_points, faces)
        if (recon.surface_confidence is not None
                and len(recon.surface_confidence) == body.n_points):
            body.point_data["confidence"] = recon.surface_confidence
            p.add_mesh(
                body, scalars="confidence", cmap="viridis", clim=(0.0, 1.0),
                smooth_shading=True, show_edges=False, opacity=0.82,
                scalar_bar_args={
                    "title": "surface confidence", "vertical": True,
                    "position_x": 0.86, "position_y": 0.20,
                    "width": 0.08, "height": 0.60,
                    "color": "white", "title_font_size": 10,
                    "label_font_size": 9,
                },
            )
        else:
            p.add_mesh(body, color="#4fc3f7", smooth_shading=True,
                       show_edges=False, opacity=1.0)
    else:
        body = reconstruction_grid(recon)
        if body.n_points:
            p.add_mesh(body, color="#4fc3f7", show_edges=False, opacity=1.0)

    if recon.measured_points is not None and len(recon.measured_points):
        measured = recon.measured_points
        # Исходная карта высот может содержать более миллиона точек; для окна
        # равномерного отображения не более 120k, сами данные не сокращаются.
        if len(measured) > 120_000:
            stride = int(np.ceil(len(measured) / 120_000))
            measured = measured[::stride]
        p.add_points(
            measured, color="#ff7043", point_size=2.5,
            render_points_as_spheres=False, label="laser measured points",
        )

    # Оценённый осевой параллелепипед по облаку реконструкции.
    if len(recon.points):
        lo = recon.points.min(0)
        hi = recon.points.max(0)
        box = pv.Box(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
        p.add_mesh(box, style="wireframe", color="yellow", line_width=2)

    title = ("3-D reconstruction from sensors" if gt is not None else
             "3-D reconstruction from Webots sensors (no STL/GT)")
    table = _compare_table(est, gt) if gt is not None else _estimate_table(est)
    p.add_text(title, position="upper_edge", font_size=12, color="white")
    p.add_text(table, position="lower_left", font_size=11,
               font="courier", color="white")
    p.show_axes()
    p.set_background("#101418")


def _compare_table(est: Estimate, gt: GroundTruth) -> str:
    e, g = est.decision.dims_sorted, gt.decision.dims_sorted
    lines = [
        "                EST          GT(STL)",
        f"dims (mm)  {e[0]:6.0f}/{e[1]:3.0f}/{e[2]:3.0f}  "
        f"{g[0]:6.0f}/{g[1]:3.0f}/{g[2]:3.0f}",
        f"max K       {est.max_K:6.2f}       {gt.max_K:6.2f}",
        f"round       {str(est.is_round):>6}       {str(gt.is_round):>6}",
        f"category    {est.decision.category:>6}       {gt.decision.category:>6}",
        "",
        ("MATCH" if est.decision.category == gt.decision.category
         else "MISMATCH"),
    ]
    return "\n".join(lines)


def _estimate_table(est: Estimate) -> str:
    """Таблица результата для системы без доступного эталонного STL."""
    dims = est.decision.dims_sorted
    return "\n".join([
        "             SENSOR ESTIMATE",
        f"dims (mm)   {dims[0]:6.0f}/{dims[1]:3.0f}/{dims[2]:3.0f}",
        f"max K        {est.max_K:6.2f}",
        f"round        {str(est.is_round):>6}",
        f"category     {est.decision.category:>6}",
    ])


def show_reconstruction(recon, est, gt, off_screen=False, screenshot=None):
    """Открывает отдельное окно с реконструкцией (или сохраняет PNG)."""
    p = pv.Plotter(off_screen=off_screen, title="Реконструкция объекта")
    add_reconstruction(p, recon, est, gt)
    if screenshot:
        p.show(screenshot=screenshot, auto_close=True)
    else:
        p.show()
    return p


def save_reconstruction_views(recon, est, gt, prefix, azimuths=(45, 135, 225, 315),
                              elevation_deg=22.0, window=(900, 700)):
    """Сохраняет 3-D реконструкцию с НЕСКОЛЬКИХ ракурсов (разные азимуты).

    prefix: путь-префикс; файлы -> f"{prefix}_view{az}.png". Возвращает список.
    """
    if len(recon.points):
        lo = recon.points.min(0)
        hi = recon.points.max(0)
        center = 0.5 * (lo + hi)
        radius = 2.3 * float(np.linalg.norm(hi - lo)) / 2.0
    else:
        center, radius = np.zeros(3), 500.0
    el = np.radians(elevation_deg)

    p = pv.Plotter(off_screen=True, window_size=window, title="Реконструкция")
    add_reconstruction(p, recon, est, gt)
    p.show(auto_close=False)
    paths = []
    for az in azimuths:
        a = np.radians(az)
        eye = center + radius * np.array(
            [np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)]
        )
        p.camera_position = [tuple(eye), tuple(center), (0, 0, 1)]
        p.reset_camera()  # подгоняем дистанцию, чтобы объект и рамка вошли в кадр
        p.render()
        path = f"{prefix}_view{int(az)}.png"
        p.screenshot(path)
        paths.append(path)
    p.close()
    return paths
