"""Локальное уточнение неявного поля около поверхности.

Модуль не знает о категориях товаров и не использует shape priors. Он получает
грубое поле, функцию его измерения в произвольных XYZ-точках и строит более
плотную поверхность только в блоках, пересекающих нулевой уровень.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..sensors.base import SilhouetteReading


CameraField = tuple[
    SilhouetteReading, np.ndarray, np.ndarray, np.ndarray
]


def _remap_flat(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Билинейный ``cv2.remap`` для длинного списка координат."""
    import cv2

    parts = []
    for start in range(0, len(u), 30_000):
        stop = min(start + 30_000, len(u))
        parts.append(cv2.remap(
            image,
            u[start:stop].astype(np.float32).reshape(-1, 1),
            v[start:stop].astype(np.float32).reshape(-1, 1),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=-1e3,
        ).ravel())
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def sample_camera_evidence(
    points: np.ndarray,
    camera_fields: list[CameraField],
    calibration_uncertainty_mm: float = 0.5,
):
    """Поля камер в мм через Jacobian проекции.

    Возвращает matrices ``(M,N)``: signed distance, mm/px, uncertainty и FOV.
    Локальная нормализация ``d / ||J_pi^T grad(d)||`` учитывает fx/fy,
    глубину и направление границы в изображении.
    """
    points = np.asarray(points, dtype=np.float32)
    n = len(points)
    if not camera_fields:
        empty_f = np.empty((0, n), dtype=np.float32)
        empty_b = np.empty((0, n), dtype=bool)
        return empty_f, empty_f.copy(), empty_f.copy(), empty_b

    hom = np.c_[points, np.ones(n, dtype=np.float32)]
    values, scales, uncertainties, views = [], [], [], []
    for reading, sdf, grad_u, grad_v in camera_fields:
        Rt = reading.Rt.astype(np.float32)
        camera = (Rt @ hom.T).T
        xc, yc = camera[:, 0], camera[:, 1]
        uvw = (reading.P.astype(np.float32) @ hom.T).T
        depth = uvw[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = uvw[:, 0] / depth
            v = uvw[:, 1] / depth
        width, height = reading.size
        in_view = (
            (depth > 1e-6) & (u >= 0.0) & (u <= width - 1.0)
            & (v >= 0.0) & (v <= height - 1.0)
        )
        d = _remap_flat(sdf, u, v)
        gu = _remap_flat(grad_u, u, v)
        gv = _remap_flat(grad_v, u, v)

        fx = max(float(reading.K[0, 0]), 1e-6)
        fy = max(float(reading.K[1, 1]), 1e-6)
        safe_z = np.maximum(depth, 1e-6)
        # grad в системе камеры, затем в мировой системе через R^T.
        grad_camera = np.column_stack((
            gu * fx / safe_z,
            gv * fy / safe_z,
            -gu * fx * xc / (safe_z * safe_z)
            - gv * fy * yc / (safe_z * safe_z),
        ))
        grad_world = grad_camera @ Rt[:, :3]
        norm = np.linalg.norm(grad_world, axis=1)
        fallback = safe_z / np.sqrt(fx * fy)
        mm_per_px = fallback.copy()
        np.divide(1.0, norm, out=mm_per_px, where=norm > 1e-7)
        metric = d * mm_per_px
        sigma_pixel = max(float(reading.boundary_sigma_px), 1e-3) * mm_per_px
        sigma = np.sqrt(
            sigma_pixel * sigma_pixel + calibration_uncertainty_mm ** 2
        )
        metric[~in_view] = np.inf
        mm_per_px[~in_view] = np.inf
        sigma[~in_view] = np.inf
        values.append(metric.astype(np.float32))
        scales.append(mm_per_px.astype(np.float32))
        uncertainties.append(sigma.astype(np.float32))
        views.append(in_view)
    return (
        np.stack(values), np.stack(scales), np.stack(uncertainties),
        np.stack(views),
    )


def aggregate_camera_fields(
    values: np.ndarray,
    uncertainties: np.ndarray,
    mode: str,
    consensus_vetoes: int,
    outlier_sigma: float = 3.0,
):
    """Объединить камеры строгим minimum или устойчивым consensus.

    Visual hull требует minimum. В robust-режиме он заменяется вторым
    минимумом только для статистически сильного одиночного отрицательного
    veto: ближайшая следующая камера должна оставлять точку внутри. Два
    согласованных отрицательных наблюдения сохраняют строгий minimum.
    """
    if values.shape[0] == 0:
        n = values.shape[1]
        return np.full(n, np.inf, np.float32), np.full(n, np.inf, np.float32)
    if mode not in ("strict", "robust"):
        raise ValueError(f"Неизвестный camera fusion mode: {mode}")
    valid_count = np.isfinite(values).sum(axis=0)
    order = np.argsort(values, axis=0)
    columns = np.arange(values.shape[1])
    selected = order[0].copy()
    if mode == "robust" and values.shape[0] > 1:
        first = order[0]
        second = order[1]
        first_value = values[first, columns]
        first_sigma = uncertainties[first, columns]
        second_value = values[second, columns]
        isolated = (
            (valid_count >= max(2, int(consensus_vetoes)))
            & np.isfinite(first_sigma)
            & (first_value < -float(outlier_sigma) * first_sigma)
            & (second_value >= 0.0)
        )
        selected[isolated] = second[isolated]
    field = values[selected, columns].copy()
    sigma = uncertainties[selected, columns].copy()
    field[valid_count == 0] = np.inf
    sigma[valid_count == 0] = np.inf
    return field.astype(np.float32), sigma.astype(np.float32)


def sample_sensor_field(
    points: np.ndarray,
    signed_silhouettes: list[CameraField],
    height_interpolator: RegularGridInterpolator,
    outside_value: float,
    camera_fusion_mode: str = "strict",
    camera_consensus_vetoes: int = 1,
    calibration_uncertainty_mm: float = 0.5,
    camera_outlier_sigma: float = 3.0,
) -> np.ndarray:
    """Вычислить поле visual hull в произвольных мировых XYZ-точках."""
    points = np.asarray(points, dtype=np.float32)
    laser_h = height_interpolator(points[:, [1, 0]])
    fusion = np.where(
        np.isfinite(laser_h), laser_h - points[:, 2], -abs(outside_value)
    ).astype(np.float32)
    if not signed_silhouettes or not len(points):
        return fusion
    values, _, uncertainty, _ = sample_camera_evidence(
        points, signed_silhouettes,
        calibration_uncertainty_mm=calibration_uncertainty_mm,
    )
    camera, _ = aggregate_camera_fields(
        values, uncertainty, camera_fusion_mode, camera_consensus_vetoes,
        outlier_sigma=camera_outlier_sigma,
    )
    return np.minimum(fusion, camera)


def adaptive_marching_cubes(
    coarse_field: np.ndarray,
    sample_origin: np.ndarray,
    coarse_step: float,
    fine_step: float,
    block_cells: int,
    evaluator: Callable[[np.ndarray], np.ndarray],
    max_blocks: int,
):
    """Marching Cubes только в coarse-блоках, пересекающих уровень ``F=0``."""
    from skimage.measure import marching_cubes

    corners = [
        coarse_field[dx:coarse_field.shape[0] - 1 + dx,
                     dy:coarse_field.shape[1] - 1 + dy,
                     dz:coarse_field.shape[2] - 1 + dz]
        for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)
    ]
    cell_min = np.minimum.reduce(corners)
    cell_max = np.maximum.reduce(corners)
    crossing = np.isfinite(cell_min) & np.isfinite(cell_max)
    crossing &= (cell_min <= 0.0) & (cell_max >= 0.0)
    cells = np.argwhere(crossing)
    if not len(cells):
        return None, None, None, 0

    block_keys = np.unique(cells // int(block_cells), axis=0)
    if len(block_keys) > max_blocks:
        return None, None, None, len(block_keys)

    shape = np.asarray(coarse_field.shape)
    sample_max = sample_origin + (shape - 1) * coarse_step
    all_vertices, all_faces = [], []
    vertex_offset = 0
    halo = fine_step
    eps = fine_step * 1e-4

    for key in block_keys:
        cell_start = key * block_cells
        cell_stop = np.minimum((key + 1) * block_cells, shape - 1)
        core_min = sample_origin + cell_start * coarse_step
        core_max = sample_origin + cell_stop * coarse_step
        lo = np.maximum(core_min - halo, sample_origin)
        hi = np.minimum(core_max + halo, sample_max)
        axes = [
            np.arange(lo[a], hi[a] + fine_step * 0.5, fine_step)
            for a in range(3)
        ]
        if min(map(len, axes)) < 2:
            continue
        gx, gy, gz = np.meshgrid(*axes, indexing="ij")
        points = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        fine_field = evaluator(points).reshape(gx.shape)
        if not (np.nanmin(fine_field) < 0.0 < np.nanmax(fine_field)):
            continue
        try:
            vertices, faces, _, _ = marching_cubes(
                fine_field, level=0.0, spacing=(fine_step,) * 3,
            )
        except ValueError:
            continue
        vertices += lo
        centroids = vertices[faces].mean(axis=1)
        owned = np.all(centroids >= core_min - eps, axis=1)
        for axis in range(3):
            upper = core_max[axis] + eps if core_max[axis] >= sample_max[axis] - eps \
                else core_max[axis] - eps
            owned &= centroids[:, axis] <= upper if core_max[axis] >= sample_max[axis] - eps \
                else centroids[:, axis] < upper
        faces = faces[owned]
        if not len(faces):
            continue
        used, inverse = np.unique(faces, return_inverse=True)
        vertices = vertices[used]
        faces = inverse.reshape(-1, 3)
        all_vertices.append(vertices)
        all_faces.append(faces + vertex_offset)
        vertex_offset += len(vertices)

    if not all_faces:
        return None, None, None, len(block_keys)

    import trimesh

    mesh = trimesh.Trimesh(
        vertices=np.vstack(all_vertices), faces=np.vstack(all_faces), process=False
    )
    digits = max(0, int(np.ceil(-np.log10(fine_step))) + 4)
    mesh.merge_vertices(digits_vertex=digits)
    mesh.remove_unreferenced_vertices()

    # Убираются лишь компоненты меньше разрешения сетки; реальные раздельные
    # части товара не сводятся к одной крупнейшей компоненте.
    min_component_area = 4.0 * fine_step * fine_step
    if len(mesh.faces) > 1:
        components = trimesh.graph.connected_components(
            mesh.face_adjacency, nodes=np.arange(len(mesh.faces))
        )
        if len(components) > 1:
            face_areas = mesh.area_faces
            keep = np.zeros(len(mesh.faces), dtype=bool)
            for component in components:
                component = np.asarray(component, dtype=np.int64)
                if float(face_areas[component].sum()) >= min_component_area:
                    keep[component] = True
            if np.any(keep) and not np.all(keep):
                mesh.update_faces(keep)
                mesh.remove_unreferenced_vertices()

    return (
        np.asarray(mesh.vertices, dtype=float),
        np.asarray(mesh.faces, dtype=np.int32),
        np.asarray(mesh.vertex_normals, dtype=float),
        len(block_keys),
    )
