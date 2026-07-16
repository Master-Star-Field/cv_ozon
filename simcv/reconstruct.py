"""Реконструкция объёма объекта из показаний датчиков (visual hull).

Слияние:
  * силуэты камер  -> space carving (боковая огибающая),
  * карта высот лазера -> ограничение сверху (точная верхняя поверхность).

Результат — воксельная заполненность + облако точек «оценённого» объекта,
которое показывается во втором окне и используется для оценки габаритов/формы.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .reconstruction import (
    adaptive_marching_cubes,
    aggregate_camera_fields,
    sample_camera_evidence,
    sample_sensor_field,
)
from .sensors.base import HeightmapReading, Reading, SilhouetteReading


# Семантика evidence grid. Камера внутри силуэта не измеряет глубину, поэтому
# внутренность visual hull является UNKNOWN, а не непосредственно OCCUPIED.
FREE = np.uint8(0)
UNKNOWN = np.uint8(1)
OCCUPIED = np.uint8(2)


@dataclass
class Reconstruction:
    origin: np.ndarray          # (3,) мировые координаты угла сетки (min)
    voxel: float                # размер вокселя, мм
    occ: np.ndarray             # (nx, ny, nz) bool заполненность
    points: np.ndarray          # (M, 3) центры занятых вокселей (мир)
    surface_points: np.ndarray | None = None   # (S,3) вершины Marching Cubes
    surface_normals: np.ndarray | None = None  # (S,3) нормали поверхности
    surface_faces: np.ndarray | None = None    # (F,3) треугольники поверхности
    surface_confidence: np.ndarray | None = None  # (S,) уверенность [0,1]
    surface_uncertainty_mm: np.ndarray | None = None  # (S,) ожидаемая ошибка, мм
    surface_source: np.ndarray | None = None      # 0 envelope, 1 camera, 2 laser, 3 both
    measured_points: np.ndarray | None = None     # прямые XYZ-точки лазера
    field: np.ndarray | None = None             # signed fusion field
    log_odds: np.ndarray | None = None          # silhouette occupancy evidence
    camera_support: np.ndarray | None = None    # число камер, не противоречащих voxel
    camera_boundary_support: np.ndarray | None = None  # близость к границе силуэта
    free_evidence: np.ndarray | None = None     # число камер, доказавших free
    laser_support: np.ndarray | None = None     # voxel в узкой полосе laser surface
    state: np.ndarray | None = None             # FREE / UNKNOWN / OCCUPIED
    uncertainty_mm: np.ndarray | None = None    # metric uncertainty coarse field
    camera_fusion_mode: str = "strict"
    camera_consensus_vetoes: int = 1
    calibration_uncertainty_mm: float = 0.5
    camera_outlier_sigma: float = 3.0
    adaptive_step: float | None = None           # fine surface step, мм
    adaptive_blocks: int = 0                     # число уточнённых sparse-блоков
    refinement_status: str = "not_requested"    # applied / skipped_* / failed

    @property
    def dims(self) -> np.ndarray:
        if len(self.points) == 0:
            return np.zeros(3)
        return self.points.max(0) - self.points.min(0)


def _split(readings: list[Reading]):
    sils = [r for r in readings if isinstance(r, SilhouetteReading)]
    hms = [r for r in readings if isinstance(r, HeightmapReading)]
    return sils, hms


def _signed_silhouettes(
    silhouettes: list[SilhouetteReading],
) -> list[tuple[SilhouetteReading, np.ndarray, np.ndarray, np.ndarray]]:
    """Преобразовать soft/binary маски камер в signed pixel fields."""
    import cv2

    result = []
    for reading in silhouettes:
        if reading.foreground_probability is not None:
            probability = np.clip(
                np.asarray(reading.foreground_probability, np.float32),
                1e-6, 1.0 - 1e-6,
            )
            if probability.shape != reading.mask.shape:
                raise ValueError(
                    f"Probability shape {probability.shape} != mask "
                    f"{reading.mask.shape} для {reading.name}"
                )
            sdf = float(reading.boundary_sigma_px) * np.log(
                probability / (1.0 - probability)
            )
        else:
            mask = reading.mask.astype(np.uint8)
            inside = cv2.distanceTransform(
                mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            outside = cv2.distanceTransform(
                1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            sdf = inside - outside
        grad_v, grad_u = np.gradient(sdf.astype(np.float32))
        result.append((
            reading, sdf.astype(np.float32), grad_u.astype(np.float32),
            grad_v.astype(np.float32),
        ))
    return result


def _update_surface_metadata(recon: Reconstruction) -> None:
    """Привязать вершины поверхности к evidence грубой сетки."""
    points = recon.surface_points
    if points is None or not len(points) or recon.field is None:
        recon.surface_confidence = np.zeros(0, dtype=float)
        recon.surface_uncertainty_mm = np.zeros(0, dtype=float)
        recon.surface_source = np.zeros(0, dtype=np.uint8)
        return
    local = (points - recon.origin - recon.voxel * 0.5) / recon.voxel
    indices = np.clip(
        np.round(local).astype(int), 0, np.asarray(recon.field.shape) - 1
    )
    boundary_hits = recon.camera_boundary_support[
        indices[:, 0], indices[:, 1], indices[:, 2]
    ]
    laser_hits = recon.laser_support[
        indices[:, 0], indices[:, 1], indices[:, 2]
    ].astype(float)
    uncertainty = recon.uncertainty_mm[
        indices[:, 0], indices[:, 1], indices[:, 2]
    ].astype(float)
    uncertainty = np.where(np.isfinite(uncertainty), uncertainty, recon.voxel * 4)
    camera_confidence = np.clip(boundary_hits.astype(float) / 2.0, 0.0, 1.0)
    evidence_confidence = np.clip(
        0.65 * camera_confidence + 0.35 * laser_hits, 0.0, 1.0
    )
    metric_confidence = np.exp(-uncertainty / max(recon.voxel, 1e-6))
    recon.surface_confidence = np.clip(
        evidence_confidence * metric_confidence, 0.0, 1.0
    )
    recon.surface_uncertainty_mm = uncertainty
    recon.surface_source = (
        (boundary_hits > 0).astype(np.uint8)
        + 2 * (laser_hits > 0).astype(np.uint8)
    )


def visual_hull(
    readings: list[Reading], voxel: float = 2.0, margin: float = 10.0,
    taubin_iterations: int = 25, taubin_pass_band: float = 0.10,
    silhouette_tolerance_px: float = 0.75,
    adaptive_step: float | None = None,
    adaptive_block_cells: int = 8,
    adaptive_max_blocks: int = 2500,
    camera_fusion_mode: str = "strict",
    camera_consensus_vetoes: int = 1,
    calibration_uncertainty_mm: float = 0.5,
    camera_outlier_sigma: float = 3.0,
) -> Reconstruction:
    sils, hms = _split(readings)
    if not hms:
        raise ValueError("Нужна хотя бы одна карта высот (лазер) для габаритов XY/Z")
    hm = hms[0]

    # Границы объёма: XY — из футпринта лазера, Z — от ленты до макс. высоты.
    H = hm.height
    valid = ~np.isnan(H)
    if not valid.any():
        raise ValueError("Пустая карта высот")
    xs, ys = hm.x_coords, hm.y_coords
    xi = np.where(valid.any(axis=0))[0]
    yi = np.where(valid.any(axis=1))[0]
    x0, x1 = xs[xi[0]] - margin, xs[xi[-1]] + margin
    y0, y1 = ys[yi[0]] - margin, ys[yi[-1]] + margin
    z0, z1 = 0.0, float(np.nanmax(H)) + margin

    gx = np.arange(x0, x1 + voxel, voxel)
    gy = np.arange(y0, y1 + voxel, voxel)
    gz = np.arange(z0, z1 + voxel, voxel)
    nx, ny, nz = len(gx), len(gy), len(gz)

    # интерполятор высоты (nan вне объекта)
    interp = RegularGridInterpolator(
        (ys, xs), H, bounds_error=False, fill_value=np.nan
    )
    GY, GX = np.meshgrid(gy, gx, indexing="ij")           # (ny, nx)
    Htop = interp(np.stack([GY.ravel(), GX.ravel()], axis=1)).reshape(ny, nx)
    footprint = ~np.isnan(Htop)                            # (ny, nx)
    Htop_f = np.where(footprint, Htop, -np.inf)

    # Единственные непосредственно измеренные XYZ-точки текущего набора
    # датчиков — верхняя поверхность лазера. Силуэты задают луч/касательную,
    # но не depth, поэтому в measured_points они не добавляются.
    MY, MX = np.meshgrid(ys, xs, indexing="ij")
    measured_points = np.column_stack((MX[valid], MY[valid], H[valid]))

    # extrusion под верхней поверхностью: occ[x,y,z] = z <= Htop(x,y)
    occ = np.zeros((nx, ny, nz), dtype=bool)
    Z3 = gz[None, None, :]
    top = Htop_f.T[:, :, None]                             # (nx, ny, 1)
    fp = footprint.T[:, :, None]                           # (nx, ny, 1)
    occ = fp & (Z3 <= top + voxel)

    # Signed-distance поля силуэтов: положительно внутри, отрицательно снаружи.
    # В отличие от бинарного carving они сохраняют расстояние до границы и
    # позволяют Marching Cubes найти поверхность между центрами вокселей.
    signed_sils = _signed_silhouettes(sils)

    # space carving силуэтами камер — только по УЖЕ занятым вокселям (экономия
    # памяти и времени: проецируем не всю сетку, а лишь кандидатов из extrusion).
    if sils:
        idx = np.argwhere(occ)  # (M, 3) индексы i,j,k занятых вокселей
        if len(idx):
            centers = np.stack(
                [gx[idx[:, 0]], gy[idx[:, 1]], gz[idx[:, 2]]], axis=1
            ).astype(np.float32)
            centers += voxel * 0.5
            keep = np.ones(len(centers), dtype=bool)
            values, metric_per_px, camera_uncertainties, in_view = (
                sample_camera_evidence(
                    centers, signed_sils,
                    calibration_uncertainty_mm=calibration_uncertainty_mm,
                )
            )
            fusion, camera_uncertainty = aggregate_camera_fields(
                values, camera_uncertainties, camera_fusion_mode,
                camera_consensus_vetoes, outlier_sigma=camera_outlier_sigma,
            )
            tolerance_mm = metric_per_px * float(silhouette_tolerance_px)
            contradicted = in_view & (values < -tolerance_mm)
            supported = in_view & (values >= 0.0)
            free = contradicted.sum(axis=0).astype(np.uint8)
            support = supported.sum(axis=0).astype(np.uint8)
            boundary_support = (
                in_view & (np.abs(values) <= voxel)
            ).sum(axis=0).astype(np.uint8)
            required_vetoes = (
                1 if camera_fusion_mode == "strict"
                else max(1, int(camera_consensus_vetoes))
            )
            keep &= free < required_vetoes

            laser_margin = (top - Z3).astype(np.float32)
            ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
            laser_near = np.abs(laser_margin[ii, jj, kk]) <= voxel

            # Evidence semantics:
            #   FREE     — strict: один camera veto; robust: согласованный veto;
            #   OCCUPIED — непосредственно наблюдаемая полоса лазера или
            #              касательная граница хотя бы одного силуэта;
            #   UNKNOWN  — допустимая внутренность visual hull без depth.
            state_grid = np.full(occ.shape, FREE, dtype=np.uint8)
            candidate_state = np.full(len(idx), FREE, dtype=np.uint8)
            candidate_state[keep] = UNKNOWN
            observed = keep & (laser_near | (boundary_support > 0))
            candidate_state[observed] = OCCUPIED
            state_grid[ii, jj, kk] = candidate_state

            # Для совместимости occ остаётся консервативной заполненной
            # гипотезой visual hull: UNKNOWN включается, но теперь не теряется
            # его отличие от непосредственно наблюдаемой поверхности.
            occ = state_grid != FREE

            field = np.full(occ.shape, -voxel, dtype=np.float32)
            candidate_field = np.minimum(fusion, laser_margin[ii, jj, kk])
            field[idx[:, 0], idx[:, 1], idx[:, 2]] = candidate_field
            uncertainty_grid = np.full(occ.shape, np.inf, dtype=np.float32)
            laser_uncertainty = max(float(hm.uncertainty_mm), 1e-3)
            candidate_uncertainty = np.where(
                laser_margin[ii, jj, kk] <= fusion,
                laser_uncertainty,
                camera_uncertainty,
            )
            uncertainty_grid[ii, jj, kk] = candidate_uncertainty
            log_odds_grid = np.zeros(occ.shape, dtype=np.float32)
            camera_support_grid = np.zeros(occ.shape, dtype=np.uint8)
            camera_boundary_grid = np.zeros(occ.shape, dtype=np.uint8)
            free_evidence_grid = np.zeros(occ.shape, dtype=np.uint8)
            laser_support_grid = np.zeros(occ.shape, dtype=bool)
            # Inside силуэта не является occupied evidence. Положительный
            # log-odds появляется только у измеренной поверхности.
            logodds = (-4.0 * free + boundary_support + 2.0 * laser_near)
            log_odds_grid[ii, jj, kk] = np.clip(logodds, -10.0, 10.0)
            camera_support_grid[ii, jj, kk] = support
            camera_boundary_grid[ii, jj, kk] = boundary_support
            free_evidence_grid[ii, jj, kk] = free
            laser_support_grid[ii, jj, kk] = laser_near
        else:
            field = np.where(occ, voxel, -voxel).astype(np.float32)
            log_odds_grid = np.zeros(occ.shape, dtype=np.float32)
            camera_support_grid = np.zeros(occ.shape, dtype=np.uint8)
            camera_boundary_grid = np.zeros(occ.shape, dtype=np.uint8)
            free_evidence_grid = np.zeros(occ.shape, dtype=np.uint8)
            laser_support_grid = np.zeros(occ.shape, dtype=bool)
            state_grid = np.where(occ, UNKNOWN, FREE).astype(np.uint8)
            uncertainty_grid = np.full(occ.shape, np.inf, dtype=np.float32)
    else:
        field = np.minimum(top - Z3, np.where(fp, voxel, -voxel)).astype(np.float32)
        log_odds_grid = np.zeros(occ.shape, dtype=np.float32)
        camera_support_grid = np.zeros(occ.shape, dtype=np.uint8)
        camera_boundary_grid = np.zeros(occ.shape, dtype=np.uint8)
        free_evidence_grid = np.zeros(occ.shape, dtype=np.uint8)
        laser_support_grid = np.abs(top - Z3) <= voxel
        state_grid = np.where(occ, UNKNOWN, FREE).astype(np.uint8)
        state_grid[laser_support_grid & occ] = OCCUPIED
        uncertainty_grid = np.full(occ.shape, np.inf, dtype=np.float32)
        uncertainty_grid[laser_support_grid] = max(float(hm.uncertainty_mm), 1e-3)

    ci, cj, ck = np.where(occ)
    pts = np.stack(
        [gx[ci], gy[cj], gz[ck]], axis=1
    ) + voxel * 0.5 if len(ci) else np.zeros((0, 3))

    surface_points = np.zeros((0, 3), dtype=float)
    surface_normals = np.zeros((0, 3), dtype=float)
    surface_faces = np.zeros((0, 3), dtype=np.int32)
    surface_confidence = np.zeros(0, dtype=float)
    surface_uncertainty_mm = np.zeros(0, dtype=float)
    surface_source = np.zeros(0, dtype=np.uint8)
    adaptive_blocks = 0
    refinement_status = "not_requested"
    try:
        from skimage.measure import marching_cubes
        if np.nanmin(field) < 0.0 < np.nanmax(field):
            verts, faces, normals, _ = marching_cubes(
                field, level=0.0, spacing=(voxel, voxel, voxel)
            )
            surface_points = verts + np.array([x0, y0, z0]) + voxel * 0.5
            surface_normals = normals
            surface_faces = faces.astype(np.int32)
            if adaptive_step is not None and 0.0 < adaptive_step < voxel:
                evaluator = lambda query: sample_sensor_field(
                    query, signed_sils, interp, outside_value=voxel,
                    camera_fusion_mode=camera_fusion_mode,
                    camera_consensus_vetoes=camera_consensus_vetoes,
                    calibration_uncertainty_mm=calibration_uncertainty_mm,
                    camera_outlier_sigma=camera_outlier_sigma,
                )
                refined = adaptive_marching_cubes(
                    field,
                    np.array([x0, y0, z0], dtype=float) + voxel * 0.5,
                    coarse_step=voxel,
                    fine_step=float(adaptive_step),
                    block_cells=adaptive_block_cells,
                    evaluator=evaluator,
                    max_blocks=adaptive_max_blocks,
                )
                refined_points, refined_faces, refined_normals, adaptive_blocks = refined
                if refined_points is not None and len(refined_faces):
                    surface_points = refined_points
                    surface_faces = refined_faces
                    surface_normals = refined_normals
                    refinement_status = "applied"
                elif adaptive_blocks > adaptive_max_blocks:
                    refinement_status = "skipped_block_budget"
                else:
                    refinement_status = "failed"
            if taubin_iterations > 0 and len(surface_faces):
                import pyvista as pv
                pv_faces = np.hstack([
                    np.full((len(surface_faces), 1), 3, dtype=np.int64),
                    surface_faces,
                ]).ravel()
                raw = pv.PolyData(surface_points, pv_faces).clean()
                smooth = raw.smooth_taubin(
                    n_iter=taubin_iterations,
                    pass_band=taubin_pass_band,
                    feature_smoothing=False,
                    boundary_smoothing=False,
                    non_manifold_smoothing=False,
                    normalize_coordinates=True,
                )
                smooth.compute_normals(
                    point_normals=True, cell_normals=False,
                    auto_orient_normals=True, consistent_normals=True,
                    inplace=True,
                )
                surface_points = np.asarray(smooth.points, dtype=float)
                surface_faces = np.asarray(smooth.regular_faces, dtype=np.int32)
                surface_normals = np.asarray(smooth.point_data["Normals"], dtype=float)
    except (ImportError, ValueError):
        pass

    result = Reconstruction(
        origin=np.array([x0, y0, z0]), voxel=voxel, occ=occ, points=pts,
        surface_points=surface_points, surface_normals=surface_normals,
        surface_faces=surface_faces,
        surface_confidence=surface_confidence, surface_source=surface_source,
        surface_uncertainty_mm=surface_uncertainty_mm,
        measured_points=measured_points, field=field,
        log_odds=log_odds_grid, camera_support=camera_support_grid,
        camera_boundary_support=camera_boundary_grid,
        free_evidence=free_evidence_grid, laser_support=laser_support_grid,
        state=state_grid,
        uncertainty_mm=uncertainty_grid,
        camera_fusion_mode=camera_fusion_mode,
        camera_consensus_vetoes=int(camera_consensus_vetoes),
        calibration_uncertainty_mm=float(calibration_uncertainty_mm),
        camera_outlier_sigma=float(camera_outlier_sigma),
        adaptive_step=(float(adaptive_step) if adaptive_step else None),
        adaptive_blocks=adaptive_blocks,
        refinement_status=refinement_status,
    )
    _update_surface_metadata(result)
    return result


def refine_surface(
    recon: Reconstruction,
    readings: list[Reading],
    step: float = 1.0,
    block_cells: int = 8,
    max_blocks: int = 2500,
) -> Reconstruction:
    """Локально уточнить поверхность, повторно используя coarse-реконструкцию.

    Объём, evidence и облако центров вокселей не строятся заново. Меняются
    только surface mesh, нормали и их metadata.
    """
    if recon.field is None or not (0.0 < step < recon.voxel):
        return recon
    silhouettes, heightmaps = _split(readings)
    if not heightmaps:
        raise ValueError("Для уточнения требуется карта высот")
    heightmap = heightmaps[0]
    interpolator = RegularGridInterpolator(
        (heightmap.y_coords, heightmap.x_coords),
        heightmap.height,
        bounds_error=False,
        fill_value=np.nan,
    )
    signed = _signed_silhouettes(silhouettes)
    evaluator = lambda points: sample_sensor_field(
        points, signed, interpolator, outside_value=recon.voxel,
        camera_fusion_mode=recon.camera_fusion_mode,
        camera_consensus_vetoes=recon.camera_consensus_vetoes,
        calibration_uncertainty_mm=recon.calibration_uncertainty_mm,
        camera_outlier_sigma=recon.camera_outlier_sigma,
    )
    points, faces, normals, blocks = adaptive_marching_cubes(
        recon.field,
        recon.origin + recon.voxel * 0.5,
        coarse_step=recon.voxel,
        fine_step=float(step),
        block_cells=block_cells,
        evaluator=evaluator,
        max_blocks=max_blocks,
    )
    recon.adaptive_step = float(step)
    recon.adaptive_blocks = blocks
    if points is not None and faces is not None and len(faces):
        recon.surface_points = points
        recon.surface_faces = faces
        recon.surface_normals = normals
        recon.refinement_status = "applied"
        _update_surface_metadata(recon)
    elif blocks > max_blocks:
        recon.refinement_status = "skipped_block_budget"
    else:
        recon.refinement_status = "failed"
    return recon
