"""Оценка габаритов и «круга в сечении» из сенсорной реконструкции.

Использует тот же критерий K=r/R, что и эталон (simcv.geometry), но применяет
его к воксельной реконструкции (visual hull), а не к исходному мешу — это и
есть проверяемый «сенсорный» путь. Результат сравнивается с эталоном.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import trimesh
from shapely.geometry import MultiPolygon

from . import classify, geometry, meshio
from .reconstruct import Reconstruction
from .sensors.base import HeightmapReading
from .topview import TopViewRoundness


# Политика устойчивости сенсорной оценки. Формальный порог K находится только
# в geometry.K_THRESHOLD; эти величины фильтруют шум и артефакты. Они собраны
# в одном месте для настройки на отдельной обучающей и проверочной выборке.
MAX_SECTION_ASPECT = 1.35
MIN_ROUND_SPAN_MM = 15.0
MIN_LASER_ROUND_SPAN_MM = 20.0
MIN_SECTION_AREA_MM2 = 1.0

ARC_MIN_SPAN_DEG = 120.0
ARC_MAX_RMS_RATIO = 0.06
ARC_FULL_TOL = 0.35

# Минимум точек профиля, чтобы вообще пытаться подогнать окружность (Kása fit)
# в _arc_is_round: ниже — подгонка ненадёжна. Подобрано эмпирически.
MIN_ARC_FIT_SAMPLES = 8


@dataclass
class Estimate:
    aabb_dims: np.ndarray
    obb_dims: np.ndarray
    max_K: float
    is_round: bool
    decision: classify.Decision
    axis_runs: list[int] = field(default_factory=list)
    top_view_K: float = 0.0
    top_view_round: bool = False

    def summary(self) -> str:
        sd = self.decision.dims_sorted
        return "\n".join(
            [
                f"AABB (X×Y×Z): {self.aabb_dims[0]:.1f} × {self.aabb_dims[1]:.1f} × "
                f"{self.aabb_dims[2]:.1f} мм",
                f"OBB  (ребра): {self.obb_dims[0]:.1f} × {self.obb_dims[1]:.1f} × "
                f"{self.obb_dims[2]:.1f} мм",
                f"Отсортировано: {sd[0]:.1f} / {sd[1]:.1f} / {sd[2]:.1f} мм",
                f"max K = {self.max_K:.3f}; круг в сечении: {self.is_round}",
                (
                    f"Верхняя камера: K={self.top_view_K:.3f}; "
                    f"круг={self.top_view_round}"
                ),
                f"Категория: {self.decision.category} — {self.decision.zone_desc}",
            ]
        )


@dataclass(frozen=True)
class ProfilerFootprintMeasurement:
    """Нативное метрическое измерение footprint профилометром."""

    dims: np.ndarray
    occupancy: np.ndarray
    rectangle_world: np.ndarray
    contour_local_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=float))
    """Упрощённый выпуклый контур товара, центроид в нуле, без де-ротации.

    Ориентация — «как заспавнен» (см. simcv/tray_planner.py, обоснование в
    docs/tray_activation_algorithm.md, раздел про v2): товар не поворачивается
    на прямом участке ленты до контакта с ковшом, поэтому центрированный,
    но не повёрнутый контур уже согласован с системой отсчёта, в которой
    ``simcv.tray_planner`` отслеживает позу товара.
    """


def _slice_polygon(mask2d: np.ndarray, voxel: float):
    """Вернуть полигон крупнейшего контура и отношение его сторон.

    aspect = длинная/короткая сторона min-area прямоугольника: при aspect>~1.35
    сечение вытянуто и K=r/R заведомо < 0.8 — такие срезы можно не считать
    дорогой вписанной окружностью (быстрый отсев коробчатых срезов).
    """
    from shapely.geometry import Polygon

    m = (mask2d.astype(np.uint8)) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0.0
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 4:
        return None, 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    aspect = (max(w, h) / min(w, h)) if min(w, h) > 1e-6 else 999.0
    pts = c.reshape(-1, 2).astype(float) * voxel
    if len(pts) < 3:
        return None, aspect
    poly = Polygon(pts)
    if not poly.is_valid or poly.area <= 0:
        poly = poly.buffer(0)
    return (poly if (poly and not poly.is_empty) else None), aspect


def _obb_dims(points: np.ndarray) -> np.ndarray:
    if len(points) < 4:
        return points.max(0) - points.min(0) if len(points) else np.zeros(3)
    try:
        _, extents = trimesh.bounds.oriented_bounds(points)
        return np.asarray(extents, float)
    except Exception:
        return points.max(0) - points.min(0)


def dims_from_heightmap(hm: HeightmapReading) -> np.ndarray:
    """Быстрые габариты (AABB) прямо из карты высот, без вокселей.

    X,Y — протяжённость футпринта объекта, Z — максимальная высота. Достаточно
    для проверки габаритов (категория C) и позволяет НЕ строить мелкий воксель,
    когда роундность не нужна.
    """
    H = hm.height
    valid = ~np.isnan(H)
    if not valid.any():
        return np.zeros(3)
    xs, ys = hm.x_coords, hm.y_coords
    xi = np.where(valid.any(axis=0))[0]
    yi = np.where(valid.any(axis=1))[0]
    # После обрезки координаты могут иметь разрывы, например из-за исключённых
    # бортов ленты, поэтому первая разность не всегда равна шагу выборки.
    dx = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.0
    dy = float(np.median(np.diff(ys))) if len(ys) > 1 else 0.0
    x_ext = (xs[xi[-1]] - xs[xi[0]]) + dx
    y_ext = (ys[yi[-1]] - ys[yi[0]]) + dy
    z_ext = float(np.nanmax(H))
    return np.array([x_ext, y_ext, z_ext])


def measure_profiler_footprint(
    hm: HeightmapReading,
) -> ProfilerFootprintMeasurement:
    """Измерить X/Y по нативному контуру профиля, Z — по его высоте.

    Координаты центров отсчётов уже метрические: X задаётся энкодером, Y —
    геометрией лазерной линии. Дополнительного округления или повторной
    дискретизации здесь нет.
    """
    valid = np.isfinite(hm.height)
    if not valid.any():
        return ProfilerFootprintMeasurement(
            dims=np.zeros(3),
            occupancy=np.zeros((0, 0), dtype=np.uint8),
            rectangle_world=np.empty((0, 2), dtype=float),
        )

    mask = valid.astype(np.uint8)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return ProfilerFootprintMeasurement(
            dims=np.zeros(3),
            occupancy=mask,
            rectangle_world=np.empty((0, 2), dtype=float),
        )

    pixel_points = np.vstack([contour.reshape(-1, 2) for contour in contours])
    world_points = np.column_stack((
        hm.x_coords[pixel_points[:, 0]],
        hm.y_coords[pixel_points[:, 1]],
    )).astype(np.float32)

    try:
        contour_world = geometry.convex_hull_2d(
            world_points, max_vertices=16,
        )
        # CHAIN_APPROX_SIMPLE выдаёт неравномерно распределённые вершины.
        # Их арифметическое среднее смещало начало локального контура
        # коробки на десятки миллиметров. Центрируем уже упрощённый полигон
        # по площади: тогда его локальный центроид гарантированно равен нулю.
        centroid = geometry.polygon_centroid_2d(contour_world)
        contour_local_mm = contour_world - centroid
    except Exception:
        # Слишком мало точек или они коллинеарны (QhullError) — контур
        # вырожден, но поле не должно падать: отдаём исходные центрированные
        # точки как есть, вызывающая сторона (tray_planner) работает с любым
        # выпуклым многоугольником, включая вырожденный.
        contour_local_mm = world_points - world_points.mean(axis=0)

    dx = (
        abs(float(np.median(np.diff(hm.x_coords))))
        if len(hm.x_coords) > 1 else 0.0
    )
    dy = (
        abs(float(np.median(np.diff(hm.y_coords))))
        if len(hm.y_coords) > 1 else 0.0
    )
    if len(world_points) >= 3:
        center, (width, length), angle_deg = cv2.minAreaRect(world_points)
        angle = np.deg2rad(float(angle_deg))
        # minAreaRect проходит через центры крайних отсчётов. Добавляем
        # проекцию одной нативной ячейки на обе оси прямоугольника.
        width += abs(np.cos(angle)) * dx + abs(np.sin(angle)) * dy
        length += abs(np.sin(angle)) * dx + abs(np.cos(angle)) * dy
        rectangle_world = cv2.boxPoints(
            (center, (float(width), float(length)), float(angle_deg))
        ).astype(float)
    else:
        spans = np.ptp(world_points, axis=0) if len(world_points) else np.zeros(2)
        width, length = float(spans[0] + dx), float(spans[1] + dy)
        lo = world_points.min(axis=0) - 0.5 * np.array([dx, dy])
        hi = world_points.max(axis=0) + 0.5 * np.array([dx, dy])
        rectangle_world = np.array([
            [lo[0], lo[1]], [hi[0], lo[1]],
            [hi[0], hi[1]], [lo[0], hi[1]],
        ])

    height = float(np.nanmax(hm.height))
    return ProfilerFootprintMeasurement(
        dims=np.array([width, length, height]),
        occupancy=mask,
        rectangle_world=rectangle_world,
        contour_local_mm=contour_local_mm,
    )


def profiler_dims_from_heightmap(hm: HeightmapReading) -> np.ndarray:
    """Вернуть габариты из нативных метрических отсчётов профилометра."""
    return measure_profiler_footprint(hm).dims


def _fit_circle_kasa(x: np.ndarray, y: np.ndarray):
    """Алгебраическая подгонка окружности (Kasa). Возвращает (cx, cy, R, rms)."""
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx = sol[0] / 2.0
    cy = sol[1] / 2.0
    R = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9)))
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - R) ** 2)))
    return cx, cy, R, rms


def _arc_is_round(t: np.ndarray, h: np.ndarray,
                  span_deg: float = ARC_MIN_SPAN_DEG,
                  full_tol: float = ARC_FULL_TOL):
    """Проверяет, что поперечный профиль (t, h) — ПОЛНОЕ круглое сечение.

    Мало подогнать дугу окружности (у короба с округлой крышкой она тоже
    подгоняется) — нужно, чтобы найденная окружность образовывала всё сечение,
    лежащее на ленте: диаметр 2R ≈ ширина сечения ≈ высота сечения, а центр
    сидит на высоте ~R (низ круга у ленты, z=0). Это отделяет тело вращения от
    высокой/широкой призмы со скруглённым верхом.

    Возвращает (is_round, K_arc), K_arc ~ качество подгонки в [0,1].
    """
    if len(t) < MIN_ARC_FIT_SAMPLES:
        return False, 0.0
    ct, ch, R, rms = _fit_circle_kasa(t, h)
    if R < 3.0 or R > 1e4:
        return False, 0.0
    ang = np.arctan2(h - ch, t - ct)
    span = np.degrees(ang.max() - ang.min())
    tspan = float(np.ptp(t))
    hmax = float(h.max())
    quality = max(0.0, 1.0 - rms / R)

    cond_fit = (rms / R < ARC_MAX_RMS_RATIO) and (span >= span_deg)
    cond_full = (
        abs(2 * R - tspan) / R < full_tol      # ширина ≈ диаметр
        and abs(2 * R - hmax) / R < full_tol   # высота ≈ диаметр
        and abs(ch - R) / R < full_tol         # круг сидит на ленте
    )
    is_round = cond_fit and cond_full and quality > geometry.K_THRESHOLD
    return is_round, float(quality)


def heightmap_roundness(
    hm: HeightmapReading, min_span_mm: float = MIN_LASER_ROUND_SPAN_MM,
):
    """Детект тела вращения по дугам поперечных профилей карты высот.

    Ловит лежащие цилиндры/бутылки, чьё круглое сечение visual hull из
    верх+бок не восстанавливает. Круглый профиль должен ПЕРСИСТИТЬ вдоль оси
    вала (полоса >= min_span_mm) — это отсекает случайные гладкие срезы.
    """
    H = hm.height
    xs, ys = hm.x_coords, hm.y_coords
    step_x = (xs[1] - xs[0]) if len(xs) > 1 else 1.0
    step_y = (ys[1] - ys[0]) if len(ys) > 1 else 1.0
    best_round = False
    best_K = 0.0

    for along_x in (True, False):
        n = H.shape[1] if along_x else H.shape[0]
        coord = ys if along_x else xs
        step = step_x if along_x else step_y  # шаг ВДОЛЬ оси вала
        rounds = np.zeros(n, dtype=bool)
        for i in range(n):
            prof = H[:, i] if along_x else H[i, :]
            m = ~np.isnan(prof)
            if m.sum() < MIN_ARC_FIT_SAMPLES:
                continue
            r, K = _arc_is_round(coord[m], prof[m])
            rounds[i] = r
            if r and K > best_K:
                best_K = K
        run = _longest_run(rounds)
        if run * step >= min_span_mm:
            best_round = True
    return best_round, best_K


def surface_mesh_roundness(recon: Reconstruction,
                           min_span_mm: float = MIN_ROUND_SPAN_MM,
                           max_slices_per_axis: int = 40):
    """Вычислить K по поверхности между узлами сетки в главных осях OBB.

    Воксельная сетка привязана к мировым XYZ, но объект может лежать под
    произвольным углом. Сечения по мировым осям тогда становятся косыми и
    искусственно уменьшают K/длину устойчивой полосы. Поэтому уточняющий
    surface-анализ использует тот же принцип OBB-осей, что и ground truth.
    """
    if (recon.surface_points is None or recon.surface_faces is None
            or not len(recon.surface_faces)):
        return False, 0.0, []
    mesh = trimesh.Trimesh(vertices=recon.surface_points,
                           faces=recon.surface_faces, process=False)
    try:
        center, axes, extents = meshio.obb_frame(mesh)
    except Exception:
        lo, hi = mesh.bounds
        center = 0.5 * (lo + hi)
        axes = np.eye(3)
        extents = hi - lo
    best_K = 0.0
    is_round = False
    spans = [0, 0, 0]
    # Для тела вращения круглое сечение обычно перпендикулярно длинной оси.
    # Такой порядок даёт ранний выход на цилиндрах/бутылках и не меняет
    # семантику — при неуспехе всё равно проверяются все три оси.
    axis_order = np.argsort(extents)[::-1]
    for axis in axis_order:
        axis = int(axis)
        extent = extents[axis]
        if extent <= 0:
            continue
        n_slices = min(max_slices_per_axis, max(3, int(extent / recon.voxel)))
        margin = min(2.0 * recon.voxel, 0.05 * extent)
        heights = np.linspace(-0.5 * extent + margin,
                              0.5 * extent - margin, n_slices)
        normal = axes[:, axis]
        try:
            sections = mesh.section_multiplane(center, normal, heights)
        except Exception:
            sections = [None] * len(heights)
        Ks = np.zeros(len(heights))
        for i, sec in enumerate(sections):
            if sec is None:
                continue
            try:
                polys = sec.polygons_full
            except Exception:
                continue
            if not polys:
                continue
            geom = polys[0] if len(polys) == 1 else MultiPolygon(list(polys))
            circ = geometry.section_max_circularity(
                geom, min_area=MIN_SECTION_AREA_MM2
            )
            if circ is not None:
                Ks[i] = circ.K
                best_K = max(best_K, circ.K)
        step = abs(heights[1] - heights[0]) if len(heights) > 1 else 0.0
        run = _longest_run(Ks > geometry.K_THRESHOLD)
        span = run * step
        spans[axis] = int(round(span))
        if span >= min_span_mm:
            is_round = True
            # Для классификации достаточно одного устойчивого круглого участка.
            return True, float(best_K), spans
    return is_round, float(best_K), spans


def estimate(
    recon: Reconstruction,
    heightmap: HeightmapReading | None = None,
    do_roundness: bool = True,
    min_area: float = MIN_SECTION_AREA_MM2,
    max_slices_per_axis: int = 40,
    top_view: TopViewRoundness | None = None,
) -> Estimate:
    occ = recon.occ
    voxel = recon.voxel
    pts = recon.points

    # Габариты — из карты высот (всегда 2 мм, не зависят от разрешения вокселя,
    # погрешность в пределах ~1 см даже когда воксель крупный для скорости).
    if heightmap is not None:
        aabb = dims_from_heightmap(heightmap)
    else:
        aabb = pts.max(0) - pts.min(0) if len(pts) else np.zeros(3)
    surface_pts = recon.surface_points
    obb_points = surface_pts if surface_pts is not None and len(surface_pts) else pts
    obb = _obb_dims(obb_points)

    # Категория должна быть инвариантна к позе на ленте, поэтому решение по
    # размерам принимается по OBB. AABB карты высот остаётся проекционной
    # диагностикой и используется только для выбора грубого шага.
    obb_size_ok, _ = classify.size_fits(obb)
    if not do_roundness or not obb_size_ok:
        decision = classify.classify(obb, 0.0)
        return Estimate(aabb_dims=aabb, obb_dims=obb, max_K=0.0,
                        is_round=False, decision=decision, axis_runs=[],
                        top_view_K=(top_view.K if top_view else 0.0),
                        top_view_round=(top_view.is_round if top_view else False))

    # «Круг в сечении» — r/R полного сечения визуальной оболочки.
    # Это корректная метрика (в отличие от подгонки только верхней дуги, которая
    # ложно срабатывает на коробах с округлой крышкой). Персистентность считаем
    # в миллиметрах: круглые срезы должны идти полосой >= min_span_mm вдоль оси.
    min_span_mm = MIN_ROUND_SPAN_MM
    max_K = 0.0
    is_round = False
    axis_runs: list[int] = []
    for axis in range(3):
        n = occ.shape[axis]
        step = max(1, int(np.ceil(n / max_slices_per_axis)))
        idxs = list(range(0, n, step))
        Ks = np.zeros(len(idxs))
        for j, i in enumerate(idxs):
            sl = np.take(occ, i, axis=axis)
            poly, aspect = _slice_polygon(sl, voxel)
            if poly is None or aspect > MAX_SECTION_ASPECT:
                continue
            circ = geometry.section_max_circularity(poly, min_area=min_area)
            if circ is not None:
                Ks[j] = circ.K
                max_K = max(max_K, circ.K)
        run = _longest_run(Ks > geometry.K_THRESHOLD)
        span_mm = run * step * voxel
        axis_runs.append(int(round(span_mm)))
        if span_mm >= min_span_mm:
            is_round = True

    # Дополнительно: тела вращения (лежащие цилиндры/бутылки), чьё круглое
    # сечение визуальной оболочки из «верх+бок» не восстанавливает — по дугам профилей
    # лазера с проверкой «полного сечения на ленте» (см. _arc_is_round).
    if heightmap is not None and not is_round:
        hm_round, hm_K = heightmap_roundness(heightmap)
        if hm_round:
            is_round = True
            max_K = max(max_K, hm_K)

    # Верхняя камера даёт независимое классическое 2D-свидетельство. Оно
    # только подтверждает круг при строгом согласии нескольких контурных
    # признаков; отрицательный результат не отменяет 3D- или laser evidence.
    if top_view is not None and top_view.is_round:
        is_round = True
        max_K = max(max_K, top_view.K)

    # Поверхность режется в собственных осях OBB и потому инвариантна к
    # поворотам товара. Проверяем любой отрицательный результат допустимого
    # размера: прежний отсев в мировых осях терял повёрнутые диски и тела
    # вращения ещё до анализа OBB.
    if not is_round:
        surf_round, surf_K, surf_spans = surface_mesh_roundness(
            recon, min_span_mm=min_span_mm,
            max_slices_per_axis=max_slices_per_axis,
        )
        if surf_round:
            is_round = True
            max_K = max(max_K, surf_K)
            axis_runs = [max(a, b) for a, b in zip(axis_runs, surf_spans)]

    effective_K = max_K if is_round else min(max_K, geometry.K_THRESHOLD)
    decision = classify.classify(obb, effective_K)
    return Estimate(
        aabb_dims=aabb,
        obb_dims=obb,
        max_K=float(max_K),
        is_round=is_round,
        decision=decision,
        axis_runs=axis_runs,
        top_view_K=(top_view.K if top_view else 0.0),
        top_view_round=(top_view.is_round if top_view else False),
    )


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best
