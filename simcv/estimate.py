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

from . import classify, geometry
from .reconstruct import Reconstruction
from .sensors.base import HeightmapReading


@dataclass
class Estimate:
    aabb_dims: np.ndarray
    obb_dims: np.ndarray
    max_K: float
    is_round: bool
    decision: classify.Decision
    axis_runs: list[int] = field(default_factory=list)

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
                f"Категория: {self.decision.category} — {self.decision.zone_desc}",
            ]
        )


def _slice_polygon(mask2d: np.ndarray, voxel: float):
    """Крупнейший контур бинарного среза -> (shapely Polygon в мм, aspect).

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
    dx = (xs[1] - xs[0]) if len(xs) > 1 else 0.0
    dy = (ys[1] - ys[0]) if len(ys) > 1 else 0.0
    x_ext = (xs[xi[-1]] - xs[xi[0]]) + dx
    y_ext = (ys[yi[-1]] - ys[yi[0]]) + dy
    z_ext = float(np.nanmax(H))
    return np.array([x_ext, y_ext, z_ext])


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


def _arc_is_round(t: np.ndarray, h: np.ndarray, span_deg: float = 120.0,
                  full_tol: float = 0.35):
    """Проверяет, что поперечный профиль (t, h) — ПОЛНОЕ круглое сечение.

    Мало подогнать дугу окружности (у короба с округлой крышкой она тоже
    подгоняется) — нужно, чтобы найденная окружность образовывала всё сечение,
    лежащее на ленте: диаметр 2R ≈ ширина сечения ≈ высота сечения, а центр
    сидит на высоте ~R (низ круга у ленты, z=0). Это отделяет тело вращения от
    высокой/широкой призмы со скруглённым верхом.

    Возвращает (is_round, K_arc), K_arc ~ качество подгонки в [0,1].
    """
    if len(t) < 8:
        return False, 0.0
    ct, ch, R, rms = _fit_circle_kasa(t, h)
    if R < 3.0 or R > 1e4:
        return False, 0.0
    ang = np.arctan2(h - ch, t - ct)
    span = np.degrees(ang.max() - ang.min())
    tspan = float(np.ptp(t))
    hmax = float(h.max())
    quality = max(0.0, 1.0 - rms / R)

    cond_fit = (rms / R < 0.06) and (span >= span_deg)
    cond_full = (
        abs(2 * R - tspan) / R < full_tol      # ширина ≈ диаметр
        and abs(2 * R - hmax) / R < full_tol   # высота ≈ диаметр
        and abs(ch - R) / R < full_tol         # круг сидит на ленте
    )
    is_round = cond_fit and cond_full and quality > geometry.K_THRESHOLD
    return is_round, float(quality)


def heightmap_roundness(hm: HeightmapReading, min_span_mm: float = 20.0):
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
            if m.sum() < 8:
                continue
            r, K = _arc_is_round(coord[m], prof[m])
            rounds[i] = r
            if r and K > best_K:
                best_K = K
        run = _longest_run(rounds)
        if run * step >= min_span_mm:
            best_round = True
    return best_round, best_K


def estimate(
    recon: Reconstruction,
    heightmap: HeightmapReading | None = None,
    do_roundness: bool = True,
    min_area: float = 25.0,
    max_slices_per_axis: int = 40,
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
    obb = _obb_dims(pts)

    # Короткое замыкание: если по габаритам уже C — форма не важна (приоритет
    # габаритов), дорогой анализ сечений пропускаем.
    if not do_roundness:
        decision = classify.classify(aabb, 0.0)
        return Estimate(aabb_dims=aabb, obb_dims=obb, max_K=0.0,
                        is_round=False, decision=decision, axis_runs=[])

    # «Круг в сечении» — r/R полного сечения карбированного объёма (visual hull).
    # Это корректная метрика (в отличие от подгонки только верхней дуги, которая
    # ложно срабатывает на коробах с округлой крышкой). Персистентность считаем
    # в миллиметрах: круглые срезы должны идти полосой >= min_span_mm вдоль оси.
    min_span_mm = 15.0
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
            if poly is None or aspect > 1.35:  # вытянутые срезы заведомо K<0.8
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
    # сечение visual hull из «верх+бок» не восстанавливает — по дугам профилей
    # лазера с проверкой «полного сечения на ленте» (см. _arc_is_round).
    if heightmap is not None:
        hm_round, hm_K = heightmap_roundness(heightmap)
        if hm_round:
            is_round = True
            max_K = max(max_K, hm_K)

    effective_K = max_K if is_round else min(max_K, geometry.K_THRESHOLD)
    decision = classify.classify(aabb, effective_K)
    return Estimate(
        aabb_dims=aabb,
        obb_dims=obb,
        max_K=float(max_K),
        is_round=is_round,
        decision=decision,
        axis_runs=axis_runs,
    )


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best
