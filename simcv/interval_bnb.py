"""Метод ветвей и границ по интервалам нормализованных сечений.

Маски всех сечений приводятся к R=1 и общей сетке. Для узла дерева inradius
пересечения даёт нижнюю границу для каждого листа, inradius объединения —
верхнюю. Пиксельная диагональ учитывается консервативно около порога.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon

from .geometry import K_THRESHOLD, circularity_of_polygon, min_enclosing_circle


@dataclass
class IntervalSearchResult:
    passed: np.ndarray
    values: np.ndarray
    exact_leaves: int
    accepted_intervals: int
    rejected_intervals: int


def _normalized_mask(poly: Polygon, size: int, extent: float) -> np.ndarray | None:
    ext = np.asarray(poly.exterior.coords, dtype=float)
    center, radius = min_enclosing_circle(ext)
    if radius <= 1e-9:
        return None
    pts = (ext - np.asarray(center)) / radius

    # Канонизация главной оси; для почти круглых фигур поворот несущественен.
    centered = pts[:-1] - pts[:-1].mean(axis=0)
    cov = centered.T @ centered
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, int(np.argmax(vals))]
    angle = np.arctan2(axis[1], axis[0])
    ca, sa = np.cos(-angle), np.sin(-angle)
    rot = np.array([[ca, -sa], [sa, ca]])
    pts = pts @ rot.T

    scale = (size - 1) / (2.0 * extent)
    pix = np.empty_like(pts)
    pix[:, 0] = (pts[:, 0] + extent) * scale
    pix[:, 1] = (pts[:, 1] + extent) * scale
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [np.round(pix).astype(np.int32)], 1)
    return mask


def _inradius(mask: np.ndarray, pixel: float) -> float:
    if not mask.any():
        return 0.0
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float(dist.max()) * pixel


def search_intervals(
    polygons: list[Polygon | None], threshold: float = K_THRESHOLD,
    size: int = 256, extent: float = 1.08,
) -> IntervalSearchResult:
    """Классифицирует последовательность сечений без проверки каждого листа.

    None и сложные сечения должны передаваться как None: они вычисляются как
    пустые листья вызывающей стороной либо отдельно существующим алгоритмом.
    """
    n = len(polygons)
    masks = [_normalized_mask(p, size, extent) if p is not None else None
             for p in polygons]
    passed = np.zeros(n, dtype=bool)
    values = np.zeros(n, dtype=float)
    pixel = 2.0 * extent / (size - 1)
    error = np.sqrt(2.0) * pixel
    exact = accepted = rejected = 0

    def visit(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        nonlocal exact, accepted, rejected
        valid = [masks[i] for i in range(lo, hi) if masks[i] is not None]
        if not valid:
            empty = np.zeros((size, size), np.uint8)
            return empty, empty
        union = np.bitwise_or.reduce(valid)
        inter = np.bitwise_and.reduce(valid)
        upper = min(_inradius(union, pixel) + error, 1.0)
        if upper <= threshold:
            values[lo:hi] = upper
            rejected += 1
            return union, inter
        lower = max(_inradius(inter, pixel) - error, 0.0)
        if lower > threshold:
            passed[lo:hi] = True
            values[lo:hi] = lower
            accepted += 1
            return union, inter
        if hi - lo == 1:
            if polygons[lo] is not None:
                c = circularity_of_polygon(polygons[lo])
                values[lo], passed[lo] = c.K, c.is_round
                exact += 1
            return union, inter
        mid = (lo + hi) // 2
        visit(lo, mid)
        visit(mid, hi)
        return union, inter

    if n:
        visit(0, n)
    return IntervalSearchResult(passed, values, exact, accepted, rejected)
