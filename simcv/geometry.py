"""Геометрическое ядро: критерий «круг в сечении» K = r_вписанной / R_описанной.

Модуль сознательно не зависит ни от trimesh, ни от PyVista — он работает с
2-D точками и shapely-полигонами, поэтому легко покрывается юнит-тестами на
синтетических фигурах (круг, квадрат, звезда, squircle).

Формальный критерий (docs/agent/classification-rules.md):
    K = r_вписанной / R_описанной,  порог 0.8 (строго `>`).
    Сечение считается «круглым», если K > 0.8.

Замечание про отверстия: для оценки «круглости» силуэта сечения отверстия
заполняются (используется только внешний контур) — иначе кольцо/шайба, у
которых внешний контур идеально круглый, давали бы малое r из-за узости
кольца. Это соответствует трактовке из QA (шайба → круглый объект).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

# Порог критерия «круг в сечении».
K_THRESHOLD = 0.8


@dataclass
class SectionCircularity:
    """Результат оценки круглости одной связной компоненты сечения."""

    r_inscribed: float
    R_circumscribed: float
    K: float
    center_inscribed: tuple[float, float]
    center_circumscribed: tuple[float, float]
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    method: str = "exact_raster"

    @property
    def is_round(self) -> bool:
        return self.K > K_THRESHOLD


def min_enclosing_circle(points: np.ndarray) -> tuple[tuple[float, float], float]:
    """Минимальная описанная окружность множества 2-D точек (алгоритм Уэлцля из OpenCV).

    points: (N, 2). Возвращает (center, R).
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return (0.0, 0.0), 0.0
    (cx, cy), R = cv2.minEnclosingCircle(pts)
    return (float(cx), float(cy)), float(R)


def max_inscribed_circle(
    polygon: Polygon, resolution: float | None = None
) -> tuple[tuple[float, float], float]:
    """Максимальная вписанная окружность полигона (полюс недоступности).

    Реализация через растеризацию + distance transform: устойчиво работает для
    произвольных (в т.ч. невыпуклых) полигонов и не требует сторонних polylabel.

    polygon    : shapely.Polygon (внешний контур; отверстия игнорируются вызывающим).
    resolution : размер пикселя в единицах модели (мм). По умолчанию — ~1/300
                 диагонали bbox сечения (компромисс точность/скорость).
    Возвращает (center, r).
    """
    if polygon.is_empty or polygon.area <= 0:
        return (0.0, 0.0), 0.0

    minx, miny, maxx, maxy = polygon.bounds
    w = maxx - minx
    h = maxy - miny
    diag = float(np.hypot(w, h))
    if resolution is None:
        resolution = max(diag / 300.0, 1e-6)

    # Растеризуем внешний контур в бинарную маску.
    nx = max(int(np.ceil(w / resolution)) + 3, 4)
    ny = max(int(np.ceil(h / resolution)) + 3, 4)
    # Ограничим размер маски, чтобы не улететь по памяти на крупных сечениях.
    max_side = 2000
    if max(nx, ny) > max_side:
        scale = max(nx, ny) / max_side
        resolution *= scale
        nx = max(int(np.ceil(w / resolution)) + 3, 4)
        ny = max(int(np.ceil(h / resolution)) + 3, 4)

    ext = np.asarray(polygon.exterior.coords, dtype=np.float64)
    # Перевод координат модели -> пиксели (с полем в 1 пиксель).
    px = ((ext[:, 0] - minx) / resolution + 1.0).astype(np.int32)
    py = ((ext[:, 1] - miny) / resolution + 1.0).astype(np.int32)
    mask = np.zeros((ny, nx), dtype=np.uint8)
    cv2.fillPoly(mask, [np.stack([px, py], axis=1)], color=1)

    # OpenCV заметно быстрее scipy.ndimage.distance_transform_edt на масках,
    # которые многократно строятся при нарезке STL. DIST_MASK_PRECISE сохраняет
    # точное евклидово расстояние, поэтому смысл критерия K не меняется.
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    idx = int(np.argmax(dist))
    r_pix = float(dist.flat[idx])
    cy_pix, cx_pix = np.unravel_index(idx, dist.shape)

    r = r_pix * resolution
    cx = (cx_pix - 1.0) * resolution + minx
    cy = (cy_pix - 1.0) * resolution + miny
    return (float(cx), float(cy)), float(r)


def _iter_polygons(geom: BaseGeometry) -> Iterable[Polygon]:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        yield from geom.geoms


def _fill_holes(poly: Polygon) -> Polygon:
    """Возвращает полигон только с внешним контуром (отверстия заполнены)."""
    if not poly.exterior:
        return poly
    return Polygon(poly.exterior)


def circularity_of_polygon(
    poly: Polygon, resolution: float | None = None
) -> SectionCircularity:
    """K = r/R с быстрыми строгими сертификатами и точным fallback.

    Для любого общего центра c величина rho(c)/Q(c) <= r/R даёт нижнюю
    оценку. Верхняя оценка: r не больше половины минимальной ширины выпуклой
    оболочки, а R здесь вычисляется минимальной описанной окружностью.
    Distance transform запускается только если порог лежит между оценками.
    """
    filled = _fill_holes(poly)
    ext = np.asarray(filled.exterior.coords, dtype=np.float64)
    center_R, R = min_enclosing_circle(ext)

    lower, lower_center = shared_center_lower_bound(filled, center_R)
    upper = circularity_upper_bound(filled, R)
    if lower > K_THRESHOLD:
        rho = float(Point(lower_center).distance(filled.exterior))
        return SectionCircularity(
            r_inscribed=rho, R_circumscribed=R, K=lower,
            center_inscribed=lower_center, center_circumscribed=center_R,
            lower_bound=lower, upper_bound=upper, method="lower_certificate",
        )
    if upper <= K_THRESHOLD:
        return SectionCircularity(
            r_inscribed=upper * R, R_circumscribed=R, K=upper,
            center_inscribed=lower_center, center_circumscribed=center_R,
            lower_bound=lower, upper_bound=upper, method="upper_certificate",
        )

    center_r, r = max_inscribed_circle(filled, resolution=resolution)
    K = min((r / R), 1.0) if R > 1e-9 else 0.0  # r/R не может превышать 1
    return SectionCircularity(
        r_inscribed=r,
        R_circumscribed=R,
        K=float(K),
        center_inscribed=center_r,
        center_circumscribed=center_R,
        lower_bound=lower,
        upper_bound=upper,
        method="exact_raster",
    )


def shared_center_lower_bound(
    polygon: Polygon, enclosing_center: tuple[float, float] | None = None
) -> tuple[float, tuple[float, float]]:
    """Строгая нижняя оценка max rho(c)/Q(c) по дешёвому набору центров."""
    ext = np.asarray(polygon.exterior.coords, dtype=float)
    minx, miny, maxx, maxy = polygon.bounds
    candidates = [
        polygon.representative_point(),
        polygon.centroid,
        Point((0.5 * (minx + maxx), 0.5 * (miny + maxy))),
        Point(np.mean(ext[:-1], axis=0)),
    ]
    if enclosing_center is not None:
        candidates.append(Point(enclosing_center))

    best = 0.0
    best_center = tuple(float(x) for x in polygon.representative_point().coords[0])
    for c in candidates:
        if not polygon.covers(c):
            continue
        xy = np.asarray(c.coords[0], dtype=float)
        rho = float(c.distance(polygon.exterior))
        Q = float(np.linalg.norm(ext - xy, axis=1).max())
        value = min(rho / Q, 1.0) if Q > 1e-12 else 0.0
        if value > best:
            best = value
            best_center = (float(xy[0]), float(xy[1]))
    return best, best_center


def circularity_upper_bound(polygon: Polygon, R: float) -> float:
    """Строгая верхняя оценка K через минимальную ширину выпуклой оболочки."""
    if R <= 1e-12:
        return 0.0
    hull = np.asarray(polygon.convex_hull.exterior.coords, dtype=np.float32)
    if len(hull) < 4:
        return 0.0
    _, (width, height), _ = cv2.minAreaRect(hull.reshape(-1, 1, 2))
    positive = np.asarray([width, height], dtype=float)
    positive = positive[positive > 1e-12]
    if not len(positive):
        return 0.0
    r_upper = 0.5 * float(positive.min())
    return min(r_upper / R, 1.0)


def section_max_circularity(
    geom: BaseGeometry,
    resolution: float | None = None,
    min_area: float = 1.0,
) -> SectionCircularity | None:
    """Максимальный K среди связных компонент одного сечения.

    geom     : shapely Polygon / MultiPolygon (одно поперечное сечение объекта).
    min_area : компоненты меньше этой площади (мм^2) игнорируются как шум.
    Возвращает SectionCircularity наиболее «круглой» компоненты либо None.
    """
    best: SectionCircularity | None = None
    for poly in _iter_polygons(geom):
        if poly.area < min_area:
            continue
        c = circularity_of_polygon(poly, resolution=resolution)
        if best is None or c.K > best.K:
            best = c
    return best


# --- Вспомогательные генераторы фигур для тестов и демонстраций ------------


def regular_polygon(n: int, radius: float = 1.0) -> np.ndarray:
    """Вершины правильного n-угольника (для тестов K)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)


def star_polygon(n: int, r_out: float = 1.0, r_in: float = 0.4) -> np.ndarray:
    """Вершины звезды (r/R заведомо < 0.8)."""
    a = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    radii = np.where(np.arange(2 * n) % 2 == 0, r_out, r_in)
    return np.stack([radii * np.cos(a), radii * np.sin(a)], axis=1)


def squircle(r: float = 1.0, power: float = 4.0, n: int = 200) -> np.ndarray:
    """Скруглённый квадрат |x|^p + |y|^p = r^p (для проверки границы ~0.8)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    x = np.sign(ct) * np.abs(ct) ** (2.0 / power) * r
    y = np.sign(st) * np.abs(st) ** (2.0 / power) * r
    return np.stack([x, y], axis=1)
