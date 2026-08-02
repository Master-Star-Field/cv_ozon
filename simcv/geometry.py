"""Геометрическое ядро: критерий «круг в сечении» K = r_вписанной / R_описанной.

Модуль сознательно не зависит ни от Trimesh, ни от PyVista — он работает с
двумерными точками и полигонами Shapely, поэтому проверяется на синтетических
фигурах: круге, квадрате, звезде и скруглённом квадрате.

Формальный критерий проекта:
    K = r_вписанной / R_описанной,  порог 0.8 (строго `>`).
    Сечение считается «круглым», если K > 0.8.

Замечание про отверстия: для оценки «круглости» силуэта сечения отверстия
заполняются (используется только внешний контур) — иначе кольцо/шайба, у
которых внешний контур идеально круглый, давали бы малое r из-за узости
кольца. Это соответствует трактовке из QA (шайба → круглый объект).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

# Порог критерия «круг в сечении».
K_THRESHOLD = 0.8


def wrap_angle(a: float) -> float:
    """Привести угол к (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def axis_angle_matrix(rotation: tuple[float, float, float, float]) -> np.ndarray:
    """Матрица поворота 3x3 из Webots SFRotation (ось + угол, формула Родрига)."""
    axis = np.asarray(rotation[:3], dtype=float)
    angle = float(rotation[3])
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3)
    x, y, z = axis / norm
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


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
    """Вычислить K = r/R с быстрыми оценками и точным запасным методом.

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


def convex_hull_2d(points_xy: np.ndarray, max_vertices: int | None = 16) -> np.ndarray:
    """Выпуклая оболочка набора 2D-точек (вершины в порядке обхода).

    ``max_vertices`` дополнительно упрощает оболочку (``cv2.approxPolyDP``,
    подбором эпсилон бинарным поиском). Нужна и для контура ковша лотка
    (``tray_planner``), и для контура товара (``estimate.
    measure_profiler_footprint``) — оба сводятся к дешёвому выпуклому
    полигону для 2D-модели контакта, где полная детализация исходных точек
    (сотни точек по кривым краям меша/контура) не нужна и линейно
    увеличивает стоимость SAT в горячем пути ``tray_planner.rollout()``.
    Упрощение точек не добавляет — только убирает вершины, поэтому
    результат остаётся выпуклым и строго внутри исходной оболочки.
    """
    from scipy.spatial import ConvexHull

    points_xy = np.asarray(points_xy, dtype=float)
    hull = ConvexHull(points_xy)
    verts = points_xy[hull.vertices]
    if max_vertices is not None and len(verts) > max_vertices:
        import cv2

        pts = verts.astype(np.float32).reshape(-1, 1, 2)
        lo, hi = 0.0, float(cv2.arcLength(pts, True))
        approx = pts
        for _ in range(30):
            eps = 0.5 * (lo + hi)
            candidate = cv2.approxPolyDP(pts, eps, True)
            if len(candidate) > max_vertices:
                lo = eps
            else:
                hi = eps
                approx = candidate
        verts = approx.reshape(-1, 2).astype(float)
    return verts


def polygon_centroid_2d(points_xy: np.ndarray) -> np.ndarray:
    """Площадной центроид простого 2D-полигона.

    Усреднять координаты вершин нельзя: результат зависит от того, как
    часто граница была дискретизирована на каждом участке. Это особенно
    заметно после ``cv2.CHAIN_APPROX_SIMPLE``, где одна сторона объекта
    может дать две вершины, а шумная сторона — десяток. Площадной центроид
    по формуле «шнуровки» от плотности вершин не зависит.
    """
    points = np.asarray(points_xy, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3:
        raise ValueError("полигон должен иметь форму (N>=3, 2)")
    if not np.isfinite(points).all():
        raise ValueError("полигон должен содержать только конечные координаты")

    x0, y0 = points[:, 0], points[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    cross = x0 * y1 - x1 * y0
    area_twice = float(np.sum(cross))
    scale = max(float(np.ptp(points, axis=0).max()), 1.0)
    if abs(area_twice) <= np.finfo(float).eps * scale * scale:
        raise ValueError("площадь полигона равна нулю")
    return np.array([
        np.sum((x0 + x1) * cross),
        np.sum((y0 + y1) * cross),
    ], dtype=float) / (3.0 * area_twice)


def convex_angular_segments_2d(
    points_xy: np.ndarray, pivot: np.ndarray, n_segments: int = 10,
    max_vertices_per_segment: int | None = 8, hub_radius_frac: float = 0.1,
) -> list[np.ndarray]:
    """Разбить (возможно невыпуклый) набор 2D-точек на выпуклые куски
    относительно ``pivot``.

    Для одиночной выпуклой оболочки (``convex_hull_2d``) вогнутая форма
    (например, серп ковша лотка — тонкое изогнутое лезвие) аппроксимируется
    качественно неверно: оболочка обязана «замостить» вогнутый внутренний
    край прямой, из-за чего площадь раздувается на порядок (замерено для
    ``covsh_less_m.stl`` — оболочка ~0.066 м² против истинного силуэта
    ~0.0065 м², то есть в ~10 раз). Вместо одной оболочки строится веер узких
    секторов по полярному углу от ``pivot`` (естественная параметризация для
    формы, которая физически вращается вокруг этой же точки — ``tray_pivot``):
    на достаточно узком угловом срезе кривизна вогнутого края мала, поэтому
    локальная оболочка остаётся близкой к истинному материалу — в отличие от
    оболочки по всей форме целиком.

    ``hub_radius_frac`` — доля от максимального радиуса, отделяющая
    небольшую втулку/фланец крепления у самой оси (в реальном меше ковша —
    ~3000 из 3176 вершин лежат в круге радиуса ~6 мм вокруг оси и покрывают
    все 360°, а собственно лезвие — только ~123 вершины в узком угловом
    секторе ~100°–140° с радиусом до ~0.71 м). Без разделения самих на глаз
    равномерных по углу секторов не получится: диапазон угла, посчитанный по
    ВСЕМ точкам, охватывает все 360° из-за втулки, и большинство секторов
    тратится на пустой (за вычетом втулки) угол, не на лезвие — оболочка
    внутри тех немногих секторов, что всё-таки задевают лезвие, всё ещё
    вынуждена перекрывать почти весь его радиальный охват. Втулка (все точки
    с ``r <= hub_radius_frac * r_max``) выделяется в отдельный первый
    сегмент, а угловой диапазон для остальных ``n_segments`` секторов
    считается только по оставшимся (дальним) точкам — так угловые бины
    концентрируются именно на лезвии.

    Возвращает список полигонов (не все обязательно
    ``max_vertices_per_segment``-угольные — параметр только ограничивает
    сверху, как и в ``convex_hull_2d``).
    """
    points_xy = np.asarray(points_xy, dtype=float)
    pivot = np.asarray(pivot, dtype=float)
    rel = points_xy - pivot
    r = np.linalg.norm(rel, axis=1)
    r_max = float(r.max()) if len(r) else 0.0
    hub_mask = r <= hub_radius_frac * r_max
    segments = []
    if hub_mask.any() and len(points_xy[hub_mask]) >= 3:
        try:
            segments.append(convex_hull_2d(points_xy[hub_mask], max_vertices=max_vertices_per_segment))
        except Exception:
            pass

    far_points = points_xy[~hub_mask]
    if len(far_points) < 3:
        return segments
    far_rel = far_points - pivot
    angles = np.arctan2(far_rel[:, 1], far_rel[:, 0])
    edges = np.linspace(angles.min(), angles.max(), n_segments + 1)
    for i in range(n_segments):
        lo, hi = edges[i], edges[i + 1]
        mask = (angles >= lo) & (angles <= hi) if i + 1 < n_segments else (angles >= lo) & (angles <= hi + 1e-9)
        pts = far_points[mask]
        if len(pts) < 3:
            continue
        try:
            segments.append(convex_hull_2d(pts, max_vertices=max_vertices_per_segment))
        except Exception:
            continue
    return segments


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


# --- Точное выпуклое разбиение невыпуклого силуэта -------------------------


def _signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _as_ccw(poly: np.ndarray) -> np.ndarray:
    return poly[::-1].copy() if _signed_area(poly) < 0 else np.asarray(poly, float).copy()


def _validated_simple_polygon(poly: np.ndarray) -> np.ndarray:
    points = np.asarray(poly, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3:
        raise ValueError("полигон должен иметь форму (N>=3, 2)")
    if not np.isfinite(points).all():
        raise ValueError("полигон должен содержать только конечные координаты")
    shape = Polygon(points)
    if not shape.is_valid or shape.area <= 1e-12:
        raise ValueError(
            "полигон должен быть простым, без самопересечений, и иметь "
            "ненулевую площадь"
        )
    return _as_ccw(points)


def _point_in_triangle(p, a, b, c, eps: float = 1e-12) -> bool:
    d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1])
    d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1])
    d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])
    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos)


def triangulate_simple_polygon(poly: np.ndarray) -> list[np.ndarray]:
    """Триангуляция простого (без самопересечений и дырок) многоугольника.

    Ушное отсечение: на каждом шаге ищется «ухо» — выпуклая вершина, внутрь
    треугольника которой не попадает ни одна отражательная вершина. Работает
    для невыпуклых контуров, в отличие от триангуляции Делоне, которая
    заполнила бы выпуклую оболочку и «залила» вогнутость серпа.
    """
    poly = _validated_simple_polygon(poly)
    idx = list(range(len(poly)))
    triangles: list[np.ndarray] = []
    guard = 0
    while len(idx) > 3 and guard < 10 * len(poly) ** 2:
        guard += 1
        ear_found = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            # Выпуклость вершины при обходе CCW.
            if (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]) <= 0:
                continue
            if any(
                j not in (i0, i1, i2) and _point_in_triangle(poly[j], a, b, c)
                for j in idx
            ):
                continue
            triangles.append(np.array([a, b, c]))
            idx.pop(k)
            ear_found = True
            break
        if not ear_found:
            raise ValueError(
                "не удалось точно триангулировать полигон: проверьте "
                "самопересечения и вырожденные рёбра"
            )
    if len(idx) == 3:
        triangles.append(poly[idx])
    expected_area = abs(_signed_area(poly))
    triangles_area = sum(abs(_signed_area(triangle)) for triangle in triangles)
    tolerance = max(1e-12, 1e-9 * expected_area)
    if len(triangles) != len(poly) - 2 or abs(triangles_area - expected_area) > tolerance:
        raise ValueError("триангуляция не покрывает исходный полигон точно")
    return triangles


def _is_convex_ccw(poly: np.ndarray, eps: float = 1e-12) -> bool:
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]) < -eps:
            return False
    return True


def _try_merge(p: np.ndarray, q: np.ndarray, tol: float = 1e-9):
    """Слить два полигона по общему ребру, если результат выпуклый."""
    for i in range(len(p)):
        a1, a2 = p[i], p[(i + 1) % len(p)]
        for j in range(len(q)):
            b1, b2 = q[j], q[(j + 1) % len(q)]
            # Общее ребро проходится в противоположных направлениях.
            if np.allclose(a1, b2, atol=tol) and np.allclose(a2, b1, atol=tol):
                merged = np.array(
                    [p[(i + 1 + k) % len(p)] for k in range(len(p))]
                    + [q[(j + 1 + k) % len(q)] for k in range(1, len(q) - 1)]
                )
                # Убрать подряд идущие дубликаты.
                keep = [0] + [
                    k for k in range(1, len(merged))
                    if not np.allclose(merged[k], merged[k - 1], atol=tol)
                ]
                merged = merged[keep]
                if len(merged) >= 3 and _is_convex_ccw(merged):
                    return merged
    return None


def convex_decomposition_2d(
    poly: np.ndarray, max_pieces: int | None = 64,
) -> list[np.ndarray]:
    """Разбить простой многоугольник на выпуклые части без потери площади.

    Сначала выполняется ушная триангуляция, затем соседние куски жадно
    сливаются, пока результат остаётся выпуклым. После операции явно
    проверяется площадь. ``max_pieces`` — только защитный предел: функция
    никогда не отбрасывает хвост геометрии молча, а завершает работу ошибкой.

    Зачем точно, а не веером угловых секторов (``convex_angular_segments_2d``):
    силуэт ковша — вогнутый серп, и его выпуклая оболочка больше истинной
    площади в 10 раз (замерено на ``covsh_less_m.stl``). Веер секторов был
    компромиссом и сохранял ~130% площади; здесь остаётся ровно исходная
    фигура, поэтому модель контакта перестаёт «видеть» материал там, где его
    нет.
    """
    poly = _validated_simple_polygon(poly)
    if _is_convex_ccw(poly):
        return [poly]
    pieces = triangulate_simple_polygon(poly)
    merged = True
    while merged and len(pieces) > 1:
        merged = False
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                m = _try_merge(pieces[i], pieces[j])
                if m is not None:
                    pieces = [
                        pieces[k] for k in range(len(pieces)) if k not in (i, j)
                    ] + [m]
                    merged = True
                    break
            if merged:
                break
    expected_area = abs(_signed_area(poly))
    pieces_area = sum(abs(_signed_area(piece)) for piece in pieces)
    tolerance = max(1e-12, 1e-9 * expected_area)
    if abs(pieces_area - expected_area) > tolerance:
        raise ValueError("выпуклое разбиение потеряло часть исходной площади")
    if max_pieces is not None and len(pieces) > int(max_pieces):
        raise ValueError(
            f"для точного разбиения требуется {len(pieces)} частей, "
            f"а max_pieces={int(max_pieces)}"
        )
    return pieces


def silhouette_from_mesh_2d(
    vertices: np.ndarray, faces: np.ndarray, simplify_tol_m: float = 0.001,
) -> np.ndarray:
    """Истинный 2D-силуэт меша (XY-проекция) как простой многоугольник.

    Объединяет проекции всех треугольников, берёт крупнейшую компоненту,
    заполняет отверстия и упрощает контур.

    Отверстия заполняются осознанно: у реального ковша это крепёжное
    отверстие 12x12 мм (1.68% площади) внутри сплошного материала — товар
    туда попасть не может, а для модели контакта дырка внутри тела означала
    бы ложную возможность «пройти насквозь».

    ``simplify_tol_m`` убирает тесселяционный шум меша: 235 вершин исходного
    контура сводятся к ~39 при сохранении площади в пределах 0.3%.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    tris = [
        Polygon(t) for t in np.asarray(vertices)[np.asarray(faces)][:, :, :2]
        if Polygon(t).area > 1e-12
    ]
    if not tris:
        raise ValueError("меш не даёт ни одного невырожденного треугольника в XY")
    union = unary_union(tris)
    body = union if union.geom_type == "Polygon" else max(union.geoms, key=lambda p: p.area)
    body = Polygon(body.exterior)
    if simplify_tol_m > 0:
        body = body.simplify(simplify_tol_m, preserve_topology=True)
    return np.asarray(body.exterior.coords, dtype=float)[:-1]
