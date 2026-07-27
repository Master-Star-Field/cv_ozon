"""Классическая оценка круглости по силуэту верхней камеры.

Модуль не использует STL, depth или признаки категории товара. Он получает
готовую foreground-маску настроенной верхней камеры и проверяет её основной
внешний контур.
Формальный признак совпадает с остальным проектом: ``K = r / R`` для
максимальной вписанной и минимальной описанной окружностей.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon

from . import geometry
from .config import TopViewConfig
from .sensors.base import SilhouetteReading


@dataclass(frozen=True)
class TopViewRoundness:
    """Диагностические признаки основного контура верхней камеры."""

    available: bool = False
    is_round: bool = False
    K: float = 0.0
    compactness: float = 0.0
    solidity: float = 0.0
    aspect_ratio: float = np.inf
    radial_cv: float = np.inf
    center_offset_ratio: float = np.inf
    component_dominance: float = 0.0
    contour_area_px: float = 0.0
    reason: str = "нет маски верхней камеры"


def _not_round(reason: str, **values) -> TopViewRoundness:
    return TopViewRoundness(available=True, reason=reason, **values)


def analyze_top_view(
    silhouettes: list[SilhouetteReading],
    parameters: TopViewConfig,
) -> TopViewRoundness:
    """Оценить круглость главного контура настроенной верхней камеры.

    Результат является только положительным дополнительным свидетельством.
    Контур, касающийся края кадра, несколько сопоставимых компонент и
    геометрически нестабильная фигура не объявляются кругом.
    """
    reading = next(
        (item for item in silhouettes if item.name == parameters.camera_name),
        None,
    )
    if reading is None:
        return TopViewRoundness()

    mask = np.asarray(reading.mask, dtype=np.uint8)
    if mask.ndim != 2 or not np.any(mask):
        return _not_round("пустая маска верхней камеры")

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contours = [
        contour for contour in contours
        if cv2.contourArea(contour) >= parameters.min_contour_area_px
    ]
    if not contours:
        return _not_round("нет достаточно крупного контура")

    areas = np.asarray([cv2.contourArea(contour) for contour in contours])
    index = int(np.argmax(areas))
    contour = contours[index]
    area = float(areas[index])
    dominance = area / max(float(areas.sum()), 1e-9)

    points = contour.reshape(-1, 2).astype(np.float64)
    height, width = mask.shape
    touches_border = bool(
        np.any(points[:, 0] <= 0)
        or np.any(points[:, 0] >= width - 1)
        or np.any(points[:, 1] <= 0)
        or np.any(points[:, 1] >= height - 1)
    )
    if touches_border:
        return _not_round(
            "контур обрезан границей кадра",
            component_dominance=dominance,
            contour_area_px=area,
        )

    perimeter = float(cv2.arcLength(contour, True))
    compactness = (
        4.0 * np.pi * area / (perimeter * perimeter)
        if perimeter > 1e-9 else 0.0
    )
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 1e-9 else 0.0
    _, (rect_w, rect_h), _ = cv2.minAreaRect(contour)
    short_side = min(float(rect_w), float(rect_h))
    long_side = max(float(rect_w), float(rect_h))
    aspect = long_side / short_side if short_side > 1e-9 else np.inf

    # Все условия ниже обязательны и не зависят от дорогого поиска вписанной
    # окружности. Заведомо вытянутые и рваные контуры отбрасываются сразу.
    cheap_stable = bool(
        short_side >= parameters.min_diameter_px
        and dominance >= parameters.min_component_dominance
        and aspect <= parameters.max_aspect_ratio
        and compactness >= parameters.min_compactness
        and solidity >= parameters.min_solidity
    )
    if not cheap_stable:
        return _not_round(
            "контур не прошёл быструю проверку круга",
            compactness=compactness,
            solidity=solidity,
            aspect_ratio=aspect,
            component_dominance=dominance,
            contour_area_px=area,
        )

    polygon = Polygon(points)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty or not isinstance(polygon, Polygon):
        return _not_round(
            "некорректная геометрия контура",
            compactness=compactness,
            solidity=solidity,
            aspect_ratio=aspect,
            component_dominance=dominance,
            contour_area_px=area,
        )

    circularity = geometry.circularity_of_polygon(polygon)
    center_r = np.asarray(circularity.center_inscribed, dtype=float)
    center_R = np.asarray(circularity.center_circumscribed, dtype=float)
    radius = float(circularity.R_circumscribed)
    radii = np.linalg.norm(points - center_R, axis=1)
    radial_cv = (
        float(np.std(radii) / np.mean(radii))
        if len(radii) and np.mean(radii) > 1e-9 else np.inf
    )
    center_offset = (
        float(np.linalg.norm(center_r - center_R) / radius)
        if radius > 1e-9 else np.inf
    )

    stable = bool(
        2.0 * radius >= parameters.min_diameter_px
        and radial_cv <= parameters.max_radial_cv
        and center_offset <= parameters.max_center_offset_ratio
    )
    is_round = bool(circularity.K > geometry.K_THRESHOLD and stable)
    reason = (
        "круг подтверждён верхней камерой"
        if is_round else "контур не прошёл строгую проверку круга"
    )
    return TopViewRoundness(
        available=True,
        is_round=is_round,
        K=float(circularity.K),
        compactness=float(compactness),
        solidity=float(solidity),
        aspect_ratio=float(aspect),
        radial_cv=radial_cv,
        center_offset_ratio=center_offset,
        component_dominance=float(dominance),
        contour_area_px=area,
        reason=reason,
    )
