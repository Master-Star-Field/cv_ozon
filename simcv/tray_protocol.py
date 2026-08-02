"""Версионированный протокол между реконструкцией и лотками.

Контур товара передаётся только в метрах и только в собственной системе
товара. Это исключает прежнюю неоднозначность: центрированный контур из
системы конвейера повторно поворачивался на абсолютный ``yaw`` товара.

Идентификаторы не являются частью CV-решения. ``scan_id`` связывает один
лазерный проход с одним решением, а ``product_id`` приходит от трекера
(в Webots его роль выполняет Supervisor) и связывает решение с физическим
узлом товара без FIFO.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
from shapely.geometry import Polygon


MESSAGE_TYPE = "laser_decision"
PROTOCOL_VERSION = 2
CONTOUR_FRAME_PRODUCT_LOCAL = "product_local"


def rotation_2d(yaw: float) -> np.ndarray:
    """Матрица активного поворота столбца на ``yaw`` вокруг +Z."""
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.array([[c, -s], [s, c]], dtype=float)


def contour_to_product_local(
    contour_sensor_centered_m: np.ndarray,
    *,
    sensor_yaw_world: float,
    product_yaw_world: float,
) -> np.ndarray:
    """Перевести центрированный контур датчика в систему товара.

    Точки хранятся строками. Поэтому переход sensor -> world -> product:

    ``P_product = P_sensor @ R_sensor.T @ R_product``.

    Перенос отсутствует намеренно: входной контур уже центрирован в точке,
    которую внешний трекер использует как центр товара.
    """
    contour = _validated_contour(contour_sensor_centered_m, "contour")
    return (
        contour
        @ rotation_2d(sensor_yaw_world).T
        @ rotation_2d(product_yaw_world)
    )


def product_local_to_world(
    contour_local_m: np.ndarray,
    center_world_m: tuple[float, float] | np.ndarray,
    yaw_world: float,
) -> np.ndarray:
    """Построить мировой полигон из контракта ``product_local``."""
    contour = _validated_contour(contour_local_m, "contour_local_m")
    center = np.asarray(center_world_m, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("center_world_m должен быть конечным вектором (2,)")
    return center + contour @ rotation_2d(yaw_world).T


def _validated_contour(value: Any, field: str) -> np.ndarray:
    contour = np.asarray(value, dtype=float)
    if contour.ndim != 2 or contour.shape[0] < 3 or contour.shape[1] != 2:
        raise ValueError(
            f"{field}: ожидался массив (M>=3, 2), получено {contour.shape}"
        )
    if not np.isfinite(contour).all():
        raise ValueError(f"{field}: контур содержит NaN или infinity")
    edges = np.roll(contour, -1, axis=0) - contour
    if np.any(np.linalg.norm(edges, axis=1) <= 1e-12):
        raise ValueError(f"{field}: контур содержит нулевое ребро")
    polygon = Polygon(contour)
    if not polygon.is_valid or polygon.area <= 1e-12:
        raise ValueError(
            f"{field}: контур должен быть простым, без самопересечений, "
            "и иметь ненулевую площадь"
        )
    hull_area = float(polygon.convex_hull.area)
    area_tolerance = max(1e-12, 1e-9 * hull_area)
    if hull_area - float(polygon.area) > area_tolerance:
        raise ValueError(
            f"{field}: контактная модель принимает только выпуклый контур"
        )
    extent = float(max(np.ptp(contour[:, 0]), np.ptp(contour[:, 1])))
    center_tolerance = max(1e-9, 1e-6 * extent)
    centroid = np.array([polygon.centroid.x, polygon.centroid.y], dtype=float)
    if np.linalg.norm(centroid, ord=np.inf) > center_tolerance:
        raise ValueError(
            f"{field}: product_local-контур должен быть центрирован в (0, 0)"
        )
    return contour


@dataclass(frozen=True)
class LaserDecision:
    """Проверенная часть сообщения, необходимая контроллеру лотка."""

    scan_id: str
    product_id: str
    category: str
    contour_local_m: np.ndarray
    yaw_rad: float
    # Кинематика скана. Нужна разомкнутому BASELINE-планировщику лотка
    # (--simple-schedule), который считает момент взмаха один раз прямо из
    # события, не обращаясь к живому трекингу. Геометрический MPC эти поля
    # не использует — он берёт позу товара с Supervisor каждый такт.
    scan_ended_s: float
    length_mm: float
    speed_mm_s: float
    laser_x_m: float
    direction: float

    @classmethod
    def from_mapping(cls, event: Mapping[str, Any]) -> "LaserDecision":
        if event.get("type") != MESSAGE_TYPE:
            raise ValueError(f"неизвестный type={event.get('type')!r}")
        if int(event.get("version", -1)) != PROTOCOL_VERSION:
            raise ValueError(
                f"нужен протокол версии {PROTOCOL_VERSION}, "
                f"получен {event.get('version')!r}"
            )
        frame = event.get("contour_frame")
        if frame != CONTOUR_FRAME_PRODUCT_LOCAL:
            raise ValueError(
                f"contour_frame должен быть {CONTOUR_FRAME_PRODUCT_LOCAL!r}, "
                f"получен {frame!r}"
            )
        # contour_mm намеренно не является запасным вариантом: без frame и
        # единиц его невозможно безопасно интерпретировать.
        contour = _validated_contour(event.get("contour_m"), "contour_m")
        raw_scan_id = event.get("scan_id")
        raw_product_id = event.get("product_id")
        raw_category = event.get("category")
        scan_id = "" if raw_scan_id is None else str(raw_scan_id).strip()
        product_id = (
            "" if raw_product_id is None else str(raw_product_id).strip()
        )
        category = "" if raw_category is None else str(raw_category).strip()
        if not scan_id:
            raise ValueError("scan_id отсутствует")
        if not product_id:
            raise ValueError("product_id отсутствует")
        if not category:
            raise ValueError("category отсутствует")
        yaw = float(event.get("yaw_rad", math.nan))
        if not math.isfinite(yaw):
            raise ValueError("yaw_rad отсутствует или не является конечным числом")

        def _finite(name: str) -> float:
            value = float(event.get(name, math.nan))
            if not math.isfinite(value):
                raise ValueError(
                    f"{name} отсутствует или не является конечным числом"
                )
            return value

        scan_ended_s = _finite("scan_ended_s")
        length_mm = _finite("length_mm")
        speed_mm_s = _finite("speed_mm_s")
        laser_x_m = _finite("laser_x_m")
        direction = _finite("direction")
        if length_mm < 0.0:
            raise ValueError("length_mm должен быть неотрицательным")
        if speed_mm_s == 0.0:
            raise ValueError("speed_mm_s не может быть нулевой")
        if direction == 0.0:
            raise ValueError("direction не может быть нулевым")
        return cls(
            scan_id=scan_id,
            product_id=product_id,
            category=category,
            contour_local_m=contour.copy(),
            yaw_rad=yaw,
            scan_ended_s=scan_ended_s,
            length_mm=length_mm,
            speed_mm_s=speed_mm_s,
            laser_x_m=laser_x_m,
            direction=direction,
        )
