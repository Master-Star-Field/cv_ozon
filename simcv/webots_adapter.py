"""Преобразование измерений Webots в структуры ``simcv`` средствами NumPy.

Модуль не импортирует пакет ``controller``: преобразования координат и сборку
профилей можно проверять без запуска Webots. Webots хранит метры, а публичные
структуры ``simcv`` — миллиметры.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sensors.base import HeightmapReading, RGBReading


def bgra_to_rgb(buffer: bytes, width: int, height: int) -> np.ndarray:
    """Преобразовать буфер BGRA камеры Webots в независимый RGB-массив."""
    bgra = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)
    return bgra[..., [2, 1, 0]].copy()


def camera_intrinsics(width: int, height: int, horizontal_fov: float) -> np.ndarray:
    """Вычислить матрицу pinhole-камеры Webots с квадратными пикселями."""
    fx = 0.5 * float(width) / np.tan(0.5 * float(horizontal_fov))
    return np.array(
        [[fx, 0.0, width / 2.0],
         [0.0, fx, height / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=float,
    )


def rgb_reading_from_webots_pose(
    rgb: np.ndarray,
    *,
    name: str,
    horizontal_fov: float,
    position_m,
    orientation,
    object_shift_mm: float = 0.0,
) -> RGBReading:
    """Построить показание по фактической позе узла камеры Webots.

    ``position_m`` и ``orientation`` задаются относительно SensorRig. В Webots
    R2025a оптическая ось Camera — локальная ``+X``, лево кадра — ``+Y``, верх
    кадра — ``+Z``. В OpenCV оси направлены вправо, вниз и вперёд.
    """
    R_webots = np.asarray(orientation, dtype=float).reshape(3, 3)
    # Столбцы задают направления осей OpenCV в локальной системе Webots.
    cv_to_webots = np.array([
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ])
    R_cw = R_webots @ cv_to_webots
    R_wc = R_cw.T
    position = 1000.0 * np.asarray(position_m, dtype=float).reshape(3)
    delta = np.array([object_shift_mm, 0.0, 0.0], dtype=float)
    t_wc = -R_wc @ position
    Rt = np.column_stack((R_wc, t_wc + R_wc @ delta))
    height, width = rgb.shape[:2]
    return RGBReading(
        rgb=np.asarray(rgb, dtype=np.uint8),
        K=camera_intrinsics(width, height, horizontal_fov),
        Rt=Rt,
        cam_position=position - delta,
        size=(width, height),
        name=name,
    )


def profile_from_lidar_pose(
    ranges_m: np.ndarray,
    *,
    horizontal_fov: float,
    position_m,
    orientation,
) -> np.ndarray:
    """Вернуть точки лидара относительно SensorRig в миллиметрах.

    Однослойный Lidar сканирует в локальной плоскости XY. Центральный луч
    направлен по ``+X``, углы отсчитываются к ``+Y``. Использование фактической
    позы сохраняет ручные настройки ``LASER_MOUNT`` из интерфейса Webots.
    """
    ranges = np.asarray(ranges_m, dtype=np.float64).reshape(-1)
    count = len(ranges)
    if count <= 1:
        angles = np.zeros(count, dtype=np.float64)
    else:
        angles = np.linspace(
            -0.5 * float(horizontal_fov),
            0.5 * float(horizontal_fov),
            count,
            dtype=np.float64,
        )
    directions = np.column_stack((
        np.cos(angles), np.sin(angles), np.zeros_like(angles),
    ))
    R = np.asarray(orientation, dtype=float).reshape(3, 3)
    origin = np.asarray(position_m, dtype=float).reshape(3)
    points = origin + (directions @ R.T) * ranges[:, None]
    points *= 1000.0
    points[~np.isfinite(ranges)] = np.nan
    return points


@dataclass
class ProfileAccumulator:
    """Собрать движущиеся линейные профили в карту высот товара."""

    belt_z_mm: float = 114.0
    object_threshold_mm: float = 1.5
    x_step_mm: float = 1.0
    y_step_mm: float = 0.2
    y_min_mm: float = -250.0
    y_max_mm: float = 250.0
    uncertainty_mm: float = 0.15
    profiles: list[tuple[float, np.ndarray, np.ndarray]] = field(default_factory=list)

    def object_mask(self, y_mm: np.ndarray, z_mm: np.ndarray) -> np.ndarray:
        return (
            np.isfinite(y_mm) & np.isfinite(z_mm)
            & (y_mm >= self.y_min_mm) & (y_mm <= self.y_max_mm)
            & (z_mm > self.belt_z_mm + self.object_threshold_mm)
        )

    def add(self, encoder_mm: float, y_mm: np.ndarray, z_mm: np.ndarray) -> int:
        """Сохранить непустой профиль и вернуть число отсчётов товара."""
        mask = self.object_mask(y_mm, z_mm)
        count = int(np.count_nonzero(mask))
        if count:
            self.profiles.append((
                float(encoder_mm),
                np.asarray(y_mm[mask], dtype=np.float32).copy(),
                np.asarray(z_mm[mask], dtype=np.float32).copy(),
            ))
        return count

    def clear(self) -> None:
        self.profiles.clear()

    def finalize(self, reference_encoder_mm: float) -> HeightmapReading:
        if not self.profiles:
            raise ValueError("Нельзя построить height map: нет профилей товара")

        raw_x = np.array(
            [reference_encoder_mm - encoder for encoder, _, _ in self.profiles],
            dtype=float,
        )
        # Сохраняем фазу энкодера. Между профилями с шагом 1 мм допустимы,
        # например, координаты -0.5 и +0.5 мм; округление границ создало бы
        # ложный пустой столбец.
        x_min = raw_x.min()
        x_max = raw_x.max()
        xs = np.arange(x_min, x_max + 0.5 * self.x_step_mm, self.x_step_mm)
        ys = np.arange(
            self.y_min_mm,
            self.y_max_mm + 0.5 * self.y_step_mm,
            self.y_step_mm,
        )
        height = np.full((len(ys), len(xs)), -np.inf, dtype=np.float32)

        for x, (_, y, z) in zip(raw_x, self.profiles):
            xi = int(np.clip(np.rint((x - xs[0]) / self.x_step_mm), 0, len(xs) - 1))
            yi = np.rint((y - ys[0]) / self.y_step_mm).astype(np.int64)
            valid = (yi >= 0) & (yi < len(ys)) & np.isfinite(z)
            np.maximum.at(height[:, xi], yi[valid], z[valid])

        height[np.isneginf(height)] = np.nan
        valid_rows = np.any(np.isfinite(height), axis=1)
        valid_cols = np.any(np.isfinite(height), axis=0)
        if not valid_rows.any() or not valid_cols.any():
            raise ValueError("Webots-профили не содержат валидного footprint")
        height = height[np.ix_(valid_rows, valid_cols)]
        return HeightmapReading(
            height=height,
            x_coords=xs[valid_cols],
            y_coords=ys[valid_rows],
            name="laser_top_webots",
            uncertainty_mm=max(float(self.uncertainty_mm), 1e-3),
        )
