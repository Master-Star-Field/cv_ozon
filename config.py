"""Единая конфигурация тестбенча: конвейер, камеры, лазер, шум, пороги.

Все длины — в миллиметрах, скорости — в мм/с, углы — в градусах.
Параметры камер подобраны под реальную промышленную камеру
(Basler acA2440-35uc: 2448×2048, пиксель 3.45 мкм) с объективом ~8 мм.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --- Конвейер (зафиксировано постановкой) ---------------------------------
CONVEYOR_WIDTH = 500.0      # мм (ось Y)
CONVEYOR_LENGTH = 1500.0    # мм видимого участка (ось X — направление движения)
CONVEYOR_SPEED = 1000.0     # мм/с = 1 м/с
CONVEYOR_COLOR = (0.03, 0.03, 0.03)  # почти чёрный матовый меш

# Зона распознавания (где стоят камеры и лазер), центр по X.
RECOG_X = 0.0

# Шаг симуляции: привязан к частоте профилометра.
LASER_RATE_HZ = 2000.0      # 2 кГц
DT = 1.0 / LASER_RATE_HZ    # с; путь за кадр = SPEED*DT = 0.5 мм


@dataclass
class CameraConfig:
    name: str
    # intrinsics
    width_px: int = 2448
    height_px: int = 2048
    pixel_size_mm: float = 3.45e-3   # 3.45 мкм
    focal_mm: float = 8.0
    # extrinsics: позиция камеры и точка, куда она смотрит (мировые координаты)
    position: tuple[float, float, float] = (0.0, 0.0, 800.0)
    look_at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)

    @property
    def fx(self) -> float:
        return self.focal_mm / self.pixel_size_mm

    @property
    def fy(self) -> float:
        return self.focal_mm / self.pixel_size_mm

    @property
    def K(self) -> np.ndarray:
        cx = self.width_px / 2.0
        cy = self.height_px / 2.0
        return np.array(
            [[self.fx, 0, cx], [0, self.fy, cy], [0, 0, 1]], dtype=float
        )

    @property
    def view_angle_deg(self) -> float:
        """Вертикальный угол обзора (для PyVista camera.view_angle)."""
        h_mm = self.height_px * self.pixel_size_mm
        return float(np.degrees(2 * np.arctan(h_mm / (2 * self.focal_mm))))


# Две камеры: сбоку-сверху слева и справа, обе смотрят в зону распознавания.
CAMERAS = [
    CameraConfig(
        name="cam_left",
        position=(-350.0, -450.0, 700.0),
        look_at=(RECOG_X, 0.0, 60.0),
    ),
    CameraConfig(
        name="cam_right",
        position=(-350.0, 450.0, 700.0),
        look_at=(RECOG_X, 0.0, 60.0),
    ),
]


@dataclass
class LaserConfig:
    """Лазер-профилометр: линия поперёк ленты + камера триангуляции сверху."""
    name: str = "laser_top"
    x_position: float = RECOG_X    # положение линии вдоль ленты
    y_span: float = CONVEYOR_WIDTH  # ширина захвата = ширина ленты
    x_resolution: float = 0.2       # мм поперёк линии (нативное разрешение)
    grid_step: float = 2.0          # шаг карты высот для реконструкции, мм
    height_noise_std: float = 0.15  # шум по высоте, мм
    max_height: float = 520.0       # верхняя граница измерения, мм


LASER = LaserConfig()


@dataclass
class NoiseConfig:
    enable: bool = True
    depth_std_mm: float = 0.3        # шум глубины камер
    laser_std_mm: float = 0.15       # шум лазера по высоте
    silhouette_dilate_px: int = 0    # огрубление силуэта (эмуляция сегментации)


NOISE = NoiseConfig()


@dataclass
class ReconConfig:
    voxel_mm: float = 3.0            # воксель для анализа формы (диски/блобы)
    voxel_coarse_mm: float = 6.0    # воксель, если категория уже C по габаритам
    margin_mm: float = 8.0          # запас объёма вокруг силуэтов
    decimate_faces: int = 0         # упрощение меша для датчиков (медленно, выкл.)
    max_slices_per_axis: int = 30   # ограничение числа срезов при оценке K


RECON = ReconConfig()


# Пороги классификации (дублируют simcv.classify для удобства настройки).
DIM_MIN = (10.0, 10.0, 10.0)
DIM_MAX = (450.0, 320.0, 320.0)
K_THRESHOLD = 0.8
