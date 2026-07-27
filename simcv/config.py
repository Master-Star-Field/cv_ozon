"""Единая конфигурация тестбенча: конвейер, камеры, лазер, шум, пороги.

Все длины — в миллиметрах, скорости — в мм/с, углы — в градусах.
Параметры камер подобраны под реальную промышленную камеру
(Basler acA2440-35uc: 2448×2048, пиксель 3.45 мкм) с объективом ~8 мм.
"""
from __future__ import annotations

from dataclasses import dataclass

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
    # Внутренние параметры.
    width_px: int = 2448
    height_px: int = 2048
    pixel_size_mm: float = 3.45e-3   # 3.45 мкм
    focal_mm: float = 8.0
    # Внешние параметры: позиция и точка наблюдения в мировых координатах.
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


# Две низкие боковые камеры смотрят строго горизонтально поперёк ленты. При
# расстоянии 450 мм и объективе 8 мм они стоят на высоте
# 200 - 200/3 - 30.8 мм (ещё на диаметр основного стержня цилиндра ниже):
# поле зрения пересекает плоскость конвейера, поэтому дорожка видна в кадре.
# Третья камера смотрит вертикально сверху и установлена выше всего рабочего
# диапазона лазера; её FOV покрывает допустимый объект даже на максимальной Z.
CAMERAS = [
    CameraConfig(
        name="cam_left",
        position=(RECOG_X, -450.0, 200.0 - 200.0 / 3.0 - 30.8),
        look_at=(RECOG_X, 0.0, 200.0 - 200.0 / 3.0 - 30.8),
    ),
    CameraConfig(
        name="cam_right",
        position=(RECOG_X, 450.0, 200.0 - 200.0 / 3.0 - 30.8),
        look_at=(RECOG_X, 0.0, 200.0 - 200.0 / 3.0 - 30.8),
    ),
    CameraConfig(
        name="cam_top",
        focal_mm=8.0,
        # На 1000 мм камера выше диапазона лазера (520 мм), а её FOV даже на
        # z=520 покрывает ~507×424 мм: весь допустимый объект 450×320 мм.
        # Прежние 260 мм помещали камеру внутрь высоких объектов.
        position=(RECOG_X, 0.0, 1000.0),
        look_at=(RECOG_X, 0.0, 0.0),
        # Для вертикального взгляда мировой Z не может быть вектором up.
        up=(0.0, 1.0, 0.0),
    ),
    # Дополнительная пара впереди по ходу ленты (+X). Камеры сохраняют высоту
    # и боковой вынос основных боковых камер, но смотрят диагонально назад в
    # центр зоны: |dx|=|dy|=450 мм, то есть поворот в плане ровно 45°.
    CameraConfig(
        name="cam_front_left_45",
        position=(450.0, -450.0, 200.0 - 200.0 / 3.0 - 30.8),
        look_at=(RECOG_X, 0.0, 200.0 - 200.0 / 3.0 - 30.8),
    ),
    CameraConfig(
        name="cam_front_right_45",
        position=(450.0, 450.0, 200.0 - 200.0 / 3.0 - 30.8),
        look_at=(RECOG_X, 0.0, 200.0 - 200.0 / 3.0 - 30.8),
    ),
]

@dataclass
class LaserConfig:
    """Лазер-профилометр: линия поперёк ленты + камера триангуляции сверху."""
    name: str = "laser_top"
    x_position: float = RECOG_X    # положение линии вдоль ленты
    y_span: float = CONVEYOR_WIDTH  # ширина захвата = ширина ленты
    x_resolution: float = 0.2       # мм поперёк линии (нативное разрешение)
    # Рабочая карта сохраняет профильный шаг конвейера 0.5 мм. Поперечные
    # 0.5 мм — практичный штатный компромисс; нативные 0.2 мм доступны в HQ.
    grid_step: tuple[float, float] = (0.5, 0.5)  # (вдоль X, поперёк Y), мм
    height_noise_std: float = 0.15  # шум по высоте, мм
    # Порог отделения товара от пустой ленты. 0.5 мм соответствует примерно
    # 3.3 sigma штатного шума и оставляет уверенный запас для высоты 2 мм.
    object_threshold_mm: float = 0.5
    max_height: float = 520.0       # верхняя граница измерения, мм


LASER = LaserConfig()


@dataclass
class NoiseConfig:
    enable: bool = True
    depth_std_mm: float = 0.3        # шум глубины камер
    laser_std_mm: float = 0.15       # шум лазера по высоте
    silhouette_dilate_px: int = 0    # огрубление силуэта (эмуляция сегментации)
    silhouette_soft_sigma_px: float = 1.0  # ширина мягкой границы товара
    rgb_sensor_std: float = 2.0            # шум RGB, уровни 8 бит
    rgb_exposure_gain_std: float = 0.02    # изменение усиления между кадрами
    rgb_exposure_bias_std: float = 1.5     # сдвиг экспозиции между кадрами, 8 бит


NOISE = NoiseConfig()


@dataclass
class TopViewConfig:
    """Параметры классической круглости по верхней RGB-камере."""

    enabled: bool = True
    camera_name: str = "cam_top"
    min_contour_area_px: float = 100.0
    min_diameter_px: float = 12.0
    min_component_dominance: float = 0.85
    max_aspect_ratio: float = 1.18
    min_compactness: float = 0.78
    min_solidity: float = 0.95
    max_radial_cv: float = 0.10
    max_center_offset_ratio: float = 0.12


TOP_VIEW = TopViewConfig()


@dataclass
class ReconConfig:
    carve_width: int = 1224          # половина нативной ширины камеры
    silhouette_tolerance_px: float = 0.75  # субпиксельная ошибка границы
    camera_calibration_uncertainty_mm: float = 0.5
    rgb_segmentation_width: int = 612      # вычитание фона без классов товара
    rgb_segmentation_hq_width: int = 1224
    segmentation_color_threshold: float = 16.0  # цветовая мера Lab, 8 бит
    segmentation_soft_width: float = 5.0
    segmentation_roi_margin_px: int = 10
    segmentation_min_component_px: int = 24
    segmentation_require_laser_component_support: bool = True
    # Компонента RGB-маски относится к текущему товару, только если пересекает
    # проекцию его лазерного профиля. Допуск компенсирует малую ошибку
    # синхронизации и калибровки камеры относительно профилометра.
    segmentation_component_support_margin_px: int = 3
    segmentation_min_laser_support_px: int = 1
    adaptive_step_mm: float = 1.0     # шаг локального уточнения поверхности
    auto_refine_k_margin: float = 0.05  # зона неопределённости у порога K
    auto_refine_max_blocks: int = 120   # ограничение задержки автоматического режима
    adaptive_block_cells: int = 8     # грубых ячеек на сторону разреженного блока
    adaptive_max_blocks: int = 2500   # защита времени/памяти
    voxel_mm: float = 3.0            # воксель для анализа формы (диски/блобы)
    voxel_coarse_mm: float = 6.0    # воксель, если категория уже C по габаритам
    margin_mm: float = 8.0          # запас объёма вокруг силуэтов
    decimate_faces: int = 0         # упрощение меша для датчиков (медленно, выкл.)
    max_slices_per_axis: int = 30   # ограничение числа срезов при оценке K
    taubin_iterations: int = 0      # 0 по умолчанию; 25 — эксперимент Taubin
    taubin_pass_band: float = 0.10  # подавление ступенчатости без сильной усадки
    high_quality_voxel_mm: float = 1.5
    high_quality_voxel_coarse_mm: float = 3.0
    high_quality_laser_step_mm: tuple[float, float] = (0.5, 0.2)
    high_quality_carve_width: int = 2448
    high_quality_max_slices: int = 60


RECON = ReconConfig()
