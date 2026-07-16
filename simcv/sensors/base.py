"""Базовый интерфейс датчиков и типы показаний (Reading).

Laser и legacy silhouette sensors считаются аналитически. Виртуальная
``RGBCamera`` использует off-screen renderer, но наружу также отдаёт только
показание датчика и калибровку; mesh/z-buffer не доступны реконструктору.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import trimesh


@dataclass
class WorldState:
    """Состояние мира в момент захвата.

    mesh  : меш объекта В МИРОВЫХ координатах (уже сдвинут на текущее положение
            на ленте). Датчики работают именно с ним.
    t     : время симуляции, с.
    speed : скорость ленты, мм/с.
    """

    mesh: trimesh.Trimesh
    t: float = 0.0
    speed: float = 0.0


class Reading(ABC):
    """Базовый класс показаний датчика."""

    kind: str = "reading"


@dataclass
class SilhouetteReading(Reading):
    """Силуэт объекта с калиброванной камеры (для space carving)."""

    kind = "silhouette"
    mask: np.ndarray                 # (H, W) bool — силуэт объекта
    P: np.ndarray                    # (3, 4) матрица проекции world->pixel
    K: np.ndarray                    # (3, 3) intrinsics
    Rt: np.ndarray                   # (3, 4) extrinsics [R|t] world->cam
    cam_position: np.ndarray         # (3,) позиция камеры в мире
    size: tuple[int, int]            # (W, H) в пикселях
    name: str = "camera"
    # Мягкая foreground probability. Если None, реконструктор строит её из
    # бинарной маски и signed distance. Граница объекта соответствует p=0.5.
    foreground_probability: np.ndarray | None = None
    boundary_sigma_px: float = 1.0   # неопределённость сегментации, px
    # Диагностика реального RGB->mask адаптера; fusion эти кадры не читает.
    source_rgb: np.ndarray | None = None
    background_rgb: np.ndarray | None = None


@dataclass
class RGBReading(Reading):
    """Калиброванное RGB-изображение без foreground mask и depth."""

    kind = "rgb"
    rgb: np.ndarray                  # (H, W, 3) uint8
    K: np.ndarray                    # (3, 3) intrinsics
    Rt: np.ndarray                   # (3, 4) world->camera
    cam_position: np.ndarray         # (3,) мировые координаты, мм
    size: tuple[int, int]            # (W, H)
    name: str = "rgb_camera"


@dataclass
class HeightmapReading(Reading):
    """Карта высот верхней поверхности (2.5D) в координатах ленты."""

    kind = "heightmap"
    height: np.ndarray               # (ny, nx) высота z или NaN где нет объекта
    x_coords: np.ndarray             # (nx,) мировые X центров ячеек, мм
    y_coords: np.ndarray             # (ny,) мировые Y центров ячеек, мм
    name: str = "laser"
    uncertainty_mm: float = 0.15     # стандартная неопределённость высоты


class Sensor(ABC):
    """Абстрактный датчик."""

    name: str = "sensor"

    @abstractmethod
    def capture(self, world: WorldState) -> Reading:
        """Снять одно показание с текущего состояния мира."""
        raise NotImplementedError


def build_default_rig(cameras_cfg, laser_cfg, noise_cfg,
                      carve_width: int = 1224,
                      laser_grid_step: float | tuple[float, float] | None = None
                      ) -> list[Sensor]:
    """Собирает стандартный набор датчиков из конфигурации.

    Возвращает список Sensor. Чтобы поменять состав (например, добавить/убрать
    камеру или заменить лазер), достаточно изменить эту функцию или собрать
    список датчиков вручную — остальной пайплайн не меняется.
    """
    from .camera import DepthCamera
    from .laser import LaserProfiler

    rig: list[Sensor] = [
        DepthCamera(cfg, noise_cfg, carve_width=carve_width)
        for cfg in cameras_cfg
    ]
    grid_step = (laser_grid_step if laser_grid_step is not None
                 else getattr(laser_cfg, "grid_step", (0.5, 0.5)))
    rig.append(LaserProfiler(laser_cfg, noise_cfg, grid_step=grid_step))
    return rig


def build_rgb_rig(cameras_cfg, laser_cfg, noise_cfg,
                  image_width: int = 384,
                  laser_grid_step: float | tuple[float, float] | None = None
                  ) -> list[Sensor]:
    """Текущие камеры как RGB sensors плюс тот же laser profiler."""
    from .laser import LaserProfiler
    from .rgb import RGBCamera

    rig: list[Sensor] = [
        RGBCamera(cfg, noise_cfg=noise_cfg, image_width=image_width)
        for cfg in cameras_cfg
    ]
    grid_step = (laser_grid_step if laser_grid_step is not None
                 else getattr(laser_cfg, "grid_step", (0.5, 0.5)))
    rig.append(LaserProfiler(laser_cfg, noise_cfg, grid_step=grid_step))
    return rig
