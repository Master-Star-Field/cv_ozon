"""Пигируемые датчики за общим интерфейсом.

Каждый датчик реализует Sensor.capture(world) -> Reading. Реконструкция
(simcv.reconstruct) потребляет Reading по их ТИПУ, а не по конкретному классу
датчика, поэтому датчик легко заменить:

  * DepthCamera  -> SilhouetteReading
  * RGBCamera    -> RGBReading (без mask/depth)
  * LaserProfiler-> HeightmapReading
"""
from .base import (
    HeightmapReading,
    RGBReading,
    Reading,
    Sensor,
    SilhouetteReading,
    WorldState,
    build_default_rig,
    build_rgb_rig,
)
from .camera import DepthCamera
from .laser import LaserProfiler
from .rgb import RGBCamera

__all__ = [
    "Sensor",
    "Reading",
    "SilhouetteReading",
    "HeightmapReading",
    "RGBReading",
    "WorldState",
    "DepthCamera",
    "RGBCamera",
    "LaserProfiler",
    "build_default_rig",
    "build_rgb_rig",
]
