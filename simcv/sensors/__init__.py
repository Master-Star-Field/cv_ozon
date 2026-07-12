"""Пигируемые датчики за общим интерфейсом.

Каждый датчик реализует Sensor.capture(world) -> Reading. Реконструкция
(simcv.reconstruct) потребляет Reading по их ТИПУ, а не по конкретному классу
датчика, поэтому датчик легко заменить:

  * DepthCamera  -> SilhouetteReading (+ опц. глубина)
  * LaserProfiler-> HeightmapReading
  * (пример) RGBCamera по цветовой сегментации тоже вернёт SilhouetteReading
    и подключится к той же реконструкции без изменений.
"""
from .base import (
    HeightmapReading,
    Reading,
    Sensor,
    SilhouetteReading,
    WorldState,
    build_default_rig,
)
from .camera import DepthCamera
from .laser import LaserProfiler

__all__ = [
    "Sensor",
    "Reading",
    "SilhouetteReading",
    "HeightmapReading",
    "WorldState",
    "DepthCamera",
    "LaserProfiler",
    "build_default_rig",
]
