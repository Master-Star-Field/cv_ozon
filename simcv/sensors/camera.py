"""Эталонный датчик силуэта для проверки визуальной оболочки.

Модель камеры-обскуры с реальными внутренними параметрами (см. `CameraConfig`). Силуэт
считается аналитически — растеризацией спроецированных треугольников меша, без
OpenGL. Для реконструкции силуэт достаточно снимать в пониженном разрешении
(параметр `carve_width`), что многократно ускоряет проекцию и вырезание пространства.

Замена на RGB-датчик: достаточно другого способа получить маску (например,
цветовой сегментацией) — тип показания `SilhouetteReading` и интерфейс те же.
"""
from __future__ import annotations

import cv2
import numpy as np
import trimesh

from .base import Sensor, SilhouetteReading, WorldState


def look_at_extrinsics(
    position, target, up=(0.0, 0.0, 1.0)
) -> np.ndarray:
    """Матрица [R|t] из мировой системы в систему камеры OpenCV."""
    pos = np.asarray(position, float)
    tgt = np.asarray(target, float)
    up = np.asarray(up, float)

    z = tgt - pos
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    nx = np.linalg.norm(x)
    if nx < 1e-9:  # up параллелен оси — берём запасной вектор
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
        nx = np.linalg.norm(x)
    x /= nx
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)      # из мира в камеру
    t = -R @ pos
    return np.concatenate([R, t[:, None]], axis=1)


class DepthCamera(Sensor):
    def __init__(self, cfg, noise_cfg=None, carve_width: int = 1224):
        self.cfg = cfg
        self.name = cfg.name
        self.noise = noise_cfg
        # понижающий коэффициент разрешения для силуэта
        self.scale = carve_width / cfg.width_px
        self.W = int(round(cfg.width_px * self.scale))
        self.H = int(round(cfg.height_px * self.scale))
        # Внутренние параметры в пониженном разрешении.
        K = cfg.K.copy()
        K[0, 0] *= self.scale
        K[1, 1] *= self.scale
        K[0, 2] *= self.scale
        K[1, 2] *= self.scale
        self.K = K
        self.Rt = look_at_extrinsics(cfg.position, cfg.look_at, cfg.up)
        self.P = self.K @ np.vstack([self.Rt, [0, 0, 0, 1]])[:3]

    def project(self, pts_world: np.ndarray):
        """Проецирует мировые точки (N,3) -> (пиксели (N,2), глубина zc (N,))."""
        Xc = (self.Rt[:, :3] @ pts_world.T + self.Rt[:, 3:4]).T  # (N,3)
        zc = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * Xc[:, 0] / zc + self.K[0, 2]
            v = self.K[1, 1] * Xc[:, 1] / zc + self.K[1, 2]
        return np.stack([u, v], axis=1), zc

    def capture(self, world: WorldState) -> SilhouetteReading:
        mesh = world.mesh
        uv, zc = self.project(mesh.vertices)
        mask = np.zeros((self.H, self.W), dtype=np.uint8)

        faces = mesh.faces
        # Бинарная проекция непрозрачной поверхности — объединение проекций ВСЕХ
        # треугольников перед камерой. Отсечение обратных граней здесь неверно:
        # полноценного буфера глубины нет, а нормали импортированных STL могут иметь
        # разную ориентацию. Из-за этого прежний код создавал сотни ложных дыр
        # в силуэтах коробов и бутылок и затем вырезал их из оболочки.
        in_front = zc > 1e-6
        good = in_front[faces].all(axis=1)
        tris = uv[faces[good]]  # (M,3,2)
        if len(tris):
            # Один fillPoly со множеством перекрывающихся треугольников может
            # использовать правило чётности сложного контура и создавать
            # ложные дырки. Каждый треугольник явно объединяем с маской.
            for tri in np.round(tris).astype(np.int32):
                cv2.fillConvexPoly(mask, tri, color=1)

        # эмуляция огрубления сегментации
        if self.noise is not None and getattr(self.noise, "enable", False):
            d = int(getattr(self.noise, "silhouette_dilate_px", 0))
            if d > 0:
                mask = cv2.dilate(mask, np.ones((d, d), np.uint8))

        # Вероятность товара с p=0.5 на границе. Для синтетического
        # сенсора он выводится из геометрического силуэта; реальный адаптер
        # может передать сюда вероятность от сегментации по фону.
        sigma_px = max(
            float(getattr(self.noise, "silhouette_soft_sigma_px", 1.0)), 1e-3
        )
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        outside = cv2.distanceTransform(
            1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        signed = (inside - outside) / sigma_px
        foreground_probability = np.empty_like(signed, dtype=np.float32)
        positive = signed >= 0.0
        foreground_probability[positive] = 1.0 / (
            1.0 + np.exp(-signed[positive])
        )
        exp_signed = np.exp(signed[~positive])
        foreground_probability[~positive] = exp_signed / (1.0 + exp_signed)

        return SilhouetteReading(
            mask=mask.astype(bool),
            P=self.P,
            K=self.K,
            Rt=self.Rt,
            cam_position=np.asarray(self.cfg.position, float),
            size=(self.W, self.H),
            name=self.name,
            foreground_probability=foreground_probability,
            boundary_sigma_px=sigma_px,
        )
