"""Лазер-профилометр как датчик (2.5D карта высот верхней поверхности).

Физически: линия лазера поперёк ленты + камера триангуляции сверху; по мере
движения объекта (скорость ленты) накапливаются поперечные профили. Результат
эквивалентен ортографической карте высот верхней поверхности, снятой сверху,
с разрешением вдоль ленты = speed*dt. Поэтому карта считается прямой
растеризацией верхней грани меша (z-буфер сверху) — быстро и без OpenGL.

Ограничение (намеренное и реалистичное): лазер видит только ВЕРХ, не видит
боков и подрезов — это компенсируется силуэтами камер при space carving.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage

from .base import HeightmapReading, Sensor, WorldState


def top_heightmap_sampled(
    mesh: trimesh.Trimesh, xs: np.ndarray, ys: np.ndarray,
    samples_per_cell: float = 8.0, min_samples: int = 50_000,
) -> np.ndarray:
    """Быстрая карта высот через выборку точек поверхности + scatter-max.

    Вместо цикла по граням (медленно на плотных мешах) равномерно сэмплируем
    точки поверхности и в каждую ячейку сетки кладём МАКСИМАЛЬНУЮ высоту — это
    автоматически даёт верхнюю огибающую (нижние грани перекрываются верхними).
    Полностью векторизовано, время не зависит от числа граней.
    """
    nx, ny = len(xs), len(ys)
    dx = xs[1] - xs[0] if nx > 1 else 1.0
    dy = ys[1] - ys[0] if ny > 1 else 1.0
    x0, y0 = xs[0], ys[0]

    n_cells = nx * ny
    N = max(min_samples, int(samples_per_cell * n_cells))
    try:
        pts = mesh.sample(N)
    except Exception:
        pts = mesh.vertices
    # добавляем вершины, чтобы гарантированно захватить крайние точки габарита
    pts = np.vstack([np.asarray(pts), mesh.vertices])

    ix = np.clip(np.round((pts[:, 0] - x0) / dx).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.round((pts[:, 1] - y0) / dy).astype(np.int64), 0, ny - 1)
    Z = np.full((ny, nx), -np.inf, dtype=float)
    np.maximum.at(Z, (iy, ix), pts[:, 2])

    # закрываем одиночные дыры внутри футпринта (nan-max по окрестности 3×3)
    holes = np.isinf(Z)
    if holes.any():
        filled = ndimage.grey_dilation(np.where(holes, -np.inf, Z), size=3)
        Z = np.where(holes, filled, Z)
    Z[np.isinf(Z)] = np.nan
    return Z


def top_heightmap(
    mesh: trimesh.Trimesh, xs: np.ndarray, ys: np.ndarray, up_only: bool = True
) -> np.ndarray:
    """Карта высот верхней поверхности (ny, nx) в узлах сетки xs×ys.

    Ортографический z-буфер сверху: для каждого треугольника в пределах его
    bbox интерполируется z и берётся максимум. Точки без объекта = NaN.

    up_only: лазер сверху видит только грани, обращённые вверх (normal_z>0);
    отбрасывание нижних граней и физически корректно, и вдвое быстрее.
    """
    nx, ny = len(xs), len(ys)
    Z = np.full((ny, nx), -np.inf, dtype=float)
    V = mesh.vertices
    F = mesh.faces
    if up_only:
        F = F[mesh.face_normals[:, 2] > 0.0]
    dx = xs[1] - xs[0] if nx > 1 else 1.0
    dy = ys[1] - ys[0] if ny > 1 else 1.0
    x0, y0 = xs[0], ys[0]

    for tri in F:
        p = V[tri]
        pminx, pminy = p[:, 0].min(), p[:, 1].min()
        pmaxx, pmaxy = p[:, 0].max(), p[:, 1].max()
        i0 = max(int(np.floor((pminx - x0) / dx)), 0)
        i1 = min(int(np.ceil((pmaxx - x0) / dx)) + 1, nx)
        j0 = max(int(np.floor((pminy - y0) / dy)), 0)
        j1 = min(int(np.ceil((pmaxy - y0) / dy)) + 1, ny)
        if i0 >= i1 or j0 >= j1:
            continue
        gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1])
        # барицентрические координаты
        (ax, ay), (bx, by), (cx, cy) = p[:, :2]
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / det
        l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / det
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not inside.any():
            continue
        z = l1 * p[0, 2] + l2 * p[1, 2] + l3 * p[2, 2]
        sub = Z[j0:j1, i0:i1]
        np.maximum(sub, np.where(inside, z, -np.inf), out=sub)

    Z[np.isneginf(Z)] = np.nan
    return Z


class LaserProfiler(Sensor):
    def __init__(self, cfg, noise_cfg=None, grid_step: float = 2.0):
        self.cfg = cfg
        self.name = cfg.name
        self.noise = noise_cfg
        self.grid_step = grid_step

    def capture(self, world: WorldState) -> HeightmapReading:
        mesh = world.mesh
        lo, hi = mesh.bounds
        step = self.grid_step
        xs = np.arange(lo[0], hi[0] + step, step)
        ys = np.arange(lo[1], hi[1] + step, step)
        Z = top_heightmap_sampled(mesh, xs, ys)

        if self.noise is not None and getattr(self.noise, "enable", False):
            std = float(getattr(self.noise, "laser_std_mm", 0.0))
            if std > 0:
                m = ~np.isnan(Z)
                Z[m] += np.random.normal(0.0, std, size=m.sum())

        return HeightmapReading(height=Z, x_coords=xs, y_coords=ys, name=self.name)
