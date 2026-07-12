"""Реконструкция объёма объекта из показаний датчиков (visual hull).

Слияние:
  * силуэты камер  -> space carving (боковая огибающая),
  * карта высот лазера -> ограничение сверху (точная верхняя поверхность).

Результат — воксельная заполненность + облако точек «оценённого» объекта,
которое показывается во втором окне и используется для оценки габаритов/формы.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .sensors.base import HeightmapReading, Reading, SilhouetteReading


@dataclass
class Reconstruction:
    origin: np.ndarray          # (3,) мировые координаты угла сетки (min)
    voxel: float                # размер вокселя, мм
    occ: np.ndarray             # (nx, ny, nz) bool заполненность
    points: np.ndarray          # (M, 3) центры занятых вокселей (мир)

    @property
    def dims(self) -> np.ndarray:
        if len(self.points) == 0:
            return np.zeros(3)
        return self.points.max(0) - self.points.min(0)


def _split(readings: list[Reading]):
    sils = [r for r in readings if isinstance(r, SilhouetteReading)]
    hms = [r for r in readings if isinstance(r, HeightmapReading)]
    return sils, hms


def visual_hull(
    readings: list[Reading], voxel: float = 2.0, margin: float = 10.0
) -> Reconstruction:
    sils, hms = _split(readings)
    if not hms:
        raise ValueError("Нужна хотя бы одна карта высот (лазер) для габаритов XY/Z")
    hm = hms[0]

    # Границы объёма: XY — из футпринта лазера, Z — от ленты до макс. высоты.
    H = hm.height
    valid = ~np.isnan(H)
    if not valid.any():
        raise ValueError("Пустая карта высот")
    xs, ys = hm.x_coords, hm.y_coords
    xi = np.where(valid.any(axis=0))[0]
    yi = np.where(valid.any(axis=1))[0]
    x0, x1 = xs[xi[0]] - margin, xs[xi[-1]] + margin
    y0, y1 = ys[yi[0]] - margin, ys[yi[-1]] + margin
    z0, z1 = 0.0, float(np.nanmax(H)) + margin

    gx = np.arange(x0, x1 + voxel, voxel)
    gy = np.arange(y0, y1 + voxel, voxel)
    gz = np.arange(z0, z1 + voxel, voxel)
    nx, ny, nz = len(gx), len(gy), len(gz)

    # интерполятор высоты (nan вне объекта)
    interp = RegularGridInterpolator(
        (ys, xs), H, bounds_error=False, fill_value=np.nan
    )
    GY, GX = np.meshgrid(gy, gx, indexing="ij")           # (ny, nx)
    Htop = interp(np.stack([GY.ravel(), GX.ravel()], axis=1)).reshape(ny, nx)
    footprint = ~np.isnan(Htop)                            # (ny, nx)
    Htop_f = np.where(footprint, Htop, -np.inf)

    # extrusion под верхней поверхностью: occ[x,y,z] = z <= Htop(x,y)
    occ = np.zeros((nx, ny, nz), dtype=bool)
    Z3 = gz[None, None, :]
    top = Htop_f.T[:, :, None]                             # (nx, ny, 1)
    fp = footprint.T[:, :, None]                           # (nx, ny, 1)
    occ = fp & (Z3 <= top + voxel)

    # space carving силуэтами камер — только по УЖЕ занятым вокселям (экономия
    # памяти и времени: проецируем не всю сетку, а лишь кандидатов из extrusion).
    if sils:
        idx = np.argwhere(occ)  # (M, 3) индексы i,j,k занятых вокселей
        if len(idx):
            centers = np.stack(
                [gx[idx[:, 0]], gy[idx[:, 1]], gz[idx[:, 2]]], axis=1
            ).astype(np.float32)
            centers += voxel * 0.5
            keep = np.ones(len(centers), dtype=bool)
            hom = np.concatenate(
                [centers, np.ones((len(centers), 1), np.float32)], axis=1
            )
            for s in sils:
                uvw = (s.P.astype(np.float32) @ hom.T).T
                zc = uvw[:, 2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = np.round(uvw[:, 0] / zc).astype(np.int32)
                    v = np.round(uvw[:, 1] / zc).astype(np.int32)
                W, Hh = s.size
                inb = (zc > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < Hh)
                inside = np.zeros(len(centers), dtype=bool)
                inside[inb] = s.mask[v[inb], u[inb]]
                keep &= inside
            occ = np.zeros_like(occ)
            kept = idx[keep]
            occ[kept[:, 0], kept[:, 1], kept[:, 2]] = True

    ci, cj, ck = np.where(occ)
    pts = np.stack(
        [gx[ci], gy[cj], gz[ck]], axis=1
    ) + voxel * 0.5 if len(ci) else np.zeros((0, 3))

    return Reconstruction(
        origin=np.array([x0, y0, z0]), voxel=voxel, occ=occ, points=pts
    )
