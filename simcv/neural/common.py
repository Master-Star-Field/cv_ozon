"""Мост «выход сети → Estimate»: единый формат B/C/D + dims + K для всех методов.

Все нейро-методы сводят свой результат к `simcv.estimate.Estimate`, поэтому
раннеры/валидация одинаковы. Габариты и K берутся из выхода сети (облако точек /
реконструкция), НЕ из лазера.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .. import classify, estimate as est_mod, geometry, reconstruct
from ..estimate import Estimate
from ..reconstruct import Reconstruction
from ..sensors.base import HeightmapReading, SilhouetteReading


def make_estimate(aabb, max_K, is_round, obb=None, axis_runs=None) -> Estimate:
    """Собирает Estimate из готовых габаритов и K (для normals/tripo)."""
    aabb = np.asarray(aabb, float)
    if obb is None:
        obb = np.sort(aabb)[::-1]
    effective_K = max_K if is_round else min(max_K, geometry.K_THRESHOLD)
    dec = classify.classify(aabb, effective_K)
    return Estimate(aabb_dims=aabb, obb_dims=np.asarray(obb, float),
                    max_K=float(max_K), is_round=bool(is_round),
                    decision=dec, axis_runs=list(axis_runs or []))


def reconstruction_from_points(points: np.ndarray, voxel: float = 4.0,
                               margin: float = 6.0, fill: bool = True) -> Reconstruction:
    """Воксельная заполненность из облака точек (поверхностного).

    fill=True — морфологически закрывает оболочку в СОЛИДНЫЙ объём
    (`binary_fill_holes` по каждому срезу вдоль трёх осей), чтобы срезы были
    замкнутыми контурами, а не дугами. Для облаков с многоракурсным покрытием
    боковой поверхности этого достаточно; частичные пропуски не критичны для
    критерия K (отверстия дозаполняются в geometry).
    """
    pts = np.asarray(points, float)
    if len(pts) == 0:
        return Reconstruction(origin=np.zeros(3), voxel=voxel,
                              occ=np.zeros((1, 1, 1), bool), points=pts)
    lo = pts.min(0) - margin
    hi = pts.max(0) + margin
    dims = np.maximum(np.ceil((hi - lo) / voxel).astype(int) + 1, 1)
    nx, ny, nz = (int(dims[0]), int(dims[1]), int(dims[2]))
    idx = np.floor((pts - lo) / voxel).astype(int)
    idx = np.clip(idx, 0, [nx - 1, ny - 1, nz - 1])
    occ = np.zeros((nx, ny, nz), dtype=bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    if fill:
        occ = ndimage.binary_closing(occ, iterations=1)
        # заполняем интерьер по срезам вдоль каждой оси и объединяем (устойчивее,
        # чем один 3D fill, если оболочка местами разомкнута)
        filled = np.zeros_like(occ)
        for axis in range(3):
            f = np.zeros_like(occ)
            for i in range(occ.shape[axis]):
                sl = np.take(occ, i, axis=axis)
                fi = ndimage.binary_fill_holes(sl)
                np.moveaxis(f, axis, 0)[i] = fi
            filled |= f
        occ = filled

    ci, cj, ck = np.where(occ)
    centers = (np.stack([ci, cj, ck], axis=1) + 0.5) * voxel + lo \
        if len(ci) else np.zeros((0, 3))
    return Reconstruction(origin=lo, voxel=voxel, occ=occ, points=centers)


def estimate_from_points(points: np.ndarray, voxel: float = 4.0,
                         max_slices_per_axis: int = 40) -> Estimate:
    """Полная оценка (dims + K + категория) из облака точек через estimate.estimate.

    Габариты — из OBB облака (не из лазера). Форму считаем только если объект
    проходит по габаритам (приоритет габаритов, как в основном пайплайне).
    """
    pts = np.asarray(points, float)
    if len(pts) < 8:
        return make_estimate(np.zeros(3), 0.0, False)
    aabb = est_mod._obb_dims(pts)  # OBB облака как оценка габаритов
    size_ok, _ = classify.size_fits(aabb)
    recon = reconstruction_from_points(pts, voxel=voxel, fill=size_ok)
    est = est_mod.estimate(recon, heightmap=None, do_roundness=size_ok,
                           max_slices_per_axis=max_slices_per_axis)
    # габариты берём из OBB облака (точнее для вытянутых тел, чем AABB вокселей)
    est.aabb_dims = aabb
    est.decision = classify.classify(
        aabb, est.max_K if est.is_round else min(est.max_K, geometry.K_THRESHOLD))
    return est


def silhouette_from_view(view, bright_thresh: int = 40) -> SilhouetteReading:
    """Силуэт объекта из RGB-рендера (объект на тёмном фоне) — камера-only.

    Маска = яркие пиксели (объект серый на почти чёрном фоне). Матрица проекции
    P (world->pixel) строится из интринсик/экстринсик рендера.
    """
    W, H = view.size
    gray = view.rgb.mean(axis=2)
    mask = gray > bright_thresh
    R_wc = view.R_cw.T
    t = -R_wc @ view.position
    Rt = np.hstack([R_wc, t[:, None]])          # (3,4) world->cam
    P = view.K @ Rt                              # (3,4) world->pixel
    return SilhouetteReading(mask=mask, P=P, K=view.K, Rt=Rt,
                             cam_position=view.position, size=(W, H),
                             name=view.name)


def heightmap_from_points(points: np.ndarray, grid_step: float = 3.0
                          ) -> HeightmapReading:
    """Карта высот (top-down max-z) из облака точек — «обучаемый лазер» из камер."""
    pts = np.asarray(points, float)
    lo = pts.min(0); hi = pts.max(0)
    xs = np.arange(lo[0], hi[0] + grid_step, grid_step)
    ys = np.arange(lo[1], hi[1] + grid_step, grid_step)
    H = np.full((len(ys), len(xs)), np.nan)
    ix = np.clip(((pts[:, 0] - xs[0]) / grid_step).astype(int), 0, len(xs) - 1)
    iy = np.clip(((pts[:, 1] - ys[0]) / grid_step).astype(int), 0, len(ys) - 1)
    # max z в каждой ячейке
    order = np.argsort(pts[:, 2])
    H[iy[order], ix[order]] = pts[order, 2]
    return HeightmapReading(height=H, x_coords=xs, y_coords=ys, name="depth_top")


def _footprint_heightmap(top_view, z_max: float = 500.0, grid_step: float = 3.0
                         ) -> HeightmapReading:
    """Плоская карта высот на z_max над XY-футпринтом (лучи силуэта верхней камеры
    до плоскости ленты z=0). Служит объёмными границами для space carving —
    силуэты боковых камер сами вырежут истинную форму/высоту.
    """
    W, H = top_view.size
    gray = top_view.rgb.mean(axis=2)
    vs, us = np.where(gray > 40)
    K, Rcw, pos = top_view.K, top_view.R_cw, top_view.position
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dir_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=1)
    dir_world = dir_cam @ Rcw.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -pos[2] / dir_world[:, 2]
    hit = pos[None, :] + t[:, None] * dir_world
    hit = hit[np.isfinite(t) & (t > 0)]
    if len(hit) == 0:
        hit = np.zeros((1, 3))
    lo = hit.min(0)[:2] - grid_step; hi = hit.max(0)[:2] + grid_step
    xs = np.arange(lo[0], hi[0] + grid_step, grid_step)
    ys = np.arange(lo[1], hi[1] + grid_step, grid_step)
    Hgt = np.full((len(ys), len(xs)), np.nan)
    ix = np.clip(((hit[:, 0] - xs[0]) / grid_step).astype(int), 0, len(xs) - 1)
    iy = np.clip(((hit[:, 1] - ys[0]) / grid_step).astype(int), 0, len(ys) - 1)
    Hgt[iy, ix] = z_max
    return HeightmapReading(height=Hgt, x_coords=xs, y_coords=ys, name="footprint")


def silhouette_recon(views, voxel: float = 3.0, z_max: float = 500.0,
                     top_name: str = "top") -> Reconstruction:
    """Метрический visual hull ТОЛЬКО из силуэтов камер (без глубины)."""
    top = next((v for v in views if v.name == top_name), views[-1])
    hm = _footprint_heightmap(top, z_max=z_max)
    sils = [silhouette_from_view(v) for v in views]
    return reconstruct.visual_hull(sils + [hm], voxel=voxel, margin=8.0)


def estimate_from_recon(recon, heightmap=None) -> Estimate:
    """Estimate из готовой воксельной реконструкции (габариты из объёма + K)."""
    aabb = recon.dims if heightmap is None else est_mod.dims_from_heightmap(heightmap)
    size_ok, _ = classify.size_fits(aabb)
    est = est_mod.estimate(recon, heightmap=heightmap, do_roundness=size_ok,
                           max_slices_per_axis=40)
    est.aabb_dims = aabb
    est.decision = classify.classify(
        aabb, est.max_K if est.is_round else min(est.max_K, geometry.K_THRESHOLD))
    return est


def estimate_via_silhouettes(views, voxel: float = 3.0, z_max: float = 500.0,
                             top_name: str = "top") -> Estimate:
    """Метрическая оценка ТОЛЬКО из силуэтов камер (без глубины).

    Надёжный «камерный» бэкбон: силуэты + известные позы камер + плоскость ленты
    восстанавливают метрический объём (visual hull). Ловит круг в т.ч. у лежащих
    тел (силуэт даёт полный контур). Габариты и K — из этого объёма.
    """
    recon = silhouette_recon(views, voxel=voxel, z_max=z_max, top_name=top_name)
    return estimate_from_recon(recon)


def estimate_via_hull(views, depths, voxel: float = 3.0,
                      grid_step: float = 3.0) -> Estimate:
    """Оценка через visual hull: силуэты камер + карта высот из NN-глубины.

    Это «замена лазера»: heightmap строится из предсказанной глубины (не лазер),
    а силуэты — из RGB. Дальше — штатные reconstruct.visual_hull + estimate,
    что даёт корректную детекцию круга в т.ч. у ЛЕЖАЩИХ цилиндров/бутылок
    (силуэт ловит полный круглый контур, недоступный поверхностной глубине).
    """
    fused = np.concatenate([v.backproject(d) for v, d in zip(views, depths)
                            if d is not None and np.isfinite(d).any()])
    hm = heightmap_from_points(fused, grid_step=grid_step)
    sils = [silhouette_from_view(v) for v in views]
    readings = sils + [hm]

    aabb = est_mod.dims_from_heightmap(hm)
    size_ok, _ = classify.size_fits(aabb)
    recon = reconstruct.visual_hull(readings, voxel=voxel if size_ok else voxel * 2,
                                    margin=8.0)
    est = est_mod.estimate(recon, heightmap=hm, do_roundness=size_ok,
                           max_slices_per_axis=40)
    return est


def estimate_from_mesh(mesh) -> Estimate:
    """Estimate из реконструированного меша (TripoSR) через эталонный analyze_mesh."""
    from .. import groundtruth
    gt = groundtruth.analyze_mesh(mesh, n_slices=48)
    return make_estimate(gt.aabb_dims, gt.max_K, gt.is_round, obb=gt.obb_dims)
