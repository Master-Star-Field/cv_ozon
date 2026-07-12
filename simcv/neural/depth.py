"""B1. Метрическая глубина (Depth Anything V2) — «обучаемый лазер» из камер.

Пайплайн (только камеры, без лазера):
1. Рендер кольца боковых видов + вид сверху (`render.conveyor_rig`).
2. Силуэты камер → метрический visual hull (надёжный каркас габаритов/формы;
   ловит круг в т.ч. у лежащих тел).
3. Depth Anything V2 предсказывает глубину ВЕРХНЕГО вида → карта высот верхней
   поверхности, масштабированная к высоте каркаса. Это прямая ЗАМЕНА лазера:
   карту высот теперь даёт сеть, а не лазер-профилометр. Она уточняет верхнюю
   поверхность и включает дуговую детекцию тел вращения (`heightmap_roundness`).

Если веса сети недоступны — метод корректно откатывается к силуэтному каркасу
(с явной пометкой) и остаётся камера-only.
"""
from __future__ import annotations

import numpy as np

from . import common, render
from ..sensors.base import HeightmapReading

_MODEL = {"pipe": None, "name": None}
DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def _load(device: str, model_name: str = DEFAULT_MODEL):
    if _MODEL["pipe"] is not None and _MODEL["name"] == model_name:
        return _MODEL["pipe"]
    from .hub import require_weights
    require_weights(model_name, "config.json")   # мгновенный fallback, если весов нет
    from transformers import pipeline
    dev = 0 if device == "cuda" else -1
    _MODEL["pipe"] = pipeline("depth-estimation", model=model_name, device=dev)
    _MODEL["name"] = model_name
    return _MODEL["pipe"]


def predict_depth(rgb: np.ndarray, pipe) -> np.ndarray:
    """Относительная глубина (disparity-like: больше = ближе) для RGB (H,W,3)."""
    from PIL import Image
    out = pipe(Image.fromarray(rgb))
    d = np.asarray(out["predicted_depth"].squeeze().cpu().numpy(), dtype=np.float32)
    # к размеру картинки, если модель отдала иной масштаб
    if d.shape != rgb.shape[:2]:
        import cv2
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return d


def _nn_top_heightmap(top_view, pipe, z_extent: float, grid_step: float = 3.0
                      ) -> HeightmapReading:
    """Карта высот верхней поверхности из предсказанной глубины верхнего вида.

    Глубину (disparity-like) линейно проецируем в диапазон высот [0, z_extent],
    XY-координаты берём лучами силуэта к плоскости ленты z=0. Масштаб высоты
    привязан к метрическому силуэтному каркасу (сеть даёт ФОРМУ поверхности).
    """
    W, H = top_view.size
    gray = top_view.rgb.mean(axis=2)
    mask = gray > 40
    d = predict_depth(top_view.rgb, pipe)
    vs, us = np.where(mask)
    dv = d[vs, us]
    if len(dv) == 0 or float(np.ptp(dv)) < 1e-6:
        world_z = np.full(len(dv), z_extent)
    else:
        world_z = z_extent * (dv - dv.min()) / (dv.max() - dv.min())

    K, Rcw, pos = top_view.K, top_view.R_cw, top_view.position
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dir_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us, float)], axis=1)
    dir_world = dir_cam @ Rcw.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -pos[2] / dir_world[:, 2]
    xy = pos[None, :2] + t[:, None] * dir_world[:, :2]

    lo = xy.min(0) - grid_step; hi = xy.max(0) + grid_step
    xs = np.arange(lo[0], hi[0] + grid_step, grid_step)
    ys = np.arange(lo[1], hi[1] + grid_step, grid_step)
    Hgt = np.full((len(ys), len(xs)), np.nan)
    ix = np.clip(((xy[:, 0] - xs[0]) / grid_step).astype(int), 0, len(xs) - 1)
    iy = np.clip(((xy[:, 1] - ys[0]) / grid_step).astype(int), 0, len(ys) - 1)
    order = np.argsort(world_z)                     # max-z в ячейку
    Hgt[iy[order], ix[order]] = world_z[order]
    return HeightmapReading(height=Hgt, x_coords=xs, y_coords=ys, name="nn_depth_top")


def estimate_mesh(mesh, device: str = "cuda", model_name: str = DEFAULT_MODEL,
                  n_side: int = 6, width: int = 384, height: int = 384,
                  voxel: float = 3.0):
    """Возвращает simcv.estimate.Estimate (только камеры)."""
    views = render.conveyor_rig(mesh, n_side=n_side, elevation_deg=16,
                                width=width, height=height)
    recon = common.silhouette_recon(views, voxel=voxel)
    z_extent = float(recon.points[:, 2].max()) if len(recon.points) else 100.0

    top = next((v for v in views if v.name == "top"), views[-1])
    try:
        pipe = _load(device, model_name)
        hm = _nn_top_heightmap(top, pipe, z_extent=z_extent)
        # roundness — с участием NN-глубины (карта высот + дуговая детекция тел
        # вращения); ГАБАРИТЫ берём из силуэтного каркаса (устойчивее, чем
        # шумная монокулярная глубина на синтетике — иначе плывут пороги 10/320).
        est = common.estimate_from_recon(recon, heightmap=hm)
        aabb = recon.dims
        est.aabb_dims = aabb
        est.decision = common.classify.classify(
            aabb, est.max_K if est.is_round else min(est.max_K, common.geometry.K_THRESHOLD))
    except Exception as e:  # noqa: BLE001 — нет весов/сети → каркас
        print(f"  [depth] нет модели ({type(e).__name__}: {e}); откат к силуэтному каркасу")
        est = common.estimate_from_recon(recon)
    return est


def depth_pointcloud(mesh, device: str = "cuda", model_name: str = DEFAULT_MODEL,
                     n_side: int = 6, width: int = 384, height: int = 384):
    """Слитое метрическое облако точек из NN-глубины всех видов (для B4).

    Масштаб глубины привязывается к силуэтному каркасу (метрика из геометрии
    камер), форма поверхности — от сети.
    """
    views = render.conveyor_rig(mesh, n_side=n_side, elevation_deg=16,
                                width=width, height=height)
    recon = common.silhouette_recon(views, voxel=3.0)
    ref = recon.points
    pipe = _load(device, model_name)
    clouds = []
    for v in views:
        gray = v.rgb.mean(axis=2)
        mask = gray > 40
        if mask.sum() < 20:
            continue
        d = predict_depth(v.rgb, pipe)
        dm = d.copy().astype(float)
        dm[~mask] = np.nan
        # к метрике: инвертируем disparity и грубо масштабируем по расстоянию камеры
        dist = float(np.linalg.norm(v.position - mesh.bounding_box.centroid))
        valid = np.isfinite(dm) & (dm > 1e-6)
        inv = np.full_like(dm, np.nan)
        inv[valid] = 1.0 / dm[valid]
        # нормируем так, чтобы медиана глубины ~ расстоянию до центра
        med = np.nanmedian(inv)
        if med and np.isfinite(med):
            inv *= dist / med
        clouds.append(v.backproject(inv))
    if not clouds:
        return ref
    P = np.concatenate(clouds)
    # оставляем точки вблизи метрического каркаса (отсекаем выбросы масштаба)
    lo, hi = ref.min(0) - 40, ref.max(0) + 40
    keep = np.all((P >= lo) & (P <= hi), axis=1)
    return P[keep] if keep.any() else ref
