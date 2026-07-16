"""B3. Признак «тело вращения» по нормалям поверхности (DSINE / из глубины).

Идея (пример пользователя — DSINE): у тела вращения нормали поверхности
перпендикулярны оси и «разворачиваются» на 360° вокруг неё. Скор круглости:
находим ось a, к которой нормали максимально перпендикулярны (|n·a|→0), и
измеряем азимутальное покрытие нормалей в плоскости ⟂ a. Полное покрытие ~360° +
малое |n·a| ⇒ тело вращения ⇒ круг в сечении.

Бэкенды нормалей:
- "pca"      — нормали из облака точек (локальный PCA); облако — из NN-глубины
               (Depth Anything, кэш) или силуэтного каркаса. Работает офлайн.
- "dsine"/"marigold" — предобученные карты нормалей (нужны веса, см.
               scripts/neural/fetch_weights.py). Подключаются тем же скорером.

Габариты — из силуэтного каркаса; round/not — из скорера нормалей.
"""
from __future__ import annotations

import numpy as np

from . import common, render


def normals_from_points(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Нормали облака через локальный PCA (наименьшая собственная ось соседства)."""
    from scipy.spatial import cKDTree
    pts = np.asarray(points, float)
    if len(pts) < k + 1:
        return np.zeros_like(pts)
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=k)
    nbr = pts[idx]                                  # (N, k, 3)
    c = nbr - nbr.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", c, c) / k
    w, v = np.linalg.eigh(cov)                      # возр. по собств. значениям
    n = v[:, :, 0]                                  # ось наименьшей дисперсии
    # ориентируем наружу от центра масс
    d = pts - pts.mean(0)
    flip = np.einsum("ni,ni->n", n, d) < 0
    n[flip] *= -1
    return n


def revolution_score(points: np.ndarray, normals: np.ndarray,
                     n_axes: int = 200, cover_bins: int = 36):
    """Скор тела вращения по нормалям.

    Возвращает (is_round, score, axis). score∈[0,1] — доля покрытых азимутальных
    секторов у лучшей оси при условии перпендикулярности нормалей оси.
    """
    pts = np.asarray(points, float); n = np.asarray(normals, float)
    if len(n) < 32:
        return False, 0.0, np.array([0, 0, 1.0])
    nn = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    # кандидаты осей: равномерно по полусфере (Фибоначчи)
    i = np.arange(n_axes) + 0.5
    phi = np.arccos(1 - i / n_axes)                 # 0..pi/2 (полусфера)
    theta = np.pi * (1 + 5 ** 0.5) * i
    axes = np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
    best = (0.0, axes[0])
    for a in axes:
        perp = np.abs(nn @ a)                        # |n·a|; мало у тела вращения
        m = perp < 0.25                              # нормали ~⟂ оси
        if m.sum() < 0.4 * len(nn):
            continue
        # азимут нормали в плоскости ⟂ a
        e1 = np.cross(a, [1, 0, 0.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(a, [0, 1, 0.0])
        e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
        ang = np.arctan2(nn[m] @ e2, nn[m] @ e1)
        bins = np.floor((ang + np.pi) / (2 * np.pi) * cover_bins).astype(int) % cover_bins
        cover = len(np.unique(bins)) / cover_bins
        if cover > best[0]:
            best = (cover, a)
    score, axis = best
    return score > 0.85, float(score), axis


def estimate_mesh(mesh, device="cuda", backend="pca", n_side=6,
                  width=384, height=384, voxel=3.0):
    """Estimate (камера-only): нормали -> признак тела вращения."""
    views = render.conveyor_rig(mesh, n_side=n_side, elevation_deg=16,
                                width=width, height=height)
    recon = common.silhouette_recon(views, voxel=voxel)
    aabb = recon.dims
    size_ok, _ = common.classify.size_fits(aabb)
    if not size_ok:
        return common.make_estimate(aabb, 0.0, False)

    # облако точек + нормали.
    #   "dsine"     — ПРЕДОБУЧЕННЫЕ нормали DSINE (per-pixel) + позиции из глубины;
    #   "pca"       — нормали из силуэтного каркаса локальным PCA (офлайн);
    #   "depth_pca" — PCA-нормали по облаку из NN-глубины (Depth Anything).
    pts = recon.points
    normals = None
    if backend == "dsine":
        try:
            pts, normals = _dsine_cloud(views, device)
        except Exception as e:  # noqa: BLE001
            print(f"  [normals] DSINE недоступен ({type(e).__name__}: {e}); PCA по каркасу")
            pts, normals = recon.points, None
    elif backend == "depth_pca":
        try:
            from . import depth
            pts = depth.depth_pointcloud(mesh, device=device, n_side=n_side,
                                         width=width, height=height)
        except Exception:
            pts = recon.points

    if normals is None:
        normals = normals_from_points(pts)
    is_round, score, _ = revolution_score(pts, normals)
    # согласованность с порогом classify: round -> строго >0.8, иначе -> <=0.8
    if is_round:
        max_K = float(np.clip(0.81 + (score - 0.85) / 0.15 * 0.18, 0.81, 0.99))
    else:
        max_K = float(np.clip(0.4 + 0.45 * score, 0.0, 0.79))
    return common.make_estimate(aabb, max_K=max_K, is_round=is_round)


def _dsine_cloud(views, device):
    """Облако точек + нормали DSINE: per-pixel нормали сети + позиции из глубины.

    DSINE даёт нормали в системе камеры (по реальным интринсикам рендера); глубина
    рендера служит только для расстановки точек в 3D. Нормали переводятся в мир.
    Возвращает (points (N,3), normals (N,3)).
    """
    from . import dsine_backend
    pts_all, nrm_all = [], []
    for v in views:
        gray = v.rgb.mean(axis=2)
        d = v.depth
        valid = np.isfinite(d) & (d > 0) & (gray > 40)
        if valid.sum() < 50:
            continue
        nmap = dsine_backend.infer_normals(v.rgb, v.K, device)   # (H,W,3) cam frame
        vs, us = np.where(valid)
        z = d[vs, us].astype(np.float64)
        fx, fy, cx, cy = v.K[0, 0], v.K[1, 1], v.K[0, 2], v.K[1, 2]
        pcam = np.stack([(us - cx) / fx * z, (vs - cy) / fy * z, z], axis=1)
        pts_all.append(v.position[None, :] + pcam @ v.R_cw.T)
        ncam = nmap[vs, us].astype(np.float64)
        nrm_all.append(ncam @ v.R_cw.T)                          # cam -> world
    if not pts_all:
        raise RuntimeError("DSINE: пустое облако")
    return np.concatenate(pts_all), np.concatenate(nrm_all)
