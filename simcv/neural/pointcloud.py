"""B4. Классификатор формы по облаку точек (PointNet) — round / not_round.

Полностью офлайн (обучается на СИНТЕТИЧЕСКИХ телах, метки — эталонным
`analyze_mesh`, self-labeling из плана). Инференс — камера-only: облако точек
берётся из силуэтного visual hull (`common.silhouette_recon`), тот же тип данных
(центры занятых вокселей солидного объёма), что и при обучении → нет
train/test-рассинхрона. Габариты — из hull; round/not решает сеть.

Обучение: `python train_pointcloud.py`. Веса → simcv/neural/weights/pointnet.pt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import common, render

N_POINTS = 1024
WEIGHTS = Path(__file__).parent / "weights" / "pointnet.pt"
_NET = {"model": None, "device": None}


# --- модель ----------------------------------------------------------------

def build_model():
    import torch.nn as nn

    class PointNet(nn.Module):
        def __init__(self, k=2):
            super().__init__()
            self.mlp1 = nn.Sequential(
                nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
                nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
                nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
                nn.Dropout(0.3), nn.Linear(128, k),
            )

        def forward(self, x):            # x: (B, 3, N)
            f = self.mlp1(x)
            g = f.max(dim=2).values      # (B, 256) — симметричный пулинг
            return self.head(g)

    return PointNet()


# --- данные ----------------------------------------------------------------

def normalize_points(pts: np.ndarray, n: int = N_POINTS, seed=None) -> np.ndarray:
    """Центрирование + масштаб в единичную сферу + фикс. число точек (N, 3)."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(pts, float)
    if len(pts) == 0:
        return np.zeros((n, 3), np.float32)
    idx = rng.choice(len(pts), n, replace=len(pts) < n)
    p = pts[idx]
    p = p - p.mean(0)
    scale = np.linalg.norm(p, axis=1).max()
    if scale > 1e-6:
        p = p / scale
    return p.astype(np.float32)


def mesh_volume_points(mesh, pitch=None) -> np.ndarray:
    """Центры занятых вокселей солидного объёма (как в силуэтном hull на инференсе)."""
    if pitch is None:
        pitch = float(mesh.extents.max()) / 32.0
    try:
        vg = mesh.voxelized(pitch).fill()
        pts = np.asarray(vg.points, float)
        if len(pts) >= 16:
            return pts
    except Exception:
        pass
    return np.asarray(mesh.sample(2048), float)


def gen_synthetic(n_each=40, seed=0):
    """Генерирует синтетические тела; метка round/not — из analyze_mesh."""
    import trimesh
    from .. import groundtruth
    rng = np.random.default_rng(seed)
    out = []

    def add(m):
        m.apply_transform(trimesh.transformations.random_rotation_matrix())
        try:
            lab = int(groundtruth.analyze_mesh(m, n_slices=40).is_round)
        except Exception:
            return
        out.append((m, lab))

    for _ in range(n_each):
        r = rng.uniform(15, 80); h = rng.uniform(40, 300)
        add(trimesh.creation.cylinder(radius=r, height=h, sections=48))
        # коробки разных пропорций (важные негативы: кубы, вытянутые, плоские)
        add(trimesh.creation.box(extents=rng.uniform(30, 250, 3)))
        add(trimesh.creation.box(extents=[rng.uniform(150, 400), rng.uniform(120, 300),
                                          rng.uniform(30, 90)]))   # плоские (типа ЛанчБокс)
        add(trimesh.creation.box(extents=[rng.uniform(200, 400), rng.uniform(60, 200),
                                          rng.uniform(60, 200)]))  # вытянутые (типа Короб)
        add(trimesh.creation.icosphere(subdivisions=2, radius=rng.uniform(20, 120)))
        add(trimesh.creation.cone(radius=rng.uniform(20, 90), height=rng.uniform(40, 250), sections=40))
        # диск/тарелка
        add(trimesh.creation.cylinder(radius=rng.uniform(60, 130), height=rng.uniform(10, 30), sections=48))
        # n-угольная призма (n от 3 до 8: 3,4 -> не круг; 6,8 -> круг по K)
        ngon = int(rng.integers(3, 9))
        poly = trimesh.creation.cylinder(radius=rng.uniform(30, 90),
                                         height=rng.uniform(40, 200), sections=ngon)
        add(poly)
        # вытянутый эллипсоид
        sph = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        sph.apply_scale(rng.uniform(20, 120, 3))
        add(sph)
        # капсула (тело вращения)
        try:
            add(trimesh.creation.capsule(height=rng.uniform(40, 200), radius=rng.uniform(15, 60)))
        except Exception:
            pass
    return out


# --- инференс --------------------------------------------------------------

def _load_net(device):
    import torch
    if _NET["model"] is not None and _NET["device"] == device:
        return _NET["model"]
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"нет весов {WEIGHTS} — обучите: python train_pointcloud.py")
    model = build_model()
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    model.to(device).eval()
    _NET["model"], _NET["device"] = model, device
    return model


def predict_round(points: np.ndarray, device="cuda", n_votes: int = 8
                  ) -> tuple[bool, float]:
    """Классифицирует облако: (is_round, prob_round).

    Детерминированно и устойчиво: усредняем вероятность по n_votes фиксированным
    подвыборкам точек (иначе случайный сэмплинг даёт разный ответ у пограничных
    объектов). Сети скармливаем батч сразу.
    """
    import torch
    model = _load_net(device)
    batch = np.stack([normalize_points(points, seed=s) for s in range(n_votes)])
    x = torch.from_numpy(batch.transpose(0, 2, 1)).float().to(device)  # (V,3,N)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[:, 1].mean().item()
    return prob > 0.5, float(prob)


def estimate_mesh(mesh, device="cuda", n_side=6, width=384, height=384, voxel=3.0):
    """Estimate (камера-only): облако из силуэтного hull -> PointNet round/not."""
    views = render.conveyor_rig(mesh, n_side=n_side, elevation_deg=16,
                                width=width, height=height)
    recon = common.silhouette_recon(views, voxel=voxel)
    aabb = recon.dims
    size_ok, _ = common.classify.size_fits(aabb)
    if not size_ok:                        # приоритет габаритов -> C
        return common.make_estimate(aabb, 0.0, False)
    is_round, prob = predict_round(recon.points, device=device)
    # maxK как «уверенность формы» (для отчёта). Гарантируем согласованность с
    # порогом classify: round -> строго >0.8, иначе -> <=0.8.
    if is_round:
        max_K = float(np.clip(0.82 + 0.34 * (prob - 0.5), 0.81, 0.99))
    else:
        max_K = float(np.clip(0.8 * (prob / 0.5), 0.0, 0.79))
    return common.make_estimate(aabb, max_K=max_K, is_round=is_round, obb=None)
