"""B2. Одноракурсная 3D-реконструкция (TripoSR) → меш → эталонный анализатор.

Пайплайн: рендер одного вида → TripoSR восстанавливает полный меш (нормализован)
→ масштабируем к метрическому силуэтному каркасу (габариты из геометрии камер) →
прогоняем ШТАТНЫЙ `groundtruth.analyze_mesh` на реконструкции → Estimate.

Веса TripoSR (`stabilityai/TripoSR`) и пакет `tsr` нужны для реального инференса
(см. scripts/neural/fetch_weights.py). Без них метод корректно откатывается к
силуэтному каркасу (камера-only) с явной пометкой.
"""
from __future__ import annotations

import numpy as np

from . import common, render

REPO = "stabilityai/TripoSR"
_MODEL = {"model": None}


def _load(device):
    from .hub import require_weights
    require_weights(REPO, "config.yaml")
    if _MODEL["model"] is not None:
        return _MODEL["model"]
    from tsr.system import TSR  # пакет TripoSR (github stability-AI/TripoSR)
    m = TSR.from_pretrained(REPO, config_name="config.yaml",
                            weight_name="model.ckpt")
    m.to(device)
    _MODEL["model"] = m
    return m


def reconstruct_mesh(rgb, device):
    """RGB → trimesh (нормализованный масштаб TripoSR)."""
    from PIL import Image
    model = _load(device)
    scene = model([Image.fromarray(rgb)], device=device)
    meshes = model.extract_mesh(scene, resolution=256)
    return meshes[0]


def estimate_mesh(mesh, device="cuda", n_side=6, width=512, height=512, voxel=3.0):
    """Estimate (камера-only). Реконструкция масштабируется к силуэтному каркасу."""
    views = render.conveyor_rig(mesh, n_side=n_side, elevation_deg=16,
                                width=width, height=height)
    recon = common.silhouette_recon(views, voxel=voxel)
    hull_dims = np.sort(recon.dims)[::-1]

    front = views[0]
    try:
        import trimesh
        tmesh = reconstruct_mesh(front.rgb, device)
        # масштаб: подгоняем габариты реконструкции к каркасу (метрика из камер)
        ext = tmesh.extents
        s = float(np.median(hull_dims / np.maximum(np.sort(ext)[::-1], 1e-6)))
        tmesh.apply_scale(s)
        est = common.estimate_from_mesh(tmesh)
        # габариты — надёжнее из каркаса
        est.aabb_dims = recon.dims
        est.decision = common.classify.classify(
            recon.dims, est.max_K if est.is_round
            else min(est.max_K, common.geometry.K_THRESHOLD))
    except Exception as e:  # noqa: BLE001 — нет весов/пакета tsr → каркас
        print(f"  [tripo] TripoSR недоступен ({type(e).__name__}: {e}); откат к каркасу")
        est = common.estimate_from_recon(recon)
    return est
