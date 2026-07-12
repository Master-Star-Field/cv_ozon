"""Обёртка инференса DSINE (baegwangbin/DSINE, arch v02) — карты нормалей из RGB.

Загружает модель из локально склонированного репозитория DSINE (./DSINE) с весами
`camenduru/DSINE/dsine.pt` (кэш HF). Даёт per-pixel нормали в системе камеры,
используя ИСТИННЫЕ интринсики рендера (DSINE требует camera intrinsics).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DSINE_DIR = Path(__file__).resolve().parents[2] / "DSINE"
_STATE = {"model": None, "utils": None, "device": None}


def _weights_path() -> str:
    from huggingface_hub import try_to_load_from_cache
    p = try_to_load_from_cache("camenduru/DSINE", "dsine.pt")
    if isinstance(p, str) and os.path.exists(p):
        return p
    local = DSINE_DIR / "checkpoints" / "dsine.pt"
    if local.exists():
        return str(local)
    raise FileNotFoundError("нет весов DSINE (dsine.pt) — см. scripts/fetch_weights.py")


def _args() -> SimpleNamespace:
    # значения из projects/dsine/experiments/exp001_cvpr2024/dsine.txt + дефолты config.py
    return SimpleNamespace(
        NNET_architecture="v02", NNET_encoder_B=5, NNET_decoder_NF=2048,
        NNET_decoder_BN=False, NNET_decoder_down=8, NNET_learned_upsampling=True,
        NRN_prop_ps=5, NRN_num_iter_train=5, NRN_num_iter_test=5,
        NRN_ray_relu=True, NNET_output_dim=3, NNET_feature_dim=64,
        NNET_hidden_dim=64,
    )


def _load(device: str = "cuda"):
    if _STATE["model"] is not None and _STATE["device"] == device:
        return _STATE["model"], _STATE["utils"]
    if not DSINE_DIR.exists():
        raise FileNotFoundError(f"нет репозитория DSINE: {DSINE_DIR}")
    import torch
    sys.path.insert(0, str(DSINE_DIR))
    # Энкодер EfficientNet-B5 иначе тянет ImageNet-веса с github (недоступен здесь);
    # они всё равно перезаписываются чекпойнтом dsine.pt -> отключаем загрузку.
    import geffnet
    _orig = geffnet.create_model
    geffnet.create_model = lambda *a, **k: _orig(*a, **{**k, "pretrained": False})
    try:
        from models.dsine.v02 import DSINE_v02
        import utils.utils as dutils
        model = DSINE_v02(_args()).to(device)
    finally:
        geffnet.create_model = _orig
    model = dutils.load_checkpoint(_weights_path(), model)
    model.eval()
    if hasattr(model, "pixel_coords"):
        model.pixel_coords = model.pixel_coords.to(device)
    _STATE.update(model=model, utils=dutils, device=device)
    return model, dutils


def infer_normals(rgb: np.ndarray, K: np.ndarray, device: str = "cuda") -> np.ndarray:
    """RGB (H,W,3 uint8) + интринсики K -> карта нормалей (H,W,3) в системе камеры."""
    import torch
    import torch.nn.functional as F
    from torchvision import transforms

    model, dutils = _load(device)
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    img = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    _, _, H, W = img.shape
    lrtb = dutils.get_padding(H, W)               # (l, r, t, b)
    img = F.pad(img, lrtb, mode="constant", value=0.0)
    img = norm(img)

    Kt = torch.from_numpy(np.asarray(K, np.float32))[None].to(device).clone()
    Kt[:, 0, 2] += lrtb[0]
    Kt[:, 1, 2] += lrtb[2]
    with torch.no_grad():
        pred = model(img, intrins=Kt, mode="test")[-1]
        pred = pred[:, :, lrtb[2]:lrtb[2] + H, lrtb[0]:lrtb[0] + W]
    n = pred[0].permute(1, 2, 0).cpu().numpy()    # (H, W, 3), в системе камеры
    return n
