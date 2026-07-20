#!/usr/bin/env python3
"""Подготовить визуальный меш поворотного лотка-отсекателя для Webots.

В отличие от ``prepare_assets.py`` (товары), здесь **не** ищется устойчивая
опорная поза: локальное начало координат исходного STL уже является точкой
крепления петли (HingeJoint) лотка, поворачивать/двигать меш нельзя, иначе
физическая точка поворота перестанет совпадать с геометрией.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "models" / "Ковш.stl"
TARGET_DIR = ROOT / "webots" / "assets" / "mechanisms" / "tray"

# 0.001 = мм->м, реальный размер 1:1. По умолчанию берём чуть крупнее
# реального (x1.8), иначе ковш почти не читается на глаз рядом с
# коробками 300-400 мм (см. models/image.png из первого прогона).
DEFAULT_SCALE = 0.0018


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    args = parser.parse_args()

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    mesh = trimesh.load_mesh(SOURCE, process=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    mesh.apply_scale(args.scale)

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    mesh.export(TARGET_DIR / "visual.stl")

    bounds = np.asarray(mesh.bounds, dtype=float)
    collision_size = bounds[1] - bounds[0]
    collision_center = 0.5 * (bounds[0] + bounds[1])

    print(f"visual.stl: {TARGET_DIR / 'visual.stl'}")
    print(f"bounds_m: {bounds.round(6).tolist()}")
    print(f"collisionSize: {collision_size.round(6).tolist()}")
    print(f"collisionCenter: {collision_center.round(6).tolist()}")
    print(f"volume_m3: {mesh.volume:.6e}")
    print(f"faces: {len(mesh.faces)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
