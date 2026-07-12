#!/usr/bin/env python3
"""Влияние шума датчиков на оценку габаритов и категории.

Прогоняет сенсорный пайплайн многократно с разными сидами при нескольких
уровнях шума лазера/силуэта и измеряет:
  * разброс (std) оценённых габаритов, мм;
  * разброс max K;
  * стабильность категории (доля прогонов, совпавших с бесшумной оценкой).

Акцент — на пограничных объектах, где шум критичен:
  Ручка (мин. ось 9 мм ~ порог 10), Короб 400×400×300 (400 ~ порог 320),
  Мешок (K≈0.89 ~ порог 0.8). Цилиндр — стабильный контроль.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from simcv import estimate as est_mod
from simcv import groundtruth, meshio, reconstruct
from simcv.sensors.base import WorldState, build_default_rig

DATA = Path(__file__).parent / "data" / "doc-1782987733" / "Stl"

OBJECTS = ["Ручка", "Короб 400х400х300", "Мешок", "Цилиндр"]
LASER_STD_LEVELS = [0.0, 0.5, 1.5, 3.0]   # мм
N_SEEDS = 10


def find(stem):
    for e in (".stl", ".STL"):
        p = DATA / f"{stem}{e}"
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def one_run(mesh, rig, seed):
    np.random.seed(seed)
    world = WorldState(mesh=mesh, t=0.0, speed=config.CONVEYOR_SPEED)
    readings = [s.capture(world) for s in rig]
    hm = next(r for r in readings if r.kind == "heightmap")
    recon = reconstruct.visual_hull(readings, voxel=config.RECON.voxel_mm,
                                    margin=config.RECON.margin_mm)
    est = est_mod.estimate(recon, heightmap=hm)
    return np.array(est.decision.dims_sorted), est.max_K, est.decision.category


def main():
    rig = build_default_rig(config.CAMERAS, config.LASER, config.NOISE)
    print(f"Сидов на точку: {N_SEEDS};  уровни шума лазера: {LASER_STD_LEVELS} мм")
    print(f"{'Объект':18} {'σ_laser':>8} {'dims std (мм)':>16} "
          f"{'K сред±std':>13} {'категория':>12} {'стаб.':>6}")
    print("-" * 82)

    for stem in OBJECTS:
        mesh = meshio.rest_on_conveyor(meshio.load_mesh(find(stem)))
        # бесшумная эталонная категория пайплайна
        config.NOISE.enable = False
        base_dims, base_K, base_cat = one_run(mesh, rig, 0)

        for lvl in LASER_STD_LEVELS:
            config.NOISE.enable = lvl > 0
            config.NOISE.laser_std_mm = lvl
            config.NOISE.silhouette_dilate_px = int(round(lvl))
            dims_list, K_list, cats = [], [], []
            for s in range(N_SEEDS):
                d, K, c = one_run(mesh, rig, 1000 + s)
                dims_list.append(d)
                K_list.append(K)
                cats.append(c)
            D = np.array(dims_list)
            dstd = D.std(axis=0)
            stable = np.mean([c == base_cat for c in cats])
            from collections import Counter
            catmode = Counter(cats).most_common(1)[0][0]
            print(f"{stem:18} {lvl:8.2f} "
                  f"{dstd[0]:4.1f}/{dstd[1]:4.1f}/{dstd[2]:4.1f}".rjust(16)
                  + f" {np.mean(K_list):5.2f}±{np.std(K_list):4.2f} "
                  f"{catmode:>12} {stable*100:5.0f}%")
        print()


if __name__ == "__main__":
    main()
