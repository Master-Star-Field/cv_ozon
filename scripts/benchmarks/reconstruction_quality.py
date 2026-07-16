#!/usr/bin/env python3
"""Метрики качества поверхности sensor reconstruction относительно STL.

В отличие от validate_all.py не оценивает только категорию. Для одинакового
числа случайных точек на STL и Marching Cubes поверхности считает две стороны
Chamfer-like distance, p95, F-score в заданных допусках и число компонент.
STL используется исключительно после реконструкции как ground truth.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from simcv import config, meshio, reconstruct
from simcv.paths import DATA
from simcv.sensors.base import WorldState, build_default_rig


def f_score(accuracy_distance, completeness_distance, tolerance):
    precision = float(np.mean(accuracy_distance <= tolerance))
    recall = float(np.mean(completeness_distance <= tolerance))
    score = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return precision, recall, score


def evaluate(path, rig, voxel, samples, tolerances, seed, adaptive_step=None):
    np.random.seed(seed)
    mesh = meshio.rest_on_conveyor(meshio.load_mesh(path))
    world = WorldState(mesh=mesh, t=0.0, speed=config.CONVEYOR_SPEED)
    readings = [sensor.capture(world) for sensor in rig]
    recon = reconstruct.visual_hull(
        readings, voxel=voxel, margin=config.RECON.margin_mm,
        taubin_iterations=0,
        silhouette_tolerance_px=config.RECON.silhouette_tolerance_px,
        adaptive_step=adaptive_step,
        adaptive_block_cells=config.RECON.adaptive_block_cells,
        adaptive_max_blocks=config.RECON.adaptive_max_blocks,
    )
    if recon.surface_faces is None or not len(recon.surface_faces):
        raise RuntimeError(f"Marching Cubes не построил поверхность: {path.name}")
    surface = trimesh.Trimesh(
        vertices=recon.surface_points, faces=recon.surface_faces, process=False
    )

    truth_points = mesh.sample(samples)
    recon_points = surface.sample(samples)
    # accuracy: насколько реконструкция близка к истинной поверхности;
    # completeness: насколько истинная поверхность покрыта реконструкцией.
    accuracy = cKDTree(truth_points).query(recon_points, workers=-1)[0]
    completeness = cKDTree(recon_points).query(truth_points, workers=-1)[0]
    row = {
        "object": path.stem,
        "voxel_mm": voxel,
        "accuracy_mean_mm": float(accuracy.mean()),
        "accuracy_p95_mm": float(np.percentile(accuracy, 95)),
        "completeness_mean_mm": float(completeness.mean()),
        "completeness_p95_mm": float(np.percentile(completeness, 95)),
        "truth_components": len(mesh.split(only_watertight=False)),
        "recon_components": len(surface.split(only_watertight=False)),
        "unknown_fraction": float(
            np.count_nonzero(recon.state == reconstruct.UNKNOWN)
            / max(np.count_nonzero(recon.state != reconstruct.FREE), 1)
        ),
        "adaptive_blocks": recon.adaptive_blocks,
    }
    for tolerance in tolerances:
        precision, recall, score = f_score(accuracy, completeness, tolerance)
        suffix = f"{tolerance:g}mm"
        row[f"precision_{suffix}"] = precision
        row[f"recall_{suffix}"] = recall
        row[f"fscore_{suffix}"] = score
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--camera-config", choices=sorted(config.CAMERA_CONFIGS),
                        default="new")
    parser.add_argument("--voxel", type=float, default=3.0,
                        help="единый voxel для всех объектов, без shortcut C")
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[1, 2, 5])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--adaptive-step", type=float,
                        help="fine surface step, рекомендуется 1 мм")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    config.NOISE.enable = args.noise
    rig = build_default_rig(
        config.CAMERA_CONFIGS[args.camera_config], config.LASER, config.NOISE,
        carve_width=config.RECON.carve_width,
    )
    data = Path(args.data)
    files = sorted(data.glob("*.stl")) + sorted(data.glob("*.STL"))
    if not files:
        parser.error(f"STL не найдены: {data}")

    rows = []
    for path in files:
        row = evaluate(
            path, rig, args.voxel, args.samples, args.tolerances, args.seed,
            adaptive_step=args.adaptive_step,
        )
        rows.append(row)
        fs = " ".join(
            f"F{t:g}={row[f'fscore_{t:g}mm']:.3f}" for t in args.tolerances
        )
        print(
            f"{path.stem:18} "
            f"acc={row['accuracy_mean_mm']:.2f}/{row['accuracy_p95_mm']:.2f} "
            f"comp={row['completeness_mean_mm']:.2f}/"
            f"{row['completeness_p95_mm']:.2f} {fs} "
            f"components={row['recon_components']} "
            f"unknown={row['unknown_fraction']:.2f} "
            f"blocks={row['adaptive_blocks']}"
        )

    numeric = [key for key, value in rows[0].items()
               if isinstance(value, (int, float)) and key != "voxel_mm"]
    print("СРЕДНЕЕ")
    print(" ".join(f"{key}={np.mean([r[key] for r in rows]):.3f}"
                   for key in numeric))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
