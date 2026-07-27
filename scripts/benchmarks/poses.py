#!/usr/bin/env python3
"""Сравнение режимов на одинаковых объектах в нескольких трёхмерных позах."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from simcv import config, groundtruth, meshio
from simcv.paths import DATA, OUT
from simcv.pipeline import infer_readings
from simcv.poses import POSE_SUITE, apply_pose, pose_by_name
from simcv.segmentation import BackgroundSegmenter
from simcv.sensors.base import WorldState, build_default_rig, build_rgb_rig


def _finite_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.inf


def _surface_metrics(mesh, recon, samples: int, seed: int):
    if recon.surface_faces is None or not len(recon.surface_faces):
        return np.inf, np.inf, 0.0
    surface = trimesh.Trimesh(
        vertices=recon.surface_points, faces=recon.surface_faces, process=False
    )
    np.random.seed(seed)
    truth_points = mesh.sample(samples)
    recon_points = surface.sample(samples)
    accuracy = cKDTree(truth_points).query(recon_points, workers=-1)[0]
    completeness = cKDTree(recon_points).query(truth_points, workers=-1)[0]
    precision = float(np.mean(accuracy <= 5.0))
    recall = float(np.mean(completeness <= 5.0))
    fscore = 2 * precision * recall / max(precision + recall, 1e-12)
    return float(accuracy.mean()), float(completeness.mean()), fscore


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Проверить реконструкцию в нескольких позах товара"
    )
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument(
        "--camera-input", choices=("masks", "rgb-segmented"),
        default="masks",
    )
    parser.add_argument("--poses", nargs="+",
                        default=[pose.name for pose in POSE_SUITE])
    parser.add_argument("--refinement", choices=("off", "auto", "always"),
                        default="auto")
    parser.add_argument("--samples", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--csv", type=Path,
                        default=OUT / "pose_benchmark.csv")
    args = parser.parse_args(argv)

    poses = [pose_by_name(name) for name in args.poses]
    files = sorted(args.data.glob("*.stl")) + sorted(args.data.glob("*.STL"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        parser.error(f"STL не найдены: {args.data}")

    config.NOISE.enable = False
    if args.camera_input == "masks":
        rig = build_default_rig(
            config.CAMERAS, config.LASER, config.NOISE,
            carve_width=config.RECON.carve_width,
        )
        backgrounds = None
        segmenter = None
    else:
        rig = build_rgb_rig(
            config.CAMERAS, config.LASER, config.NOISE,
            image_width=config.RECON.rgb_segmentation_width,
        )
        backgrounds = [sensor.capture_background() for sensor in rig[:-1]]
        segmenter = BackgroundSegmenter(
            color_threshold=config.RECON.segmentation_color_threshold,
            soft_width=config.RECON.segmentation_soft_width,
            roi_margin_px=config.RECON.segmentation_roi_margin_px,
            min_component_px=config.RECON.segmentation_min_component_px,
            require_laser_component_support=(
                config.RECON.segmentation_require_laser_component_support
            ),
            component_support_margin_px=(
                config.RECON.segmentation_component_support_margin_px
            ),
            min_laser_support_px=(
                config.RECON.segmentation_min_laser_support_px
            ),
        )
    rows = []
    for path in files:
        raw = meshio.load_mesh(path)
        for pose in poses:
            mesh = apply_pose(raw, pose)
            world = WorldState(mesh=mesh, t=0.0, speed=config.CONVEYOR_SPEED)
            if args.camera_input == "masks":
                readings = [sensor.capture(world) for sensor in rig]
            else:
                rgb = [sensor.capture(world) for sensor in rig[:-1]]
                heightmap = rig[-1].capture(world)
                readings = [
                    segmenter.segment(frame, empty, heightmap)
                    for frame, empty in zip(rgb, backgrounds)
                ] + [heightmap]
            truth = groundtruth.analyze_mesh(mesh.copy())
            started = perf_counter()
            recon, result = infer_readings(readings, refinement=args.refinement)
            elapsed = perf_counter() - started
            accuracy, completeness, fscore = _surface_metrics(
                mesh, recon, args.samples, args.seed
            )
            same = result.decision.category == truth.decision.category
            finite_u = recon.surface_uncertainty_mm[
                np.isfinite(recon.surface_uncertainty_mm)
            ] if recon.surface_uncertainty_mm is not None else np.zeros(0)
            row = {
                "object": path.stem,
                "pose": pose.name,
                "gt_category": truth.decision.category,
                "category": result.decision.category,
                "category_ok": int(same),
                "gt_dims": "/".join(f"{v:.1f}" for v in truth.decision.dims_sorted),
                "dims": "/".join(f"{v:.1f}" for v in result.decision.dims_sorted),
                "gt_K": truth.max_K,
                "K": result.max_K,
                "accuracy_mean_mm": accuracy,
                "completeness_mean_mm": completeness,
                "fscore_5mm": fscore,
                "uncertainty_mean_mm": (
                    float(finite_u.mean()) if len(finite_u) else np.inf
                ),
                "runtime_s": elapsed,
                "refinement_status": recon.refinement_status,
                "adaptive_blocks": recon.adaptive_blocks,
            }
            rows.append(row)
            print(
                f"{path.stem:18} {pose.name:14} "
                f"категория={result.decision.category}/{truth.decision.category} "
                f"{'OK' if same else 'ОШИБКА'} F5={fscore:.3f} "
                f"точность/полнота={accuracy:.2f}/{completeness:.2f} "
                f"неопределённость={row['uncertainty_mean_mm']:.2f} "
                f"время={elapsed:.2f} с"
            )

    print("\nИТОГ")
    print(
        f"категории={sum(r['category_ok'] for r in rows)}/{len(rows)} "
        f"F5={np.mean([r['fscore_5mm'] for r in rows]):.3f} "
        f"точность={_finite_mean([r['accuracy_mean_mm'] for r in rows]):.2f} мм "
        f"полнота={_finite_mean([r['completeness_mean_mm'] for r in rows]):.2f} мм "
        f"время={np.mean([r['runtime_s'] for r in rows]):.2f} с"
    )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
