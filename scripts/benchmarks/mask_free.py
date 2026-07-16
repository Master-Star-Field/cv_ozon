#!/usr/bin/env python3
"""Проверка RGB-MVS + laser pipeline без foreground masks."""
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
from simcv.pipeline import infer_mask_free_readings
from simcv.poses import POSE_SUITE, apply_pose, pose_by_name
from simcv.sensors.base import WorldState, build_rgb_rig


def _surface_f5(mesh, recon, samples: int, seed: int):
    if recon.surface_faces is None or not len(recon.surface_faces):
        return 0.0
    surface = trimesh.Trimesh(
        vertices=recon.surface_points, faces=recon.surface_faces, process=False
    )
    np.random.seed(seed)
    truth = mesh.sample(samples)
    predicted = surface.sample(samples)
    accuracy = cKDTree(truth).query(predicted, workers=-1)[0]
    completeness = cKDTree(predicted).query(truth, workers=-1)[0]
    precision = float(np.mean(accuracy <= 5.0))
    recall = float(np.mean(completeness <= 5.0))
    return 2 * precision * recall / max(precision + recall, 1e-12)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--poses", nargs="+", default=("natural",))
    parser.add_argument("--samples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--csv", type=Path, default=OUT / "mask_free.csv")
    args = parser.parse_args(argv)

    poses = [pose_by_name(name) for name in args.poses]
    files = sorted(args.data.glob("*.stl")) + sorted(args.data.glob("*.STL"))
    if args.limit:
        files = files[:args.limit]
    config.NOISE.enable = False
    rig = build_rgb_rig(
        config.CAMERAS, config.LASER, config.NOISE,
        image_width=config.RECON.rgb_mvs_width,
    )
    rows = []
    for path in files:
        raw = meshio.load_mesh(path)
        for pose in poses:
            mesh = apply_pose(raw, pose)
            world = WorldState(mesh=mesh, t=0.0, speed=config.CONVEYOR_SPEED)
            started = perf_counter()
            readings = [sensor.capture(world) for sensor in rig]
            capture_s = perf_counter() - started
            timings = {}
            started = perf_counter()
            recon, result = infer_mask_free_readings(readings, timings=timings)
            core_s = perf_counter() - started
            truth = groundtruth.analyze_mesh(mesh.copy())
            f5 = _surface_f5(mesh, recon, args.samples, args.seed)
            same = result.decision.category == truth.decision.category
            row = {
                "object": path.stem, "pose": pose.name,
                "gt_category": truth.decision.category,
                "category": result.decision.category,
                "category_ok": int(same), "gt_K": truth.max_K,
                "K": result.max_K, "fscore_5mm": f5,
                "mvs_points": int(timings.get("mvs_points", 0)),
                "capture_s": capture_s, "core_s": core_s,
            }
            rows.append(row)
            print(
                f"{path.stem:18} {pose.name:14} "
                f"cat={result.decision.category}/{truth.decision.category} "
                f"{'OK' if same else 'MISS'} K={result.max_K:.3f} "
                f"F5={f5:.3f} points={row['mvs_points']} "
                f"capture/core={capture_s:.2f}/{core_s:.2f}s"
            )
    times = np.array([row["core_s"] for row in rows])
    print(
        f"SUMMARY categories={sum(r['category_ok'] for r in rows)}/{len(rows)} "
        f"F5={np.mean([r['fscore_5mm'] for r in rows]):.3f} "
        f"core mean/p95/max={times.mean():.2f}/"
        f"{np.percentile(times, 95):.2f}/{times.max():.2f}s"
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
