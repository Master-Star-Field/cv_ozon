#!/usr/bin/env python3
"""Сравнить маски из RGB с идеальными масками, используемыми как эталон."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from simcv import config
from simcv.paths import DATA, OUT
from simcv.pipeline import simulate_stl
from simcv.sensors.base import WorldState, build_default_rig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--csv", type=Path, default=OUT / "segmentation.csv")
    args = parser.parse_args(argv)
    files = sorted(args.data.glob("*.stl")) + sorted(args.data.glob("*.STL"))
    rows = []
    for path in files:
        started = perf_counter()
        mesh, _, result, truth, readings = simulate_stl(
            path, use_noise=args.noise, camera_input="rgb-segmented",
        )
        elapsed = perf_counter() - started
        ideal_rig = build_default_rig(
            config.CAMERAS, config.LASER, config.NOISE,
            carve_width=config.RECON.rgb_segmentation_width,
        )
        world = WorldState(mesh=mesh, t=0.0, speed=config.CONVEYOR_SPEED)
        ideal = [sensor.capture(world) for sensor in ideal_rig[:-1]]
        ious = []
        precisions = []
        recalls = []
        for predicted, target in zip(readings[:-1], ideal):
            # Аналитический рендер силуэта использует оси изображения,
            # противоположные соглашению PyVista. Поворот на 180° совмещает
            # лучи одной и той же калиброванной камеры.
            target_mask = np.flip(target.mask, axis=(0, 1))
            intersection = np.count_nonzero(predicted.mask & target_mask)
            union = np.count_nonzero(predicted.mask | target_mask)
            ious.append(intersection / max(union, 1))
            precisions.append(intersection / max(np.count_nonzero(predicted.mask), 1))
            recalls.append(intersection / max(np.count_nonzero(target_mask), 1))
        same = result.decision.category == truth.decision.category
        row = {
            "object": path.stem,
            "category_ok": int(same),
            "category": result.decision.category,
            "gt_category": truth.decision.category,
            "mask_iou": float(np.mean(ious)),
            "mask_precision": float(np.mean(precisions)),
            "mask_recall": float(np.mean(recalls)),
            "elapsed_s": elapsed,
        }
        rows.append(row)
        print(
            f"{path.stem:18} cat={result.decision.category}/"
            f"{truth.decision.category} {'OK' if same else 'MISS'} "
            f"IoU/P/R={row['mask_iou']:.3f}/"
            f"{row['mask_precision']:.3f}/{row['mask_recall']:.3f} "
            f"time={elapsed:.2f}s"
        )
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"SUMMARY categories={sum(r['category_ok'] for r in rows)}/{len(rows)} "
        f"IoU={np.mean([r['mask_iou'] for r in rows]):.3f} "
        f"mean_time={np.mean([r['elapsed_s'] for r in rows]):.2f}s"
    )
    print(f"CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
