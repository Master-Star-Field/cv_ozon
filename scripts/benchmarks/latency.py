"""Профилирование рабочего sensor pipeline без GUI и ground truth."""
from __future__ import annotations

import argparse
import resource
import sys
from time import perf_counter

import numpy as np

from simcv import config, meshio
from simcv.paths import DATA
from simcv.pipeline import infer_readings
from simcv.sensors.base import WorldState, build_default_rig

STAGES = ("load", "cameras", "laser", "reconstruct", "estimate", "refine", "reestimate")


def timed_pipeline(path, rig, refinement: str, camera_fusion: str):
    np.random.seed(0)
    timings: dict[str, float] = {}

    started = perf_counter()
    mesh = meshio.rest_on_conveyor(meshio.load_mesh(path))
    timings["load"] = perf_counter() - started
    world = WorldState(mesh=mesh, t=0.0, speed=config.CONVEYOR_SPEED)

    cameras = [sensor for sensor in rig if sensor.name != config.LASER.name]
    laser = next(sensor for sensor in rig if sensor.name == config.LASER.name)

    started = perf_counter()
    readings = [camera.capture(world) for camera in cameras]
    timings["cameras"] = perf_counter() - started
    started = perf_counter()
    readings.append(laser.capture(world))
    timings["laser"] = perf_counter() - started

    recon, result = infer_readings(
        readings, refinement=refinement, camera_fusion=camera_fusion,
        timings=timings,
    )
    return timings, recon, result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refinement", choices=("off", "auto", "always"), default="auto"
    )
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--camera-fusion", choices=("strict", "robust"),
                        default=config.RECON.camera_fusion_mode)
    parser.add_argument(
        "--budget-ms", type=float, default=1500.0,
        help="целевой upper latency без GUI и ground truth",
    )
    args = parser.parse_args(argv)

    config.NOISE.enable = args.noise
    files = sorted(DATA.glob("*.stl")) + sorted(DATA.glob("*.STL"))
    rig = build_default_rig(
        config.CAMERAS, config.LASER, config.NOISE,
        carve_width=config.RECON.carve_width,
    )

    rows = []
    for path in files:
        timings, recon, result = timed_pipeline(
            path, rig, args.refinement, args.camera_fusion
        )
        total = sum(timings.values())
        core = sum(timings[key] for key in (
            "reconstruct", "estimate", "refine", "reestimate"
        ))
        rows.append((path.stem, timings, total, core, result, recon))

    header = (
        f"{'Объект':18} {'total':>8} {'core':>7} {'cam':>7} {'laser':>7} {'recon':>7} "
        f"{'est':>7} {'refine':>7} {'cat':>4} {'blocks':>6} {'status':>10}"
    )
    print(header)
    print("-" * len(header))
    for stem, timings, total, core, result, recon in rows:
        estimate_total = timings["estimate"] + timings["reestimate"]
        print(
            f"{stem:18} {total*1e3:8.0f} {core*1e3:7.0f} "
            f"{timings['cameras']*1e3:7.0f} "
            f"{timings['laser']*1e3:7.0f} {timings['reconstruct']*1e3:7.0f} "
            f"{estimate_total*1e3:7.0f} {timings['refine']*1e3:7.0f} "
            f"{result.decision.category:>4} {recon.adaptive_blocks:6d} "
            f"{recon.refinement_status:>10}"
        )

    totals = np.array([row[2] for row in rows])
    cores = np.array([row[3] for row in rows])
    budget = args.budget_ms / 1000.0
    print("-" * len(header))
    print(
        f"mean={totals.mean():.3f}s median={np.median(totals):.3f}s "
        f"p95={np.percentile(totals, 95):.3f}s max={totals.max():.3f}s"
    )
    print(
        f"core mean={cores.mean():.3f}s p95={np.percentile(cores, 95):.3f}s "
        f"max={cores.max():.3f}s; budget≤{budget:.3f}s: "
        f"{int(np.count_nonzero(cores <= budget))}/{len(cores)}"
    )
    print("total включает синтетический рендер STL-датчиков; core начинается с readings")
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 ** 2 if sys.platform == "darwin" else 1024.0
    print(f"peak RSS={maxrss/divisor:.0f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
