#!/usr/bin/env python3
"""Профилирование тестбенча: время по стадиям и потребление памяти.

Прогоняет сенсорный пайплайн по всем 11 объектам, замеряет время каждой стадии
(камеры, лазер, реконструкция, оценка, эталон) и пиковую память процесса.
Визуализация (PyVista) не включается — измеряется вычислительная часть.
"""
from __future__ import annotations

import resource
import time
import tracemalloc
from pathlib import Path

import numpy as np

import config
from simcv import estimate as est_mod
from simcv import groundtruth, meshio, reconstruct
from simcv.sensors.base import WorldState, build_default_rig

DATA = Path(__file__).parent / "data" / "doc-1782987733" / "Stl"
STAGES = ["load", "sensors_cam", "sensors_laser", "reconstruct",
          "estimate", "groundtruth"]


def timed_pipeline(path, rig):
    t = {}
    np.random.seed(0)
    t0 = time.perf_counter()
    mesh = meshio.rest_on_conveyor(meshio.load_mesh(path))
    sensor_mesh = (meshio.decimate_mesh(mesh, config.RECON.decimate_faces)
                   if config.RECON.decimate_faces else mesh)
    t["load"] = time.perf_counter() - t0
    world = WorldState(mesh=sensor_mesh, t=0.0, speed=config.CONVEYOR_SPEED)

    cams = [s for s in rig if s.name != config.LASER.name]
    laser = [s for s in rig if s.name == config.LASER.name][0]

    t0 = time.perf_counter()
    readings = [c.capture(world) for c in cams]
    t["sensors_cam"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    hm = laser.capture(world)
    readings.append(hm)
    t["sensors_laser"] = time.perf_counter() - t0

    from simcv import classify
    aabb = est_mod.dims_from_heightmap(hm)
    size_ok, _ = classify.size_fits(aabb)
    voxel = config.RECON.voxel_mm if size_ok else config.RECON.voxel_coarse_mm

    t0 = time.perf_counter()
    recon = reconstruct.visual_hull(readings, voxel=voxel,
                                    margin=config.RECON.margin_mm)
    t["reconstruct"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    est_mod.estimate(recon, heightmap=hm, do_roundness=size_ok,
                     max_slices_per_axis=config.RECON.max_slices_per_axis)
    t["estimate"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    groundtruth.analyze_mesh(meshio.load_mesh(path))
    t["groundtruth"] = time.perf_counter() - t0

    nvox = int(recon.occ.size)
    return t, len(sensor_mesh.faces), nvox, len(recon.points)


def main():
    files = sorted(list(DATA.glob("*.stl")) + list(DATA.glob("*.STL")))
    rig = build_default_rig(config.CAMERAS, config.LASER, config.NOISE)

    tracemalloc.start()
    rows = []
    for f in files:
        t, nf, nvox, npts = timed_pipeline(f, rig)
        total = sum(t.values())
        rows.append((f.stem, nf, nvox, npts, t, total))
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    maxrss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # «Оценка» = рабочий путь классификации (без эталона groundtruth).
    EST_PATH = [s for s in STAGES if s != "groundtruth"]

    print(f"{'Объект':18} {'faces':>6} {'voxels':>8} {'ОЦЕНКА,мс':>10} "
          f"{'+эталон,мс':>10}  "
          + "  ".join(f"{s[:9]:>9}" for s in STAGES))
    print("-" * 124)
    agg = {s: [] for s in STAGES}
    est_totals, full_totals = [], []
    for stem, nf, nvox, npts, t, total in rows:
        est_t = sum(t[s] for s in EST_PATH)
        est_totals.append(est_t)
        full_totals.append(total)
        for s in STAGES:
            agg[s].append(t[s])
        print(f"{stem:18} {nf:6d} {nvox:8d} {est_t*1e3:10.0f} {total*1e3:10.0f}  "
              + "  ".join(f"{t[s]*1e3:9.1f}" for s in STAGES))
    print("-" * 124)
    print(f"{'СРЕДНЕЕ':18} {'':6} {'':8} {np.mean(est_totals)*1e3:10.0f} "
          f"{np.mean(full_totals)*1e3:10.0f}  "
          + "  ".join(f"{np.mean(agg[s])*1e3:9.1f}" for s in STAGES))
    print(f"{'МЕДИАНА':18} {'':6} {'':8} {np.median(est_totals)*1e3:10.0f} "
          f"{np.median(full_totals)*1e3:10.0f}")
    print()
    print("Доля стадий пути ОЦЕНКИ (без эталона):")
    tot = sum(np.mean(agg[s]) for s in EST_PATH)
    for s in EST_PATH:
        print(f"  {s:15} {100*np.mean(agg[s])/tot:5.1f}%")
    print()
    n_ok = sum(e < 1.0 for e in est_totals)
    print(f"Оценка < 1 c: {n_ok}/{len(est_totals)} объектов; "
          f"макс. оценка = {max(est_totals):.2f} c")
    print(f"Пиковая память Python (tracemalloc): {peak/1e6:.1f} МБ")
    print(f"Пиковый RSS процесса (getrusage):    {maxrss_mb:.0f} МБ")
    print(f"Пропускная способность ОЦЕНКИ (без GUI): "
          f"~{1/np.mean(est_totals):.1f} объект/с "
          f"(лента даёт 1 объект / 0.7 с при 1 м/с)")


if __name__ == "__main__":
    main()
