"""Оркестрация sensor inference без GUI и ground-truth зависимостей."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np

from . import classify, config, estimate, geometry, groundtruth, meshio, reconstruct
from .sensors.base import Reading, WorldState, build_default_rig

RefinementPolicy = Literal["off", "auto", "always"]


def _quality_parameters(high_quality: bool, size_ok: bool):
    if high_quality:
        voxel = (config.RECON.high_quality_voxel_mm if size_ok
                 else config.RECON.high_quality_voxel_coarse_mm)
        slices = config.RECON.high_quality_max_slices
    else:
        voxel = config.RECON.voxel_mm if size_ok else config.RECON.voxel_coarse_mm
        slices = config.RECON.max_slices_per_axis
    return voxel, slices


def needs_surface_refinement(result: estimate.Estimate, size_ok: bool) -> bool:
    """Универсальный gate: уточнять только отрицательное решение у порога."""
    return bool(
        size_ok
        and not result.is_round
        and result.max_K >= geometry.K_THRESHOLD - config.RECON.auto_refine_k_margin
    )


def infer_readings(
    readings: list[Reading],
    *,
    high_quality: bool = False,
    refinement: RefinementPolicy = "auto",
    timings: dict[str, float] | None = None,
):
    """Построить геометрию и категорию только из показаний датчиков.

    ``auto`` сначала выполняет быстрый coarse-проход и уточняет уже построенное
    поле только для отрицательного решения около формального порога K. Для C по
    габаритам уточнение не влияет на маршрут и не запускается.
    """
    if refinement not in ("off", "auto", "always"):
        raise ValueError(f"Неизвестная refinement policy: {refinement}")
    heightmap = next(r for r in readings if r.kind == "heightmap")
    aabb = estimate.dims_from_heightmap(heightmap)
    size_ok, _ = classify.size_fits(aabb)
    voxel, max_slices = _quality_parameters(high_quality, size_ok)

    started = perf_counter()
    recon = reconstruct.visual_hull(
        readings,
        voxel=voxel,
        margin=config.RECON.margin_mm,
        taubin_iterations=config.RECON.taubin_iterations,
        taubin_pass_band=config.RECON.taubin_pass_band,
        silhouette_tolerance_px=config.RECON.silhouette_tolerance_px,
        adaptive_step=(config.RECON.adaptive_step_mm
                       if refinement == "always" else None),
        adaptive_block_cells=config.RECON.adaptive_block_cells,
        adaptive_max_blocks=config.RECON.adaptive_max_blocks,
    )
    if timings is not None:
        timings["reconstruct"] = perf_counter() - started
    started = perf_counter()
    result = estimate.estimate(
        recon,
        heightmap=heightmap,
        do_roundness=size_ok,
        max_slices_per_axis=max_slices,
    )
    if timings is not None:
        timings["estimate"] = perf_counter() - started
        timings["refine"] = 0.0
        timings["reestimate"] = 0.0

    if refinement == "auto" and needs_surface_refinement(result, size_ok):
        started = perf_counter()
        reconstruct.refine_surface(
            recon,
            readings,
            step=config.RECON.adaptive_step_mm,
            block_cells=config.RECON.adaptive_block_cells,
            max_blocks=config.RECON.auto_refine_max_blocks,
        )
        if timings is not None:
            timings["refine"] = perf_counter() - started
        if recon.refinement_status == "applied":
            started = perf_counter()
            result = estimate.estimate(
                recon,
                heightmap=heightmap,
                do_roundness=True,
                max_slices_per_axis=max_slices,
            )
            if timings is not None:
                timings["reestimate"] = perf_counter() - started
    return recon, result


def simulate_stl(
    stl_path: Path,
    *,
    use_noise: bool = True,
    seed: int = 0,
    cameras=None,
    high_quality: bool = False,
    refinement: RefinementPolicy = "auto",
    with_ground_truth: bool = True,
):
    """Синтезировать текущие датчики и выполнить тот же inference API."""
    np.random.seed(seed)
    config.NOISE.enable = use_noise
    mesh = meshio.rest_on_conveyor(meshio.load_mesh(stl_path))
    sensor_mesh = (meshio.decimate_mesh(mesh, config.RECON.decimate_faces)
                   if config.RECON.decimate_faces else mesh)
    carve_width = (config.RECON.high_quality_carve_width
                   if high_quality else config.RECON.carve_width)
    laser_step = (config.RECON.high_quality_laser_step_mm
                  if high_quality else config.LASER.grid_step)
    rig = build_default_rig(
        cameras or config.CAMERAS,
        config.LASER,
        config.NOISE,
        carve_width=carve_width,
        laser_grid_step=laser_step,
    )
    world = WorldState(mesh=sensor_mesh, t=0.0, speed=config.CONVEYOR_SPEED)
    readings = [sensor.capture(world) for sensor in rig]
    recon, result = infer_readings(
        readings, high_quality=high_quality, refinement=refinement
    )
    truth = groundtruth.analyze_mesh(meshio.load_mesh(stl_path)) \
        if with_ground_truth else None
    return mesh, recon, result, truth, readings
