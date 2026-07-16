"""Оркестрация sensor inference без GUI и ground-truth зависимостей."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np

from . import classify, config, estimate, geometry, groundtruth, meshio, reconstruct
from .sensors.base import Reading, WorldState, build_default_rig

RefinementPolicy = Literal["off", "auto", "always"]
CameraInput = Literal["masks", "rgb-segmented", "rgb-mvs"]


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
    camera_fusion: str | None = None,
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
    fusion_mode = camera_fusion or config.RECON.camera_fusion_mode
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
        camera_fusion_mode=fusion_mode,
        camera_consensus_vetoes=config.RECON.camera_consensus_vetoes,
        calibration_uncertainty_mm=(
            config.RECON.camera_calibration_uncertainty_mm
        ),
        camera_outlier_sigma=config.RECON.camera_outlier_sigma,
    )
    if timings is not None:
        timings["reconstruct"] = perf_counter() - started
    started = perf_counter()
    result = estimate.estimate(
        recon,
        heightmap=heightmap,
        # estimate выполняет invariant size short-circuit по OBB. Предварительный
        # AABB size_ok выше нужен только для выбора coarse voxel budget.
        do_roundness=True,
        max_slices_per_axis=max_slices,
    )
    if timings is not None:
        timings["estimate"] = perf_counter() - started
        timings["refine"] = 0.0
        timings["reestimate"] = 0.0

    if refinement == "auto" and needs_surface_refinement(
        result, result.decision.fits_size
    ):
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


def infer_mask_free_readings(
    readings: list[Reading],
    *,
    high_quality: bool = False,
    timings: dict[str, float] | None = None,
):
    """RGB multi-view stereo + laser без foreground masks."""
    from .reconstruction.multiview import mask_free_reconstruction

    heightmap = next(r for r in readings if r.kind == "heightmap")
    aabb = estimate.dims_from_heightmap(heightmap)
    preliminary_size_ok, _ = classify.size_fits(aabb)
    voxel, max_slices = _quality_parameters(high_quality, preliminary_size_ok)
    started = perf_counter()
    recon, depth_maps, camera_points = mask_free_reconstruction(
        readings, voxel=voxel,
        depth_planes=(config.RECON.rgb_mvs_depth_planes * 2
                      if high_quality else config.RECON.rgb_mvs_depth_planes),
    )
    if timings is not None:
        timings["reconstruct"] = perf_counter() - started
        timings["mvs_depth_maps"] = float(len(depth_maps))
        timings["mvs_points"] = float(len(camera_points))
    started = perf_counter()
    result = estimate.estimate(
        recon, heightmap=heightmap, do_roundness=True,
        max_slices_per_axis=max_slices,
    )
    if timings is not None:
        timings["estimate"] = perf_counter() - started
        timings["refine"] = 0.0
        timings["reestimate"] = 0.0
    return recon, result


def simulate_stl(
    stl_path: Path,
    *,
    use_noise: bool = True,
    seed: int = 0,
    cameras=None,
    high_quality: bool = False,
    refinement: RefinementPolicy = "auto",
    camera_fusion: str | None = None,
    camera_input: CameraInput = "rgb-segmented",
    pose=None,
    with_ground_truth: bool = True,
):
    """Синтезировать текущие датчики и выполнить тот же inference API."""
    np.random.seed(seed)
    config.NOISE.enable = use_noise
    raw_mesh = meshio.load_mesh(stl_path)
    if pose is None:
        mesh = meshio.rest_on_conveyor(raw_mesh)
    else:
        from .poses import apply_pose
        mesh = apply_pose(raw_mesh, pose)
    sensor_mesh = (meshio.decimate_mesh(mesh, config.RECON.decimate_faces)
                   if config.RECON.decimate_faces else mesh)
    carve_width = (config.RECON.high_quality_carve_width
                   if high_quality else config.RECON.carve_width)
    laser_step = (config.RECON.high_quality_laser_step_mm
                  if high_quality else config.LASER.grid_step)
    camera_configs = cameras or config.CAMERAS
    if camera_input == "masks":
        rig = build_default_rig(
            camera_configs, config.LASER, config.NOISE,
            carve_width=carve_width, laser_grid_step=laser_step,
        )
    elif camera_input in ("rgb-mvs", "rgb-segmented"):
        from .sensors.base import build_rgb_rig
        image_width = (
            (config.RECON.rgb_mvs_width * 2
             if high_quality else config.RECON.rgb_mvs_width)
            if camera_input == "rgb-mvs"
            else (config.RECON.rgb_segmentation_hq_width
                  if high_quality else config.RECON.rgb_segmentation_width)
        )
        rig = build_rgb_rig(
            camera_configs, config.LASER, config.NOISE,
            image_width=image_width,
            laser_grid_step=laser_step,
        )
    else:
        raise ValueError(f"Неизвестный camera_input: {camera_input}")
    world = WorldState(mesh=sensor_mesh, t=0.0, speed=config.CONVEYOR_SPEED)
    if camera_input == "rgb-segmented":
        from .segmentation import BackgroundSegmenter

        rgb_sensors = rig[:-1]
        background = [sensor.capture_background() for sensor in rgb_sensors]
        rgb_readings = [sensor.capture(world) for sensor in rgb_sensors]
        heightmap = rig[-1].capture(world)
        segmenter = BackgroundSegmenter(
            color_threshold=config.RECON.segmentation_color_threshold,
            soft_width=config.RECON.segmentation_soft_width,
            roi_margin_px=config.RECON.segmentation_roi_margin_px,
        )
        readings = [
            segmenter.segment(frame, empty, heightmap)
            for frame, empty in zip(rgb_readings, background)
        ] + [heightmap]
    else:
        readings = [sensor.capture(world) for sensor in rig]
    if camera_input == "rgb-mvs":
        recon, result = infer_mask_free_readings(
            readings, high_quality=high_quality,
        )
    else:
        recon, result = infer_readings(
            readings, high_quality=high_quality, refinement=refinement,
            camera_fusion=camera_fusion,
        )
    truth = groundtruth.analyze_mesh(mesh.copy()) \
        if with_ground_truth else None
    return mesh, recon, result, truth, readings
