"""Mask-free multi-view stereo, ограниченное верхним laser height field.

Код не использует foreground masks. Для каждой reference camera выполняется
fronto-parallel plane sweep, фотометрически согласованные depth maps проходят
cross-view проверку, затем объединяются с прямыми laser points.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from ..reconstruct import FREE, OCCUPIED, UNKNOWN, Reconstruction
from ..sensors.base import HeightmapReading, RGBReading


@dataclass
class DepthEstimate:
    reading: RGBReading
    depth: np.ndarray
    confidence: np.ndarray
    best_cost: np.ndarray


def _features(rgb: np.ndarray):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mean = cv2.boxFilter(gray, -1, (7, 7), normalize=True)
    mean2 = cv2.boxFilter(gray * gray, -1, (7, 7), normalize=True)
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    normalized = (gray - mean) / (std + 0.035)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    feature = np.stack((normalized, gx, gy), axis=2).astype(np.float32)
    texture = std + 0.5 * np.sqrt(gx * gx + gy * gy)
    return feature, texture


def _volume_bounds(heightmap: HeightmapReading, margin: float = 3.0):
    valid = np.isfinite(heightmap.height)
    yi, xi = np.where(valid)
    if not len(xi):
        raise ValueError("Пустая laser height map")
    return np.array([
        [heightmap.x_coords[xi].min() - margin,
         heightmap.y_coords[yi].min() - margin, 1.0],
        [heightmap.x_coords[xi].max() + margin,
         heightmap.y_coords[yi].max() + margin,
         float(np.nanmax(heightmap.height)) + margin],
    ])


def _depth_range(reading: RGBReading, bounds: np.ndarray):
    lo, hi = bounds
    corners = np.array([
        [x, y, z] for x in (lo[0], hi[0])
        for y in (lo[1], hi[1]) for z in (lo[2], hi[2])
    ])
    R, t = reading.Rt[:, :3], reading.Rt[:, 3]
    depth = (corners @ R.T + t)[:, 2]
    depth = depth[depth > 1.0]
    if not len(depth):
        return 1.0, 2.0
    return max(1.0, float(depth.min())), float(depth.max())


def _homography(reference: RGBReading, source: RGBReading, depth: float):
    Rr, tr = reference.Rt[:, :3], reference.Rt[:, 3]
    Rs, ts = source.Rt[:, :3], source.Rt[:, 3]
    relative_R = Rs @ Rr.T
    relative_t = ts - relative_R @ tr
    plane = relative_R + np.outer(relative_t, np.array([0.0, 0.0, 1.0])) / depth
    return source.K @ plane @ np.linalg.inv(reference.K)


def _source_indices(readings: list[RGBReading], index: int, max_sources: int = 3):
    reference = readings[index]
    forward = reference.Rt[2, :3]
    candidates = []
    for j, source in enumerate(readings):
        if j == index:
            continue
        angle_score = float(np.dot(forward, source.Rt[2, :3]))
        baseline = float(np.linalg.norm(
            reference.cam_position - source.cam_position
        ))
        if angle_score >= -0.05 and baseline >= 50.0:
            candidates.append((angle_score, -baseline, j))
    candidates.sort(reverse=True)
    return [item[2] for item in candidates[:max_sources]]


def plane_sweep_depth(
    readings: list[RGBReading],
    heightmap: HeightmapReading,
    *,
    depth_planes: int = 72,
    min_texture: float = 0.018,
    max_cost: float = 0.42,
    min_uniqueness: float = 0.012,
) -> list[DepthEstimate]:
    """Оценить depth maps без foreground segmentation."""
    if len(readings) < 2:
        raise ValueError("Plane sweep требует минимум две RGB-камеры")
    bounds = _volume_bounds(heightmap)
    height_interp = RegularGridInterpolator(
        (heightmap.y_coords, heightmap.x_coords), heightmap.height,
        method="nearest", bounds_error=False, fill_value=np.nan,
    )
    features = [_features(reading.rgb) for reading in readings]
    outputs = []
    for ref_index, reference in enumerate(readings):
        source_indices = _source_indices(readings, ref_index)
        height, width = reference.rgb.shape[:2]
        if not source_indices:
            empty = np.full((height, width), np.nan, np.float32)
            outputs.append(DepthEstimate(
                reference, empty, np.zeros_like(empty),
                np.full_like(empty, np.inf),
            ))
            continue

        ref_feature, texture = features[ref_index]
        yy, xx = np.mgrid[0:height, 0:width]
        pixels = np.stack((xx, yy, np.ones_like(xx)), axis=2).reshape(-1, 3)
        rays = pixels @ np.linalg.inv(reference.K).T
        R, t = reference.Rt[:, :3], reference.Rt[:, 3]
        camera_center = -t @ R
        directions_world = rays @ R

        near, far = _depth_range(reference, bounds)
        inverse_depth = np.linspace(1.0 / far, 1.0 / near, depth_planes)
        hypotheses = 1.0 / inverse_depth
        best = np.full((height, width), np.inf, np.float32)
        second = np.full_like(best, np.inf)
        best_depth = np.full_like(best, np.nan)

        for depth in hypotheses:
            per_source = []
            for source_index in source_indices:
                H = _homography(reference, readings[source_index], float(depth))
                warped = cv2.warpPerspective(
                    features[source_index][0], H, (width, height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
                valid = cv2.warpPerspective(
                    np.ones(readings[source_index].rgb.shape[:2], np.uint8),
                    H, (width, height),
                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                ).astype(bool)
                cost = np.mean(np.abs(ref_feature - warped), axis=2)
                cost = cv2.boxFilter(cost, -1, (5, 5), normalize=True)
                cost[~valid] = np.inf
                per_source.append(cost)
            costs = np.stack(per_source)
            # Лучшее перекрывающееся наблюдение; cross-view consistency ниже
            # не позволяет единственной случайной паре подтвердить точку.
            photo_cost = np.min(costs, axis=0)

            world = camera_center + directions_world * float(depth)
            laser_h = height_interp(world[:, [1, 0]])
            inside = (
                np.isfinite(laser_h) & (world[:, 2] >= 1.0)
                & (world[:, 2] <= laser_h + 3.0)
            ).reshape(height, width)
            photo_cost[~inside] = np.inf

            better = photo_cost < best
            second = np.where(better, best, np.minimum(second, photo_cost))
            best = np.where(better, photo_cost, best)
            best_depth = np.where(better, depth, best_depth)

        uniqueness = np.zeros_like(best)
        finite_pair = np.isfinite(second) & np.isfinite(best)
        uniqueness[finite_pair] = second[finite_pair] - best[finite_pair]
        accepted = (
            np.isfinite(best_depth) & (texture >= min_texture)
            & (best <= max_cost) & (uniqueness >= min_uniqueness)
        )
        confidence = np.zeros_like(best)
        confidence[accepted] = np.clip(
            uniqueness[accepted] / (best[accepted] + 0.03), 0.0, 1.0
        )
        best_depth[~accepted] = np.nan
        outputs.append(DepthEstimate(
            reference, best_depth.astype(np.float32), confidence, best,
        ))
    return outputs


def _sample_depth(depth: np.ndarray, u: np.ndarray, v: np.ndarray):
    return cv2.remap(
        depth, u.astype(np.float32).reshape(-1, 1),
        v.astype(np.float32).reshape(-1, 1), interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan,
    ).ravel()


def fuse_depth_maps(
    estimates: list[DepthEstimate],
    *,
    consistency_mm: float = 8.0,
    relative_tolerance: float = 0.025,
    min_support: int = 1,
):
    """Cross-view consistency и объединение depth maps в world cloud."""
    clouds, confidences = [], []
    for i, estimate in enumerate(estimates):
        valid = np.isfinite(estimate.depth) & (estimate.depth > 0)
        v, u = np.where(valid)
        if not len(u):
            continue
        d = estimate.depth[v, u].astype(float)
        rays = np.stack((
            (u - estimate.reading.K[0, 2]) / estimate.reading.K[0, 0],
            (v - estimate.reading.K[1, 2]) / estimate.reading.K[1, 1],
            np.ones_like(d),
        ), axis=1)
        camera = rays * d[:, None]
        R, t = estimate.reading.Rt[:, :3], estimate.reading.Rt[:, 3]
        world = (camera - t) @ R
        support = np.zeros(len(world), np.uint8)
        for j, other in enumerate(estimates):
            if i == j:
                continue
            camera_j = world @ other.reading.Rt[:, :3].T + other.reading.Rt[:, 3]
            z = camera_j[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                uj = other.reading.K[0, 0] * camera_j[:, 0] / z + other.reading.K[0, 2]
                vj = other.reading.K[1, 1] * camera_j[:, 1] / z + other.reading.K[1, 2]
            observed = _sample_depth(other.depth, uj, vj)
            tolerance = np.maximum(consistency_mm, relative_tolerance * z)
            support += (
                np.isfinite(observed) & (z > 0)
                & (np.abs(observed - z) <= tolerance)
            ).astype(np.uint8)
        keep = support >= int(min_support)
        clouds.append(world[keep])
        confidences.append(
            estimate.confidence[v, u][keep] * np.clip(support[keep] / 2.0, 0.5, 1.0)
        )
    if not clouds:
        return np.zeros((0, 3), float), np.zeros(0, float)
    return np.vstack(clouds), np.concatenate(confidences)


def reconstruct_from_rgbd_cloud(
    camera_points: np.ndarray,
    camera_confidence: np.ndarray,
    heightmap: HeightmapReading,
    *,
    voxel: float = 3.0,
    margin: float = 6.0,
) -> Reconstruction:
    """Surface cloud + laser points -> filled occupancy и Marching Cubes."""
    valid_h = np.isfinite(heightmap.height)
    yy, xx = np.meshgrid(heightmap.y_coords, heightmap.x_coords, indexing="ij")
    laser_points = np.column_stack((
        xx[valid_h], yy[valid_h], heightmap.height[valid_h]
    ))
    # Нижняя контактная граница берётся из laser footprint, не из image mask.
    bottom = np.column_stack((xx[valid_h], yy[valid_h], np.full(valid_h.sum(), 1.0)))
    all_surface = np.vstack((camera_points, laser_points[::2], bottom[::3]))
    lo = all_surface.min(axis=0) - margin
    lo[2] = 0.0
    hi = all_surface.max(axis=0) + margin
    shape = np.maximum(np.ceil((hi - lo) / voxel).astype(int) + 1, 2)
    index = np.floor((all_surface - lo) / voxel).astype(int)
    index = np.clip(index, 0, shape - 1)
    surface = np.zeros(tuple(shape), bool)
    surface[tuple(index.T)] = True
    surface = ndimage.binary_dilation(surface, iterations=1)
    surface = ndimage.binary_closing(surface, iterations=1)

    fills = []
    for axis in range(3):
        moved = np.moveaxis(surface, axis, 0)
        filled = np.zeros_like(moved)
        for i, section in enumerate(moved):
            filled[i] = ndimage.binary_fill_holes(section)
        fills.append(np.moveaxis(filled, 0, axis))
    # Два независимых направления должны подтвердить interior.
    occ = sum(item.astype(np.uint8) for item in fills) >= 2
    occ |= surface
    state = np.where(occ, UNKNOWN, FREE).astype(np.uint8)
    state[surface] = OCCUPIED

    inside = ndimage.distance_transform_edt(occ)
    outside = ndimage.distance_transform_edt(~occ)
    field = ((inside - outside) * voxel).astype(np.float32)
    points_index = np.argwhere(occ)
    points = lo + (points_index + 0.5) * voxel

    surface_points = np.zeros((0, 3), float)
    surface_faces = np.zeros((0, 3), np.int32)
    surface_normals = np.zeros((0, 3), float)
    try:
        from skimage.measure import marching_cubes
        vertices, faces, normals, _ = marching_cubes(
            field, level=0.0, spacing=(voxel,) * 3
        )
        surface_points = vertices + lo
        surface_faces = faces.astype(np.int32)
        surface_normals = normals
    except (ImportError, ValueError):
        pass
    mean_confidence = float(np.mean(camera_confidence)) if len(camera_confidence) else 0.0
    return Reconstruction(
        origin=lo, voxel=voxel, occ=occ, points=points,
        surface_points=surface_points, surface_faces=surface_faces,
        surface_normals=surface_normals,
        surface_confidence=np.full(len(surface_points), mean_confidence),
        surface_uncertainty_mm=np.full(
            len(surface_points), voxel / max(mean_confidence, 0.1)
        ),
        surface_source=np.zeros(len(surface_points), np.uint8),
        measured_points=laser_points, field=field, state=state,
        refinement_status="mask_free_mvs",
    )


def reconstruct_from_depth_constraints(
    estimates: list[DepthEstimate],
    heightmap: HeightmapReading,
    *,
    voxel: float = 3.0,
    margin: float = 6.0,
    depth_hole_radius_px: float = 2.0,
) -> Reconstruction:
    """Fuse mask-free MVS depth maps as calibrated free-space constraints.

    A depth value ``D_m(p)`` says that space on the camera ray before the
    observed surface is free.  Thus, for a grid point projected into ``p``,
    ``z_cam - D_m(p)`` is negative in measured free space and positive behind
    the surface.  Intersecting these half-spaces with ``0 <= z <= H(x,y)``
    gives a closed conservative volume without foreground silhouettes.

    Invalid depth pixels make no statement.  A very small nearest-neighbour
    expansion only bridges raster holes; it is bounded in image space and is
    not foreground segmentation.
    """
    valid_h = np.isfinite(heightmap.height)
    yi, xi = np.where(valid_h)
    if not len(xi):
        raise ValueError("Пустая laser height map")
    lo = np.array((
        heightmap.x_coords[xi].min() - margin,
        heightmap.y_coords[yi].min() - margin,
        0.0,
    ), float)
    hi = np.array((
        heightmap.x_coords[xi].max() + margin,
        heightmap.y_coords[yi].max() + margin,
        float(np.nanmax(heightmap.height)) + margin,
    ), float)
    shape = np.maximum(np.ceil((hi - lo) / voxel).astype(int) + 1, 2)
    gx = lo[0] + (np.arange(shape[0]) + 0.5) * voxel
    gy = lo[1] + (np.arange(shape[1]) + 0.5) * voxel
    gz = lo[2] + (np.arange(shape[2]) + 0.5) * voxel
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    flat_world = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

    height_interp = RegularGridInterpolator(
        (heightmap.y_coords, heightmap.x_coords), heightmap.height,
        method="nearest", bounds_error=False, fill_value=np.nan,
    )
    sampled_h = height_interp(flat_world[:, [1, 0]])
    laser_field = sampled_h - flat_world[:, 2]
    laser_field[~np.isfinite(sampled_h)] = -voxel
    # The conveyor is a known support plane and closes the volume below.
    field = np.minimum(laser_field, flat_world[:, 2])
    camera_support = np.zeros(len(flat_world), np.uint8)
    boundary_support = np.zeros(len(flat_world), np.uint8)
    free_evidence = np.zeros(len(flat_world), np.uint8)

    for estimate in estimates:
        depth = np.asarray(estimate.depth, np.float32)
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any():
            continue
        distance, nearest = ndimage.distance_transform_edt(
            ~valid, return_indices=True
        )
        expanded_valid = distance <= float(depth_hole_radius_px)
        dense_depth = depth[tuple(nearest)]

        R = estimate.reading.Rt[:, :3]
        t = estimate.reading.Rt[:, 3]
        camera = flat_world @ R.T + t
        z_cam = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (estimate.reading.K[0, 0] * camera[:, 0] / z_cam
                 + estimate.reading.K[0, 2])
            v = (estimate.reading.K[1, 1] * camera[:, 1] / z_cam
                 + estimate.reading.K[1, 2])
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        inside = (
            (z_cam > 0) & (ui >= 0) & (vi >= 0)
            & (ui < depth.shape[1]) & (vi < depth.shape[0])
        )
        observed = np.full(len(flat_world), np.nan, np.float32)
        indices = np.where(inside)[0]
        if len(indices):
            keep = expanded_valid[vi[indices], ui[indices]]
            indices = indices[keep]
            observed[indices] = dense_depth[vi[indices], ui[indices]]
        has_depth = np.isfinite(observed)
        if not has_depth.any():
            continue
        camera_field = z_cam - observed
        field[has_depth] = np.minimum(field[has_depth], camera_field[has_depth])
        camera_support[has_depth] += 1
        boundary_support[np.abs(camera_field) <= voxel] += 1
        free_evidence[camera_field < -voxel] += 1

    field = field.reshape(tuple(shape)).astype(np.float32)
    occ = field >= 0.0
    state = np.where(occ, UNKNOWN, FREE).astype(np.uint8)
    supported = boundary_support.reshape(tuple(shape)) > 0
    state[occ & supported] = OCCUPIED
    points_index = np.argwhere(occ)
    points = lo + (points_index + 0.5) * voxel

    surface_points = np.zeros((0, 3), float)
    surface_faces = np.zeros((0, 3), np.int32)
    surface_normals = np.zeros((0, 3), float)
    try:
        from skimage.measure import marching_cubes
        vertices, faces, normals, _ = marching_cubes(
            field, level=0.0, spacing=(voxel,) * 3
        )
        surface_points = vertices + lo + 0.5 * voxel
        surface_faces = faces.astype(np.int32)
        surface_normals = normals
    except (ImportError, ValueError):
        pass

    yy_h, xx_h = np.meshgrid(
        heightmap.y_coords, heightmap.x_coords, indexing="ij"
    )
    laser_points = np.column_stack((
        xx_h[valid_h], yy_h[valid_h], heightmap.height[valid_h]
    ))
    support_grid = camera_support.reshape(tuple(shape))
    laser_grid = np.abs(laser_field.reshape(tuple(shape))) <= voxel
    mean_support = np.clip(support_grid.astype(float) / 2.0, 0.0, 1.0)
    if len(surface_points):
        local = np.clip(
            np.rint((surface_points - lo - 0.5 * voxel) / voxel).astype(int),
            0, shape - 1,
        )
        confidence = mean_support[tuple(local.T)]
        confidence = np.maximum(confidence, 0.7 * laser_grid[tuple(local.T)])
    else:
        confidence = np.zeros(0, float)
    return Reconstruction(
        origin=lo, voxel=voxel, occ=occ, points=points,
        surface_points=surface_points, surface_faces=surface_faces,
        surface_normals=surface_normals,
        surface_confidence=confidence,
        surface_uncertainty_mm=np.full(len(surface_points), voxel),
        surface_source=np.zeros(len(surface_points), np.uint8),
        measured_points=laser_points, field=field, state=state,
        camera_support=support_grid,
        camera_boundary_support=boundary_support.reshape(tuple(shape)),
        free_evidence=free_evidence.reshape(tuple(shape)),
        laser_support=laser_grid,
        refinement_status="mask_free_depth_fusion",
    )


def mask_free_reconstruction(
    readings: list[RGBReading | HeightmapReading],
    *,
    voxel: float = 3.0,
    depth_planes: int = 72,
):
    rgb = [reading for reading in readings if isinstance(reading, RGBReading)]
    heightmap = next(
        reading for reading in readings if isinstance(reading, HeightmapReading)
    )
    depths = plane_sweep_depth(rgb, heightmap, depth_planes=depth_planes)
    points, confidence = fuse_depth_maps(depths)
    recon = reconstruct_from_depth_constraints(
        depths, heightmap, voxel=voxel
    )
    return recon, depths, points
