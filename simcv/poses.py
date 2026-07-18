"""Детерминированные позы товара для проверки устойчивости к поворотам."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from .meshio import rest_on_conveyor


@dataclass(frozen=True)
class PoseSpec:
    name: str
    euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    xy_mm: tuple[float, float] = (0.0, 0.0)


POSE_SUITE = (
    PoseSpec("natural"),
    PoseSpec("yaw45", (0.0, 0.0, 45.0)),
    PoseSpec("yaw90_shift", (0.0, 0.0, 90.0), (45.0, -30.0)),
    PoseSpec("roll90_shift", (90.0, 0.0, 0.0), (-35.0, 25.0)),
    PoseSpec("oblique", (25.0, 15.0, 30.0), (30.0, 20.0)),
)


def apply_pose(mesh: trimesh.Trimesh, pose: PoseSpec) -> trimesh.Trimesh:
    """Повернуть около центра, снова положить на z=0 и сдвинуть по ленте."""
    out = mesh.copy()
    out.apply_translation(-np.asarray(out.bounding_box.centroid, dtype=float))
    angles = np.deg2rad(np.asarray(pose.euler_deg, dtype=float))
    transform = trimesh.transformations.euler_matrix(*angles, axes="sxyz")
    out.apply_transform(transform)
    out = rest_on_conveyor(out, center_xy=True)
    out.apply_translation([pose.xy_mm[0], pose.xy_mm[1], 0.0])
    return out


def pose_by_name(name: str) -> PoseSpec:
    for pose in POSE_SUITE:
        if pose.name == name:
            return pose
    raise KeyError(f"Неизвестная поза {name!r}; доступны: "
                   f"{', '.join(p.name for p in POSE_SUITE)}")
