"""Общие 2D-примитивы поворота/переноса полигонов и рёберных нормалей.

Раньше эти три операции были независимо продублированы в
``simcv.tray_planner`` (батчевая форма — CEM перебирает B кандидатов сразу)
и ``simcv.projected_kinematics`` (одиночная форма — один расчёт на шаг).
Здесь — одна батчевая реализация; одиночный случай получается вызовом с
батчем размера 1, как это уже делал ``tray_planner.product_polygon`` для
диагностики/визуализации.
"""
from __future__ import annotations

import numpy as np


def rotate_polygon_batch(
    poly_local: np.ndarray, pivot: np.ndarray, angle: np.ndarray,
) -> np.ndarray:
    """poly_local: (N,2) вокруг pivot на угол angle: (B,) -> (B,N,2)."""
    c, s = np.cos(angle), np.sin(angle)
    rot = np.stack([
        np.stack([c, -s], axis=-1),
        np.stack([s, c], axis=-1),
    ], axis=1)  # (B,2,2)
    pivot = np.asarray(pivot, dtype=float)
    return np.matmul(poly_local, rot.transpose(0, 2, 1)) + pivot


def rotate_polygon(poly_local: np.ndarray, pivot: np.ndarray, angle: float) -> np.ndarray:
    """Одиночный случай ``rotate_polygon_batch``: poly_local (N,2) -> (N,2)."""
    pivot = np.asarray(pivot, dtype=float)
    angle_batch = np.array([angle], dtype=float)
    return rotate_polygon_batch(poly_local, pivot, angle_batch)[0]


def product_polygon_batch(
    center: np.ndarray, yaw: np.ndarray, contour: np.ndarray,
) -> np.ndarray:
    """Полигон товара в мировых XY. center: (B,2), yaw: (B,), contour: (M,2) — общий локальный контур на весь батч."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.stack([
        np.stack([c, -s], axis=-1),
        np.stack([s, c], axis=-1),
    ], axis=1)  # (B,2,2)
    return np.matmul(contour, rot.transpose(0, 2, 1)) + center[:, None, :]


def product_polygon(contour_local: np.ndarray, center: np.ndarray, yaw: float) -> np.ndarray:
    """Одиночный случай ``product_polygon_batch``: contour_local (N,2) -> (N,2)."""
    center_batch = np.asarray([center], dtype=float)
    yaw_batch = np.array([yaw], dtype=float)
    return product_polygon_batch(center_batch, yaw_batch, contour_local)[0]


def edge_normals_batch(poly: np.ndarray) -> np.ndarray:
    """Единичные нормали рёбер выпуклого полигона. poly: (B,N,2) -> (B,N,2)."""
    nxt = np.roll(poly, -1, axis=1)
    edge = nxt - poly
    normal = np.stack([-edge[..., 1], edge[..., 0]], axis=-1)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    return normal / norm


def edge_normals(poly: np.ndarray) -> np.ndarray:
    """Одиночный случай ``edge_normals_batch``: poly (N,2) -> (N,2)."""
    return edge_normals_batch(poly[None, :, :])[0]
