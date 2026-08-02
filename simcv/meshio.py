"""Загрузка и подготовка STL-мешей средствами ``trimesh``.

Единицы файлов — миллиметры (подтверждено на объектах «Короб», где размеры
зашиты в имени файла). Меш кладётся на плоскость конвейера z=0 и центрируется
по X/Y — это удобно и для рендера сцены, и для сенсорной реконструкции.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Загружает STL и возвращает единый Trimesh (склеивает сцены, если надо)."""
    m = trimesh.load(str(path), force="mesh")
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    if not isinstance(m, trimesh.Trimesh):
        raise ValueError(f"Не удалось загрузить меш из {path}")
    # Очистка меша через API trimesh 4.x.
    m.update_faces(m.nondegenerate_faces())
    m.merge_vertices()
    return m


def rest_on_conveyor(mesh: trimesh.Trimesh, center_xy: bool = True) -> trimesh.Trimesh:
    """Возвращает копию меша, лежащую на z=0 (нижняя грань на ленте).

    Ориентация НЕ меняется (STL уже задают «естественную» укладку); при желании
    здесь можно добавить укладку на наибольшую грань устойчивости.
    """
    out = mesh.copy()
    tr = np.zeros(3)
    lo = out.bounds[0]
    hi = out.bounds[1]
    tr[2] = -lo[2]  # низ на плоскость z=0
    if center_xy:
        tr[0] = -0.5 * (lo[0] + hi[0])
        tr[1] = -0.5 * (lo[1] + hi[1])
    out.apply_translation(tr)
    return out


def decimate_mesh(mesh: trimesh.Trimesh, target_faces: int = 2500) -> trimesh.Trimesh:
    """Упростить меш примерно до ``target_faces`` граней.

    Используется только на СЕНСОРНОМ пути: при допуске ~1 см упрощение почти не
    влияет на габариты и форму, но кратно ускоряет лазерный буфер глубины (цикл по
    граням). Эталон рассчитывается по полному мешу.

    Децимация выполняется через VTK (PyVista), поскольку ``trimesh`` требует
    дополнительный пакет ``fast_simplification``. Если граней мало, меш
    возвращается без изменений.
    """
    if len(mesh.faces) <= target_faces:
        return mesh
    try:
        import pyvista as pv

        faces = np.hstack(
            [np.full((len(mesh.faces), 1), 3, np.int64), mesh.faces]
        ).ravel()
        pd = pv.PolyData(mesh.vertices, faces)
        reduction = max(0.0, min(0.98, 1.0 - target_faces / len(mesh.faces)))
        dec = pd.decimate(reduction).triangulate()
        rf = dec.regular_faces
        out = trimesh.Trimesh(vertices=np.asarray(dec.points),
                              faces=np.asarray(rf), process=False)
        out.fix_normals()
        return out if len(out.faces) else mesh
    except Exception:
        return mesh


def aabb_dims(mesh: trimesh.Trimesh) -> np.ndarray:
    """Габариты осевого ограничивающего параллелепипеда (X, Y, Z), мм."""
    lo, hi = mesh.bounds
    return np.asarray(hi - lo, dtype=float)


def obb_frame(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Полный кадр ориентированного ограничивающего параллелепипеда.

    Возвращает (center, axes, extents): центр OBB, матрицу осей 3x3 (столбцы —
    единичные оси) и габариты вдоль них, мм.
    """
    box = mesh.bounding_box_oriented
    transform = np.asarray(box.primitive.transform, dtype=float)
    center = transform[:3, 3]
    axes = transform[:3, :3]
    extents = np.asarray(box.primitive.extents, dtype=float)
    return center, axes, extents


def obb_dims(mesh: trimesh.Trimesh) -> np.ndarray:
    """Габариты ориентированного ограничивающего параллелепипеда, мм."""
    return obb_frame(mesh)[2]
