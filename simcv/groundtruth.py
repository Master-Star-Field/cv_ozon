"""Эталонная («гарантированная») оценка напрямую из STL.

Служит ground-truth для проверки сенсорной оценки и является реализацией
задачи 3 (автономный анализатор STL).

Метод «круг в сечении» — прямая реализация формального критерия «в ЛЮБОМ
сечении» (K = r/R > 0.8) с двумя мерами устойчивости, которые убирают
артефакты, не меняя сам порог:

1. Нарезка идёт вдоль трёх главных осей ориентированного bbox с ОТСТУПОМ от
   торцов — иначе на самом краю ловится вырожденный «колпачок» сечения
   (r≈R≈0) с ложным K=1.
2. Требуется ПЕРСИСТЕНТНОСТЬ: круглые сечения должны идти подряд минимум
   `min_run` штук (полоса вдоль оси), а не одним случайным срезом. Это прямо
   отражает мотивацию критерия из QA — «объект может катиться» — т.е. речь о
   теле вращения с устойчивой круглой образующей, а не о случайном гладком
   срезе. Мелкие/незначимые компоненты сечения отсекаются по площади.

Порог K не меняется (0.8, строго `>`) — устойчивость достигается фильтрацией
артефактов, а не подгонкой порога.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from shapely.geometry import MultiPolygon

from . import classify, geometry
from .geometry import SectionCircularity


@dataclass
class AxisProfile:
    axis: int
    heights: np.ndarray          # смещения сечений вдоль оси от центра, мм
    K: np.ndarray                # K каждого сечения (0, если сечение пустое)
    longest_run: int = 0         # макс. число подряд идущих круглых сечений
    run_span_mm: float = 0.0     # длина этой полосы вдоль оси, мм


@dataclass
class GroundTruth:
    aabb_dims: np.ndarray
    obb_dims: np.ndarray
    max_K: float
    best_hit: "SliceHit | None"
    decision: classify.Decision
    profiles: list[AxisProfile] = field(default_factory=list)
    is_round: bool = False

    def summary(self) -> str:
        dx, dy, dz = self.aabb_dims
        sd = self.decision.dims_sorted
        lines = [
            f"AABB (X×Y×Z): {dx:.1f} × {dy:.1f} × {dz:.1f} мм",
            f"OBB  (ребра): {self.obb_dims[0]:.1f} × {self.obb_dims[1]:.1f} × "
            f"{self.obb_dims[2]:.1f} мм",
            f"Отсортировано:  {sd[0]:.1f} / {sd[1]:.1f} / {sd[2]:.1f} мм",
            f"max K = {self.max_K:.3f} (порог {geometry.K_THRESHOLD}); "
            f"круг в сечении: {self.is_round}",
            f"Категория: {self.decision.category} — {self.decision.zone_desc}",
            f"Причина:   {self.decision.reason}",
        ]
        for p in self.profiles:
            lines.append(
                f"  ось {p.axis}: maxK={p.K.max():.3f}  "
                f"полоса круглости={p.longest_run} срезов (~{p.run_span_mm:.0f} мм)"
            )
        if self.best_hit is not None:
            h = self.best_hit
            lines.append(
                f"Пик круглости: ось {h.axis}, позиция {h.position:+.1f} мм, "
                f"r={h.circ.r_inscribed:.1f}, R={h.circ.R_circumscribed:.1f}"
            )
        return "\n".join(lines)


@dataclass
class SliceHit:
    axis: int
    position: float
    circ: SectionCircularity


def _obb(mesh: trimesh.Trimesh):
    box = mesh.bounding_box_oriented
    T = np.asarray(box.primitive.transform, dtype=float)
    return T[:3, 3], T[:3, :3], np.asarray(box.primitive.extents, dtype=float)


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    """Длина и стартовый индекс самой длинной серии True."""
    best = cur = 0
    best_start = start = 0
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def analyze_mesh(
    mesh: trimesh.Trimesh,
    n_slices: int = 80,
    raster_resolution: float | None = None,
    inset_frac: float = 0.03,
    inset_min_mm: float = 2.0,
    min_area: float = 25.0,
    min_run: int = 3,
    r_significance: float = 0.03,
) -> GroundTruth:
    """Эталонная оценка меша.

    n_slices       : число плоскостей на каждую из 3 осей.
    inset_*        : отступ от торцов оси (доля/минимум мм) — против колпачков.
    min_area       : минимальная площадь компоненты сечения, мм^2.
    min_run        : минимум подряд круглых сечений, чтобы признать «круг».
    r_significance : минимальный R описанной окружности как доля макс. габарита
                     (отсекает мелкие срезы у краёв).
    """
    aabb = np.asarray(mesh.bounds[1] - mesh.bounds[0], dtype=float)
    center, axes, extents = _obb(mesh)
    max_dim = float(np.max(extents))
    r_min = r_significance * max_dim

    profiles: list[AxisProfile] = []
    max_K = 0.0
    best_hit: SliceHit | None = None
    is_round = False

    for ai in range(3):
        ext = extents[ai]
        margin = max(inset_min_mm, inset_frac * ext)
        if ext - 2 * margin <= 0:
            margin = 0.0
        heights = np.linspace(-0.5 * ext + margin, 0.5 * ext - margin, n_slices)
        try:
            sections = mesh.section_multiplane(
                plane_origin=center, plane_normal=axes[:, ai], heights=heights
            )
        except Exception:
            sections = [None] * len(heights)

        Ks = np.zeros(len(heights))
        for i, sec in enumerate(sections):
            if sec is None:
                continue
            polys = getattr(sec, "polygons_full", None)
            if not polys:
                continue
            geom = polys[0] if len(polys) == 1 else MultiPolygon(list(polys))
            circ = geometry.section_max_circularity(
                geom, resolution=raster_resolution, min_area=min_area
            )
            if circ is None or circ.R_circumscribed < r_min:
                continue
            Ks[i] = circ.K
            if circ.K > max_K:
                max_K = circ.K
                best_hit = SliceHit(axis=ai, position=float(heights[i]), circ=circ)

        run, _ = _longest_run(Ks > geometry.K_THRESHOLD)
        step = (heights[1] - heights[0]) if len(heights) > 1 else 0.0
        prof = AxisProfile(
            axis=ai,
            heights=heights,
            K=Ks,
            longest_run=run,
            run_span_mm=float(run * abs(step)),
        )
        profiles.append(prof)
        if run >= min_run:
            is_round = True

    # Категория: габариты (по AABB) имеют приоритет; форма — по устойчивому признаку.
    # max_K передаётся в classify только когда роундность подтверждена персистентностью,
    # иначе формальный флаг круга гасится (одиночный срез не считается телом вращения).
    effective_K = max_K if is_round else min(max_K, geometry.K_THRESHOLD)
    decision = classify.classify(aabb, effective_K)

    return GroundTruth(
        aabb_dims=aabb,
        obb_dims=extents,
        max_K=float(max_K),
        best_hit=best_hit,
        decision=decision,
        profiles=profiles,
        is_round=is_round,
    )
