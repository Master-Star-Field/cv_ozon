#!/usr/bin/env python3
"""Brute-force поиск круглых сечений в STL перебором ориентаций (задача 2).

Идея: критерий «круг в ЛЮБОМ сечении» проверяется не только вдоль трёх главных
осей (как в `analyze_stl.py`), а перебором ориентаций секущей плоскости по двум
углам (полярный θ и азимут φ) — «прокрутка модели в двух осях». На каждой
ориентации берётся ИСТИННОЕ плоское сечение (набор срезов вдоль нормали), для
каждого среза считается similarity = K = r_вписанной / R_описанной. Объект
относится к «круглым», если найдена ориентация, где круглые срезы (K > порога)
идут устойчивой полосой вдоль нормали (персистентность — как в groundtruth,
чтобы случайный гладкий срез не давал ложный HIT).

Выводит габариты объекта и «есть/нет круглого сечения», а при попадании
сохраняет картинку найденного сечения (2D-контур с вписанной/описанной
окружностями), 3D-контекст с секущей плоскостью и JSON с параметрами.

Примеры:
    python sweep_sections.py "data/doc-1782987733/Stl/Цилиндр.stl"
    python sweep_sections.py --all
    python sweep_sections.py ".../Короб 300х200х200.stl" --step 10 --no-save
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPolygon

from simcv import classify, geometry, meshio
from simcv.geometry import SectionCircularity
from simcv.groundtruth import _longest_run, _obb

DATA_DIR = Path(__file__).parent / "data" / "doc-1782987733" / "Stl"
OUT = Path(__file__).parent / "out"


def direction(theta: float, phi: float) -> np.ndarray:
    """Единичный вектор из полярного θ и азимута φ (радианы)."""
    st, ct = np.sin(theta), np.cos(theta)
    return np.array([st * np.cos(phi), st * np.sin(phi), ct], dtype=float)


@dataclass
class SweepHit:
    theta_deg: float
    phi_deg: float
    normal: tuple[float, float, float]
    offset: float          # смещение среза вдоль нормали от центра, мм
    K: float
    r_inscribed: float
    R_circumscribed: float
    run_span_mm: float     # длина полосы круглых срезов вдоль нормали, мм
    circ: SectionCircularity | None = None  # для отрисовки (не сериализуется)


@dataclass
class SweepResult:
    name: str
    aabb: np.ndarray
    obb: np.ndarray
    is_round: bool
    max_K: float
    best: SweepHit | None
    n_sections: int
    elapsed_s: float
    category: str
    reason: str

    def summary(self) -> str:
        dx, dy, dz = self.aabb
        sd = tuple(np.sort(self.aabb)[::-1])
        lines = [
            f"Габариты AABB (X×Y×Z): {dx:.1f} × {dy:.1f} × {dz:.1f} мм",
            f"Габариты OBB (рёбра):  {self.obb[0]:.1f} × {self.obb[1]:.1f} × {self.obb[2]:.1f} мм",
            f"Отсортировано по убыв.: {sd[0]:.1f} / {sd[1]:.1f} / {sd[2]:.1f} мм",
            f"Круглое сечение: {'ЕСТЬ' if self.is_round else 'нет'}  "
            f"(max K = {self.max_K:.3f}, порог {geometry.K_THRESHOLD})",
            f"Категория: {self.category} — {self.reason}",
            f"Просмотрено сечений: {self.n_sections}  за {self.elapsed_s:.2f} с",
        ]
        if self.best is not None:
            b = self.best
            lines.append(
                f"Лучшая ориентация: θ={b.theta_deg:.0f}° φ={b.phi_deg:.0f}° "
                f"offset={b.offset:+.1f} мм  r={b.r_inscribed:.1f} R={b.R_circumscribed:.1f} "
                f"K={b.K:.3f}  полоса круглости ~{b.run_span_mm:.0f} мм"
            )
        return "\n".join(lines)


def _extent_along(mesh, n: np.ndarray) -> float:
    """Протяжённость меша вдоль направления n (мм)."""
    proj = mesh.vertices @ n
    return float(proj.max() - proj.min())


def _slice_K(section, min_area: float, r_min: float) -> SectionCircularity | None:
    """K для одного среза (Path2D) с отсевом мелких компонент."""
    if section is None:
        return None
    polys = getattr(section, "polygons_full", None)
    if not polys:
        return None
    geom = polys[0] if len(polys) == 1 else MultiPolygon(list(polys))
    circ = geometry.section_max_circularity(geom, min_area=min_area)
    if circ is None or circ.R_circumscribed < r_min:
        return None
    return circ


def _scan_orientation(mesh, center, n, n_offsets, inset_frac,
                      min_area, r_min, threshold):
    """Сканирует одну ориентацию: набор срезов вдоль нормали n.

    Возвращает (best_circ, best_off, run_span_mm, step_mm, всего_срезов):
    best_circ — SectionCircularity среза с максимальным K на этой ориентации;
    run_span_mm — длина самой длинной полосы круглых срезов вдоль нормали, мм.
    """
    ext = _extent_along(mesh, n)
    if ext <= 0:
        return None, 0.0, 0.0, 0.0, 0
    margin = max(2.0, inset_frac * ext)
    if ext - 2 * margin <= 0:
        margin = 0.0
    heights = np.linspace(-0.5 * ext + margin, 0.5 * ext - margin, n_offsets)
    try:
        sections = mesh.section_multiplane(
            plane_origin=center, plane_normal=n, heights=heights
        )
    except Exception:
        return None, 0.0, 0.0, 0.0, 0

    circs: list[SectionCircularity | None] = []
    for sec in sections:
        circs.append(_slice_K(sec, min_area, r_min))
    Ks = np.array([c.K if c is not None else 0.0 for c in circs])

    step = abs(heights[1] - heights[0]) if len(heights) > 1 else 0.0
    run_len, _ = _longest_run(Ks > threshold)
    run_span_mm = run_len * step
    # лучший (максимальный K) срез на ориентации — для ранжирования и картинки
    j = int(np.argmax(Ks))
    best_circ = circs[j] if Ks[j] > 0 else None
    best_off = float(heights[j])
    return best_circ, best_off, run_span_mm, step, len(heights)


def _make_hit(th, ph, circ, off, run_span_mm) -> SweepHit:
    n = direction(th, ph)
    return SweepHit(
        theta_deg=float(np.rad2deg(th)), phi_deg=float(np.rad2deg(ph)),
        normal=tuple(float(x) for x in n), offset=off, K=float(circ.K),
        r_inscribed=circ.r_inscribed, R_circumscribed=circ.R_circumscribed,
        run_span_mm=float(run_span_mm), circ=circ)


def analyze(mesh, step_deg: float = 15.0, n_offsets_coarse: int = 7,
            n_offsets_confirm: int = 41, threshold: float = geometry.K_THRESHOLD,
            min_span_mm: float = 15.0, top_candidates: int = 6,
            inset_frac: float = 0.06, min_area: float = 25.0,
            r_significance: float = 0.03, aabb=None, obb=None,
            name: str = "") -> SweepResult:
    """Перебор ориентаций и поиск устойчивого круглого сечения.

    Двухфазно: (1) грубый перебор ориентаций с редкими срезами ранжирует
    ориентации по максимальному K; (2) для лучших ориентаций — плотный скан
    срезов вдоль нормали, круг подтверждается, если круглые срезы образуют
    ПОЛОСУ длиной ≥ min_span_mm (персистентность в мм, не зависит от разрешения).

    aabb/obb передаются по ПОЛНОМУ мешу (точность габаритов), `mesh` может быть
    децимированным (скорость сечений). Габаритный приоритет: объект вне габаритов
    → C сразу, дорогой перебор формы пропускается.
    """
    t0 = time.time()
    center = np.asarray(mesh.bounding_box.centroid, dtype=float)
    if aabb is None:
        aabb = meshio.aabb_dims(mesh)
    if obb is None:
        _, _, obb = _obb(mesh)
    extents = np.asarray(obb, float)
    r_min = r_significance * float(np.max(extents))

    # Короткое замыкание по габаритам (приоритет габаритов над формой).
    fits, _ = classify.size_fits(aabb)
    if not fits:
        dec = classify.classify(aabb, 0.0)
        return SweepResult(name=name, aabb=aabb, obb=extents, is_round=False,
                           max_K=0.0, best=None, n_sections=0,
                           elapsed_s=time.time() - t0, category=dec.category,
                           reason=dec.reason)

    thetas = np.deg2rad(np.arange(0.0, 90.0 + 1e-9, step_deg))
    phis = np.deg2rad(np.arange(0.0, 180.0, step_deg))

    n_sections = 0
    max_K = 0.0
    best: SweepHit | None = None            # лучшая ориентация по одиночному K
    candidates: list[tuple[float, float, float]] = []  # (K, th, ph)
    is_round = False
    fine = np.deg2rad(step_deg / 3.0)

    def confirm(th, ph):
        """Плотный скан + локальное уточнение угла вокруг (th,ph).

        Возвращает True, если круглые срезы образуют полосу ≥ min_span_mm.
        Обновляет max_K и best.
        """
        nonlocal n_sections, max_K, best
        found = False
        for dth in (0.0, -fine, fine):
            for dph in (0.0, -fine, fine):
                tt = float(np.clip(th + dth, 0, np.pi / 2))
                pp = float((ph + dph) % np.pi)
                circ, off, span, _, cnt = _scan_orientation(
                    mesh, center, direction(tt, pp), n_offsets_confirm,
                    inset_frac, min_area, r_min, threshold)
                n_sections += cnt
                if circ is None:
                    continue
                max_K = max(max_K, circ.K)
                if span >= min_span_mm:
                    found = True
                    if best is None or span > best.run_span_mm or circ.K > best.K:
                        best = _make_hit(tt, pp, circ, off, span)
            if found:
                break
        return found

    # --- Фаза 1: грубый перебор ориентаций + инлайн-подтверждение -----------
    # Явно круглый срез (K с большим запасом) сразу подтверждаем плотным сканом
    # и, если полоса персистентна, прекращаем перебор («круг в любом сечении»).
    strong = threshold + 0.08
    for th in thetas:
        for ph in phis:
            circ, off, span, _, cnt = _scan_orientation(
                mesh, center, direction(th, ph), n_offsets_coarse,
                inset_frac, min_area, r_min, threshold)
            n_sections += cnt
            if circ is None:
                continue
            if circ.K > max_K:
                max_K = circ.K
                best = _make_hit(th, ph, circ, off, span)
            if circ.K > threshold:
                candidates.append((circ.K, th, ph))
            if circ.K > strong and confirm(th, ph):
                is_round = True
                break
        if is_round:
            break

    # --- Фаза 2: борьба за пограничные ориентации (K чуть выше порога) -------
    if not is_round:
        candidates.sort(reverse=True)
        for _, th, ph in candidates[:top_candidates]:
            if confirm(th, ph):
                is_round = True
                break

    effective_K = max_K if is_round else min(max_K, geometry.K_THRESHOLD)
    dec = classify.classify(aabb, effective_K)

    return SweepResult(
        name=name, aabb=aabb, obb=extents,
        is_round=is_round, max_K=float(max_K), best=best,
        n_sections=n_sections, elapsed_s=time.time() - t0,
        category=dec.category, reason=dec.reason,
    )


# --- Сохранение результатов -------------------------------------------------


def _section_polygon(mesh, center, hit: SweepHit):
    """Пере-нарезает меш на лучшей ориентации/offset -> shapely-полигон сечения."""
    n = np.asarray(hit.normal, float)
    try:
        secs = mesh.section_multiplane(plane_origin=np.asarray(center, float),
                                       plane_normal=n, heights=[hit.offset])
    except Exception:
        return None
    if not secs or secs[0] is None:
        return None
    polys = getattr(secs[0], "polygons_full", None)
    if not polys:
        return None
    return max(polys, key=lambda p: p.area)


def save_section_png(mesh, center, hit: SweepHit, path: Path, title: str) -> None:
    """Реальный контур сечения + вписанная (r) и описанная (R) окружности."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    circ = hit.circ
    fig, ax = plt.subplots(figsize=(5, 5))

    poly = _section_polygon(mesh, center, hit)
    if poly is not None:
        xe, ye = poly.exterior.xy
        ax.fill(xe, ye, facecolor="#cfe3ff", edgecolor="tab:blue", lw=1.8,
                label="сечение", zorder=1)
        for interior in poly.interiors:            # отверстия (шайба/кольцо)
            xi, yi = interior.xy
            ax.fill(xi, yi, facecolor="white", edgecolor="tab:blue", lw=1.0, zorder=1)

    cr = circ.center_inscribed
    cR = circ.center_circumscribed
    ax.add_patch(plt.Circle(cR, circ.R_circumscribed, fill=False, zorder=3,
                            color="tab:red", lw=1.5, label=f"R описанной={circ.R_circumscribed:.1f}"))
    ax.add_patch(plt.Circle(cr, circ.r_inscribed, fill=False, zorder=3,
                            color="tab:green", lw=1.5, label=f"r вписанной={circ.r_inscribed:.1f}"))
    ax.plot(*cR, "r+"); ax.plot(*cr, "g+")
    m = circ.R_circumscribed * 1.2
    ax.set_xlim(cR[0] - m, cR[0] + m); ax.set_ylim(cR[1] - m, cR[1] + m)
    ax.set_aspect("equal")
    ax.set_title(f"{title}\nK=r/R={hit.K:.3f}  θ={hit.theta_deg:.0f}° φ={hit.phi_deg:.0f}° "
                 f"offset={hit.offset:+.0f}мм")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def save_context_png(mesh, hit: SweepHit, center, path: Path) -> bool:
    """3D-рендер меша с секущей плоскостью (pyvista offscreen)."""
    try:
        import pyvista as pv
        n = np.asarray(hit.normal, float)
        faces = np.hstack([np.full((len(mesh.faces), 1), 3, np.int64),
                           mesh.faces]).ravel()
        pd = pv.PolyData(mesh.vertices, faces)
        origin = np.asarray(center, float) + n * hit.offset
        pl = pv.Plotter(off_screen=True, window_size=(700, 600))
        pl.add_mesh(pd, color="lightgray", opacity=0.55)
        plane = pv.Plane(center=origin, direction=n,
                         i_size=hit.R_circumscribed * 2.4,
                         j_size=hit.R_circumscribed * 2.4)
        pl.add_mesh(plane, color="tab:red", opacity=0.4)
        pl.add_text(f"K={hit.K:.3f}", font_size=12)
        pl.camera_position = "iso"
        pl.screenshot(str(path))
        pl.close()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  (3D-контекст не сохранён: {e})", file=sys.stderr)
        return False


def save_results(mesh, res: SweepResult, stem: str) -> list[Path]:
    if res.best is None or res.best.circ is None:
        return []
    d = OUT / f"{stem}_section"
    d.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    png = d / f"{stem}_section.png"
    save_section_png(mesh, mesh.bounding_box.centroid, res.best, png, title=stem)
    saved.append(png)
    ctx = d / f"{stem}_context.png"
    if save_context_png(mesh, res.best, mesh.bounding_box.centroid, ctx):
        saved.append(ctx)
    js = d / f"{stem}_section.json"
    payload = {k: v for k, v in asdict(res.best).items() if k != "circ"}
    payload.update({"is_round": res.is_round, "category": res.category,
                    "aabb_mm": [round(float(x), 2) for x in res.aabb]})
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    saved.append(js)
    return saved


def run_one(path: Path, args) -> SweepResult:
    full = meshio.load_mesh(path)
    # Габариты — по ПОЛНОМУ мешу (важно для пограничной Ручки 9 мм).
    aabb = meshio.aabb_dims(full)
    _, _, obb = _obb(full)
    # Сечения — по децимированному мешу (кратно быстрее на крупных моделях,
    # критерий K=r/R устойчив к упрощению ~1 см).
    sect_mesh = meshio.decimate_mesh(full, args.decimate) \
        if args.decimate > 0 and len(full.faces) > args.decimate else full
    res = analyze(sect_mesh, step_deg=args.step, threshold=args.threshold,
                  min_span_mm=args.span, aabb=aabb, obb=obb, name=path.stem)
    mesh = sect_mesh
    print(f"\n== {path.name} ==")
    print(res.summary())
    if res.is_round and not args.no_save:
        saved = save_results(mesh, res, path.stem)
        if saved:
            print("Сохранено:")
            for s in saved:
                print(f"  {s}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Brute-force круглые сечения STL (задача 2)")
    ap.add_argument("stl", nargs="?", help="путь к STL")
    ap.add_argument("--all", action="store_true", help="прогнать весь набор data/.../Stl")
    ap.add_argument("--step", type=float, default=15.0, help="шаг угла перебора, градусы")
    ap.add_argument("--threshold", type=float, default=geometry.K_THRESHOLD,
                    help="порог K=r/R (по умолчанию 0.8)")
    ap.add_argument("--span", type=float, default=15.0,
                    help="мин. длина полосы круглых срезов вдоль нормали, мм (HIT)")
    ap.add_argument("--decimate", type=int, default=6000,
                    help="цель по граням для сечений (0 = без децимации)")
    ap.add_argument("--no-save", action="store_true", help="не сохранять картинки")
    args = ap.parse_args(argv)

    if args.all:
        files = sorted(DATA_DIR.glob("*.stl")) + sorted(DATA_DIR.glob("*.STL"))
        rows = []
        for f in files:
            res = run_one(f, args)
            rows.append((f.stem, res))
        print("\n" + "=" * 70)
        print(f"{'Объект':<26}{'круг':>6}{'maxK':>8}{'кат':>5}{'t,с':>7}")
        print("-" * 70)
        for stem, r in rows:
            print(f"{stem:<26}{('ДА' if r.is_round else 'нет'):>6}"
                  f"{r.max_K:>8.3f}{r.category:>5}{r.elapsed_s:>7.2f}")
        return 0

    if not args.stl:
        ap.error("укажите STL-файл или --all")
    path = Path(args.stl)
    if not path.exists():
        print(f"Файл не найден: {path}", file=sys.stderr)
        return 1
    run_one(path, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
