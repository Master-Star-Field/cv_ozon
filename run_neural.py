#!/usr/bin/env python3
"""Нейросетевой CV-трек: оценка товара ТОЛЬКО из изображений камер (без лазера).

Рендерит объект с виртуальных камер, прогоняет выбранную нейросеть и печатает
оценку (габариты + круг в сечении + категория B/C/D) в сравнении с эталоном из
STL — тот же формат, что и `run_simulation.py`.

Методы:
  depth      — метрическая глубина (Depth Anything V2 / UniDepth) -> облако -> visual hull
  normals    — нормали (DSINE) -> признак тела вращения -> K
  tripo      — одноракурсная реконструкция (TripoSR) -> меш -> analyze_mesh
  pointcloud — классификатор облака точек (DGCNN) поверх depth-облака

Примеры:
    python run_neural.py --method depth --stl "data/doc-1782987733/Stl/Тарелка.stl"
    python run_neural.py --method depth --stl ".../Цилиндр.stl" --device cpu
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from simcv import groundtruth, meshio

OUT = Path(__file__).parent / "out" / "neural"


def save_artifacts(method: str, stem: str, mesh, est, gt) -> list[Path]:
    """Сохраняет изображения оценённого объекта: RGB-входы камер (что «видит»
    сеть) + 3-D реконструкцию (силуэтный hull) с оценённым bbox и таблицей
    оценка↔эталон. Возвращает список сохранённых файлов.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from simcv.neural import common, render
    from simcv import viz

    d = OUT / method
    d.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    views = render.conveyor_rig(mesh, n_side=5, elevation_deg=16, width=384, height=384)
    recon = common.silhouette_recon(views, voxel=3.0)

    # 1) монтаж RGB-входов камер (единственный вход нейросети — только камеры)
    n = len(views)
    cols = min(n, 3); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax, v in zip(axes, views):
        ax.imshow(v.rgb); ax.set_title(v.name, fontsize=8); ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    same = est.decision.category == gt.decision.category
    fig.suptitle(f"[{method}] {stem}  →  нейро={est.decision.category} "
                 f"эталон={gt.decision.category}  "
                 f"({'СОВПАДЕНИЕ' if same else 'РАСХОЖДЕНИЕ'})", fontsize=10)
    fig.tight_layout()
    inp = d / f"{stem}_inputs.png"
    fig.savefig(inp, dpi=100); plt.close(fig)
    saved.append(inp)

    # 2) 3-D реконструкция с оценённым bbox и таблицей оценка↔эталон
    try:
        views3d = viz.save_reconstruction_views(
            recon, est, gt, str(d / f"{stem}_recon"), azimuths=(45, 225))
        saved.extend(Path(p) for p in views3d)
    except Exception as e:  # noqa: BLE001
        print(f"  (3-D реконструкция не сохранена: {e})")
    return saved


def get_method(name: str):
    if name == "depth":
        from simcv.neural import depth
        return depth.estimate_mesh
    if name == "normals":
        from simcv.neural import normals
        return normals.estimate_mesh
    if name == "tripo":
        from simcv.neural import tripo
        return tripo.estimate_mesh
    if name == "pointcloud":
        from simcv.neural import pointcloud
        return pointcloud.estimate_mesh
    raise SystemExit(f"неизвестный метод: {name}")


def run(method: str, stl_path: Path, device: str = "cuda", **kw):
    mesh = meshio.rest_on_conveyor(meshio.load_mesh(stl_path))
    fn = get_method(method)
    t0 = time.time()
    est = fn(mesh, device=device, **kw)
    dt = time.time() - t0
    gt = groundtruth.analyze_mesh(meshio.load_mesh(stl_path))
    return est, gt, dt


def print_report(method, stl_path, est, gt, dt):
    print(f"\n=== [{method}] {stl_path.name} ===")
    print("[ЭТАЛОН из STL]")
    print("\n".join("  " + ln for ln in gt.summary().splitlines()))
    print(f"[ОЦЕНКА нейросети — только камеры, без лазера]  ({dt:.2f} с)")
    print("\n".join("  " + ln for ln in est.summary().splitlines()))
    same = est.decision.category == gt.decision.category
    print(f">> Категория: нейро={est.decision.category} эталон={gt.decision.category} "
          f"-> {'СОВПАДЕНИЕ' if same else 'РАСХОЖДЕНИЕ'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Нейро CV-трек (только камеры)")
    ap.add_argument("--method", required=True,
                    choices=["depth", "normals", "tripo", "pointcloud"])
    ap.add_argument("--stl", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--save", action="store_true",
                    help="сохранить изображения оценённого объекта в out/neural/")
    ap.add_argument("--backend", default=None, help="для normals: dsine | pca | depth_pca")
    args = ap.parse_args(argv)
    stl_path = Path(args.stl)
    if not stl_path.exists():
        ap.error(f"нет файла: {stl_path}")
    extra = {"backend": args.backend} if (args.method == "normals" and args.backend) else {}
    est, gt, dt = run(args.method, stl_path, device=args.device, **extra)
    print_report(args.method, stl_path, est, gt, dt)
    if args.save:
        mesh = meshio.rest_on_conveyor(meshio.load_mesh(stl_path))
        saved = save_artifacts(args.method, stl_path.stem, mesh, est, gt)
        print("Сохранено:")
        for s in saved:
            print(f"  {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
