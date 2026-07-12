#!/usr/bin/env python3
"""Батч-валидация нейро-метода по всем 11 тестовым объектам (нейро vs эталон).

Печатает таблицу: категория нейро / эталон, совпадение, время на объект.

    python validate_neural.py --method depth
    python validate_neural.py --method depth --device cpu
"""
from __future__ import annotations

import argparse
from pathlib import Path

from simcv import groundtruth, meshio
from run_neural import get_method, save_artifacts

DATA = Path(__file__).parent / "data" / "doc-1782987733" / "Stl"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["depth", "normals", "tripo", "pointcloud"])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--save", action="store_true",
                    help="сохранить изображения оценённых объектов в out/neural/")
    ap.add_argument("--skip", default="",
                    help="пропустить объекты (по подстроке имени, через запятую), напр. Шлем")
    ap.add_argument("--backend", default=None,
                    help="для normals: dsine | pca | depth_pca")
    args = ap.parse_args(argv)
    extra = {"backend": args.backend} if (args.method == "normals" and args.backend) else {}

    fn = get_method(args.method)
    files = sorted(DATA.glob("*.stl")) + sorted(DATA.glob("*.STL"))
    skip = [s.strip().lower() for s in args.skip.split(",") if s.strip()]
    if skip:
        files = [f for f in files if not any(s in f.stem.lower() for s in skip)]
    import time
    rows = []
    n_ok = 0
    for f in files:
        mesh = meshio.rest_on_conveyor(meshio.load_mesh(f))
        t0 = time.time()
        try:
            est = fn(mesh, device=args.device, **extra)
            dt = time.time() - t0
            gt = groundtruth.analyze_mesh(meshio.load_mesh(f))
            ok = est.decision.category == gt.decision.category
            n_ok += ok
            rows.append((f.stem, est.decision.category, gt.decision.category,
                         est.max_K, ok, dt))
            if args.save:
                save_artifacts(args.method, f.stem, mesh, est, gt)
        except Exception as e:  # noqa: BLE001
            rows.append((f.stem, "ERR", "-", 0.0, False, time.time() - t0))
            print(f"  {f.stem}: {type(e).__name__}: {e}")

    print(f"\n== Нейро-метод: {args.method} (device={args.device}) ==")
    print(f"{'Объект':<24}{'нейро':>6}{'эталон':>8}{'maxK':>7}{'ok':>4}{'t,с':>7}")
    print("-" * 60)
    for stem, c, gc, k, ok, dt in rows:
        print(f"{stem:<24}{c:>6}{gc:>8}{k:>7.3f}{('✓' if ok else '✗'):>4}{dt:>7.2f}")
    print("-" * 60)
    print(f"Совпадение с эталоном: {n_ok}/{len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
