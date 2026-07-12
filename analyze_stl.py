#!/usr/bin/env python3
"""Автономный эталонный анализатор STL (задача 3).

Принимает STL-файл, оценивает габариты и наличие «круга в сечении»
гарантированным методом (плотная нарезка вдоль главных осей, K = r/R) и
печатает итоговую категорию B/C/D.

Пример:
    python analyze_stl.py "data/doc-1782987733/Stl/Цилиндр.stl"
    python analyze_stl.py --all           # прогнать весь тестовый набор
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from simcv import groundtruth, meshio

DATA_DIR = Path(__file__).parent / "data" / "doc-1782987733" / "Stl"


def analyze_one(path: Path, n_slices: int = 60) -> groundtruth.GroundTruth:
    mesh = meshio.load_mesh(path)
    return groundtruth.analyze_mesh(mesh, n_slices=n_slices)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Эталонный анализатор STL (габариты + круг в сечении)")
    ap.add_argument("stl", nargs="?", help="путь к STL-файлу")
    ap.add_argument("--all", action="store_true", help="прогнать весь набор data/.../Stl")
    ap.add_argument("--slices", type=int, default=60, help="число сечений на ось")
    args = ap.parse_args(argv)

    if args.all:
        files = sorted(DATA_DIR.glob("*.stl")) + sorted(DATA_DIR.glob("*.STL"))
        print(f"{'Объект':<26} {'sorted dims (мм)':<24} {'maxK':>6}  cat")
        print("-" * 64)
        for f in files:
            gt = analyze_one(f, n_slices=args.slices)
            sd = gt.decision.dims_sorted
            dims = f"{sd[0]:.0f}/{sd[1]:.0f}/{sd[2]:.0f}"
            print(f"{f.stem:<26} {dims:<24} {gt.max_K:>6.3f}  {gt.decision.category}")
        return 0

    if not args.stl:
        ap.error("укажите STL-файл или --all")
    path = Path(args.stl)
    if not path.exists():
        print(f"Файл не найден: {path}", file=sys.stderr)
        return 1
    gt = analyze_one(path, n_slices=args.slices)
    print(f"== {path.name} ==")
    print(gt.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
