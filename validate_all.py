#!/usr/bin/env python3
"""Батч-валидация: сенсорный пайплайн против эталона на всём тестовом наборе.

Сводит таблицу «оценка ↔ эталон» по 11 объектам и печатает метрику
корректности маршрутизации (доля совпавших категорий).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config
from run_simulation import run_pipeline

DATA = Path(__file__).parent / "data" / "doc-1782987733" / "Stl"


def main() -> int:
    files = sorted(list(DATA.glob("*.stl")) + list(DATA.glob("*.STL")))
    print(f"{'Объект':18} {'GT dims':15} {'EST dims':15} "
          f"{'GTk':>5} {'ESTk':>5} {'GT':>3} {'EST':>3}  ")
    print("-" * 74)
    ok = 0
    dim_err = []
    for f in files:
        _, recon, est, gt, _ = run_pipeline(f, use_noise=True, seed=0)
        g, e = gt.decision.dims_sorted, est.decision.dims_sorted
        dim_err.append(np.abs(np.array(g) - np.array(e)))
        same = est.decision.category == gt.decision.category
        ok += same
        gd = f"{g[0]:.0f}/{g[1]:.0f}/{g[2]:.0f}"
        ed = f"{e[0]:.0f}/{e[1]:.0f}/{e[2]:.0f}"
        print(f"{f.stem:18} {gd:15} {ed:15} "
              f"{gt.max_K:5.2f} {est.max_K:5.2f} "
              f"{gt.decision.category:>3} {est.decision.category:>3}  "
              f"{'OK' if same else 'MISMATCH'}")
    mean_err = np.mean(dim_err, axis=0)
    print("-" * 74)
    print(f"Совпадений категории: {ok}/{len(files)} "
          f"({100*ok/len(files):.0f}%)")
    print(f"Средняя ошибка габаритов (по осям): "
          f"{mean_err[0]:.1f}/{mean_err[1]:.1f}/{mean_err[2]:.1f} мм")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
