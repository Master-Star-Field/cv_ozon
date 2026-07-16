#!/usr/bin/env python3
"""Честное A/B-сравнение старой и новой конфигураций камер на одних STL."""
from __future__ import annotations

import argparse
from time import perf_counter

from simcv import config
from simcv.paths import DATA
from simcv.pipeline import simulate_stl


def main() -> int:
    ap = argparse.ArgumentParser(description="Сравнить old/new конфигурации камер")
    ap.add_argument("--data", default=str(DATA), help="каталог с STL")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", action="store_true", help="включить одинаковый шум")
    ap.add_argument("--refinement", choices=("off", "auto", "always"),
                    default="auto")
    args = ap.parse_args()

    from pathlib import Path
    data = Path(args.data)
    files = sorted(data.glob("*.stl")) + sorted(data.glob("*.STL"))
    if not files:
        ap.error(f"STL не найдены: {data}")

    rows = []
    totals = {name: {"ok": 0, "time": 0.0} for name in config.CAMERA_CONFIGS}
    for path in files:
        results = {}
        for name, cameras in config.CAMERA_CONFIGS.items():
            t0 = perf_counter()
            _, _, est, gt, _ = simulate_stl(
                path, use_noise=args.noise, seed=args.seed, cameras=cameras,
                refinement=args.refinement, camera_input="masks",
            )
            elapsed = perf_counter() - t0
            ok = est.decision.category == gt.decision.category
            totals[name]["ok"] += int(ok)
            totals[name]["time"] += elapsed
            results[name] = (est, gt, ok, elapsed)
        rows.append((path, results))

    print(
        f"Условия: noise={args.noise}, seed={args.seed}, files={len(files)}, "
        f"refinement={args.refinement}"
    )
    print("объект\tGT\told(cat/K/time)\tnew(cat/K/time)\tлучше")
    for path, r in rows:
        old, new = r["old"], r["new"]
        if old[2] != new[2]:
            better = "old" if old[2] else "new"
        else:
            better = "="
        print(
            f"{path.stem}\t{old[1].decision.category}\t"
            f"{old[0].decision.category}/{old[0].max_K:.3f}/{old[3]:.2f}s\t"
            f"{new[0].decision.category}/{new[0].max_K:.3f}/{new[3]:.2f}s\t{better}"
        )
    for name, total in totals.items():
        print(
            f"{name}: {total['ok']}/{len(files)}, "
            f"mean={total['time']/len(files):.2f}s, total={total['time']:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
