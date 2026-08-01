#!/usr/bin/env python3
"""Регрессия simcv на большом наборе `webots/worlds/dataset`.

Набор (492 меша ModelNet40/Thingi10k, см. `webots/worlds/dataset/manifest.json`)
был добавлен отдельно от штатных 11 товаров как более широкая независимая
проверка классификатора B/C/D: `manifest.json` уже хранит габариты, max_K и
итоговую категорию, зафиксированные при подготовке набора. Этот скрипт
прогоняет ту же STL-эталонную оценку (`simcv.groundtruth.analyze_mesh`),
которой пользуется `categories.py` для штатных товаров, и сверяет её текущий
результат с сохранённой в manifest.json категорией — это ловит регрессии
`simcv.classify`/`simcv.geometry` на выборке, на порядок большей одиннадцати
демонстрационных товаров.
"""
from __future__ import annotations

import argparse
import json

from simcv import groundtruth
from simcv.meshio import load_mesh
from simcv.paths import ROOT

DATASET_ROOT = ROOT / "webots" / "worlds"
MANIFEST_PATH = DATASET_ROOT / "dataset" / "manifest.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="проверить только первые N записей манифеста (для быстрого прогона)",
    )
    parser.add_argument(
        "--category", default=None,
        help="проверить только записи с этой категорией ground truth (B/C/D)",
    )
    parser.add_argument(
        "--max-report", type=int, default=40,
        help="сколько расхождений печатать подробно",
    )
    args = parser.parse_args(argv)

    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if args.category:
        entries = [e for e in entries if e["category"] == args.category]
    if args.limit:
        entries = entries[: args.limit]
    if not entries:
        print("Манифест пуст после фильтрации.")
        return 1

    mismatches = []
    errors = []
    by_category = {}
    for index, entry in enumerate(entries):
        mesh_path = DATASET_ROOT / entry["path"]
        expected = entry["category"]
        try:
            mesh = load_mesh(mesh_path)
            result = groundtruth.analyze_mesh(mesh)
        except Exception as exc:  # меш из внешнего датасета может быть дефектным
            errors.append({"path": entry["path"], "error": str(exc)})
            continue
        got = result.decision.category
        stats = by_category.setdefault(expected, {"total": 0, "ok": 0})
        stats["total"] += 1
        stats["ok"] += int(got == expected)
        if got != expected:
            mismatches.append({
                "path": entry["path"],
                "src_id": entry.get("src_id", ""),
                "expected": expected,
                "got": got,
                "expected_reason": entry.get("reason", ""),
                "got_reason": result.decision.reason,
                "dims_mm": tuple(round(d, 1) for d in result.decision.dims_sorted),
                "max_K": round(result.max_K, 3),
            })
        if (index + 1) % 50 == 0:
            print(f"...{index + 1}/{len(entries)}")

    evaluated = len(entries) - len(errors)
    ok = evaluated - len(mismatches)
    print("-" * 74)
    if evaluated:
        print(
            f"Совпадений категории: {ok}/{evaluated} "
            f"({100 * ok / evaluated:.1f}%)"
        )
    for category in sorted(by_category):
        stats = by_category[category]
        print(
            f"  {category}: {stats['ok']}/{stats['total']} "
            f"({100 * stats['ok'] / stats['total']:.1f}%)"
        )
    if errors:
        print(f"Не удалось проанализировать: {len(errors)}/{len(entries)} мешей")

    if mismatches:
        print("-" * 74)
        print(f"Расхождения (первые {min(args.max_report, len(mismatches))}):")
        for item in mismatches[: args.max_report]:
            print(
                f"  {item['path']}: ожидалось {item['expected']}, "
                f"получено {item['got']} (dims={item['dims_mm']} "
                f"max_K={item['max_K']})\n"
                f"    было: {item['expected_reason']}\n"
                f"    стало: {item['got_reason']}"
            )
    if errors:
        print("-" * 74)
        print(f"Ошибки анализа (первые {min(args.max_report, len(errors))}):")
        for item in errors[: args.max_report]:
            print(f"  {item['path']}: {item['error']}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
