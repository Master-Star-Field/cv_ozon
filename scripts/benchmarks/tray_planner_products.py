#!/usr/bin/env python3
"""Прогнать геометрический MPC лотков на всех товарах каталога.

Не запускает Webots — воспроизводит фазу ``TRACKING`` контроллера до первого
допустимого плана (тот же ``CONTROL_PERIOD_S`` и такое же вычисляемое окно
сближения), но без Webots-физики. На каждом такте поиска вызывается текущий
детерминированный ``simcv.tray_planner.plan``. Затем выбранная команда один
раз проверяется open-loop rollout; фаза ``SWEEPING`` с живым receding-horizon
здесь не воспроизводится. Товар задаётся измеренными из
``catalog.json`` габаритами
(приближение прямоугольником — ``ProductState.from_box``, каталог не даёт
полного контура) вместо живой Webots-позы/скана. Геометрия лотков, дорожек и
привода читается непосредственно из ``webots/worlds/mvp.wbt``, подключённого
PROTO и физического STL; отдельной копии координат в этом скрипте нет.

Многотактовость здесь принципиальна, не только для полноты картины:
единственный вызов ``plan()`` ровно у ``trigger_x`` без окна сближения
систематически недооценивает достижимость манёвра — см. ``evaluate()``.
Отклик привода и контактная физика Webots здесь не воспроизводятся: это
оффлайн-срез планировщика, а не полная трасса системы.

Параметр ``--k-rot`` сохранён только для воспроизведения legacy baseline.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simcv import tray_planner as tp
from simcv.tray_scene import load_sorting_node


CATALOG_PATH = ROOT / "webots" / "assets" / "products" / "catalog.json"
DEFAULT_WORLD = ROOT / "webots" / "worlds" / "mvp.wbt"


def build_node(
    tray_key: str,
    k_rot: float = 0.4,
    world_path: Path = DEFAULT_WORLD,
) -> tp.SortingNode:
    """Загрузить узел из мира и заменить только legacy-коэффициент модели."""
    return replace(
        load_sorting_node(world_path, tray_key),
        k_rot=float(k_rot),
    )


def engage_lead_time(node: tp.SortingNode) -> float:
    """Начальное окно сближения по той же формуле, что у контроллера."""
    return tp.engage_lead_time(node)


def evaluate(node: tp.SortingNode, length_m: float, width_m: float) -> dict:
    """Многотактовая симуляция фазы сближения до первого допустимого плана.

    ``plan()`` пересчитывается каждые ``CONTROL_PERIOD_S`` только пока ковш
    ещё удерживается. Дальнейший результат — один прогноз open-loop, а не
    подмена живого MPC-контроллера.

    Отчитывается по ПЕРВОМУ допустимому плану за время сближения, а не по
    последнему такту. Это соответствует тому, что делает контроллер: пока
    допустимого плана нет, ковш держится в покое и ничего не предпринимает;
    как только план найден — он и исполняется. Замер по последнему такту
    (у самого ``trigger_x``) меряет только момент, когда манёвр уже почти
    невозможно начать, и систематически занижает оценку."""
    trigger_x = float(node.tray_pivot[0])
    source_velocity = np.asarray(node.source_velocity, dtype=float)
    source_speed = float(np.linalg.norm(source_velocity))
    if source_speed <= 1e-9 or abs(source_velocity[1]) > 1e-9:
        raise ValueError("benchmark ожидает прямую исходную ленту вдоль X")
    remaining_s = engage_lead_time(node)
    first_feasible = None
    first_feasible_distance = None
    last_result = None
    last_product = None
    while True:
        x = trigger_x - float(source_velocity[0]) * remaining_s
        distance = abs(x - trigger_x)
        product = tp.ProductState.from_box(
            center=(x, node.source_centerline_y), yaw=0.0, length=length_m, width=width_m,
        )
        result = tp.plan(
            node, product,
            approach_time_s=remaining_s,
        )
        last_result, last_product = result, product
        if result.feasible and first_feasible is None:
            first_feasible, first_feasible_distance = result, distance
            first_feasible_product = product
        if remaining_s <= 0.0:
            break
        remaining_s = max(0.0, remaining_s - tp.CONTROL_PERIOD_S)

    chosen = first_feasible if first_feasible is not None else last_result
    chosen_product = first_feasible_product if first_feasible is not None else last_product
    center, yaw, on_target, stuck, elapsed = tp.rollout(
        node, chosen_product,
        np.array([chosen.params.t_start]), np.array([chosen.params.omega]),
        np.array([chosen.params.phi_end]), phi0=chosen.params.phi0,
        omega0=chosen.params.omega0,
        max_steps=int(chosen.diagnostics["max_steps"]),
        dt=float(chosen.diagnostics["dt"]),
    )
    return {
        "feasible": chosen.feasible,
        "outside_distance_m": chosen.outside_distance_m,
        "first_feasible_distance": first_feasible_distance,
        "final_x": float(center[0, 0]),
        "final_yaw_deg": math.degrees(float(yaw[0])),
        "on_target": bool(on_target[0]),
        "stuck_junction": bool(stuck[0]),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tray", choices=("C", "D", "both"), default="both")
    parser.add_argument(
        "--world", type=Path, default=DEFAULT_WORLD,
        help="мир Webots, из которого читается актуальная геометрия",
    )
    parser.add_argument(
        "--k-rot", type=float, default=0.4,
        help="коэффициент только для воспроизведения legacy contact baseline",
    )
    args = parser.parse_args(argv)

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    trays = ("C", "D") if args.tray == "both" else (args.tray,)
    nodes = {
        key: build_node(key, k_rot=args.k_rot, world_path=args.world)
        for key in trays
    }

    print(f"k_rot={args.k_rot}")
    print(f"{'Товар':18} {'Лоток':5} {'Итог':10} {'вынос,мм':>9} "
          f"{'1й план,м':>10} {'центр X':>9} {'смещение,мм':>12} {'yaw,°':>7} {'стык':>5}")
    print("-" * 100)
    feasible_n = infeasible_n = 0
    for slug, meta in catalog.items():
        size = meta["collision"]["size_m"]
        length_m, width_m = float(size[0]), float(size[1])
        for tray_key in trays:
            node = nodes[tray_key]
            res = evaluate(node, length_m, width_m)
            offset_mm = 1000 * abs(res["final_x"] - node.target_centerline_x)
            outcome = "OK" if res["feasible"] else "вне зоны"
            if res["feasible"]:
                feasible_n += 1
            else:
                infeasible_n += 1
            first_d = res["first_feasible_distance"]
            first_s = f"{first_d:10.2f}" if first_d is not None else f"{'—':>10}"
            print(
                f"{slug:18} {tray_key:5} {outcome:10} "
                f"{1000 * res['outside_distance_m']:9.1f} {first_s} "
                f"{res['final_x']:9.3f} {offset_mm:12.1f} "
                f"{res['final_yaw_deg']:7.1f} "
                f"{'да' if res['stuck_junction'] else '':>5}"
            )
    total = feasible_n + infeasible_n
    print("-" * 100)
    print(f"Допустимый план: {feasible_n}/{total}  Вне safe-зоны: {infeasible_n}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
