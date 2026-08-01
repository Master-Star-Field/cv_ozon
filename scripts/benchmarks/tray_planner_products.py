#!/usr/bin/env python3
"""Прогнать геометрический MPC лотков (v2) на всех 11 реальных товарах каталога.

Не запускает Webots — воспроизводит многотактовый цикл
``tray_controller.py._update_engaging`` (тот же ``CONTROL_PERIOD_S`` из
``simcv.tray_planner``, прогрев CEM между тактами через
``warm_start_knots``, начиная с лида в ``LEAD_TIME_S`` до ``trigger_x`` — см.
``evaluate()``), но на измеренных из ``catalog.json`` габаритах товара
(приближение прямоугольником — ``ProductState.from_box``, каталог не даёт
полного контура) вместо живой Webots-позы/скана. Числа геометрии лотков C/D
— те же, что заданы в ``webots/worlds/mvp.wbt`` (``controllerArgs``) и
выведены в ``docs/webots_mvp_geometry.md``/``docs/tray_activation_algorithm.md``.

Многотактовость здесь принципиальна, не только для полноты картины:
единственный «холодный» вызов ``plan()`` ровно у ``trigger_x`` (без лида и
без прогрева) systematически недооценивает систему — см. докстринг
``evaluate()``. ``response_gain`` из онлайн-адаптации в контроллере здесь не
воспроизводится (нет реальной физики отклика на команды, только
геометрическая модель — это оффлайн-срез, не полная трасса).

Полезно для подбора константы ``k_rot`` (см. план v2, §2.1) без
многоминутных прогонов в Webots.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from simcv import geometry, tray_planner as tp
from simcv.meshio import load_mesh

ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "webots" / "assets" / "products" / "catalog.json"
TRAY_MESH_PATH = ROOT / "webots" / "assets" / "conveyors" / "mvp" / "covsh_less_m.stl"

# Геометрия линии/лотков — те же числа, что в webots/worlds/mvp.wbt.
BELT_SPEED_M_S = 1.0
TRANSPORT_DIRECTION = -1.0    # main едет в -X (customData CONVEYOR_SYSTEM)
BELT_WIDTH_M = 0.52
SAFE_MARGIN_M = 0.03
TRAY_YAW = 0.855211333        # rotation обоих MvpSortingTray (C и D одинаковый)
DEPLOY_ANGLE = math.pi
ANGULAR_RATE_MAX = 4.0        # maxVelocity MvpSortingTray.proto
HINGE_ACCELERATION = 10.0     # hingeAcceleration MvpSortingTray.proto
MAIN_BELT_Y = -5.030
SOURCE_X_WINDOW_M = 1.5
TRAY_N_SEGMENTS = 5           # см. tray_controller.py TRAY_N_SEGMENTS

TRAYS = {
    "C": {"pivot": (0.377071, -4.707753), "target_x": 0.670005,
          "y_range": (-4.718, -3.392), "direction": 1.0},
    "D": {"pivot": (-1.082930, -4.707753), "target_x": -0.739995,
          "y_range": (-4.718, -3.392), "direction": 1.0},
}


def build_node(tray_key: str, k_rot: float = 0.4) -> tp.SortingNode:
    """``k_rot=0.4`` — тот же подобранный этим скриптом дефолт, что и в
    ``tray_planner.SortingNode.k_rot`` (см. комментарий там же)."""
    cfg = TRAYS[tray_key]
    mesh = load_mesh(TRAY_MESH_PATH)
    segments = geometry.convex_angular_segments_2d(
        mesh.vertices[:, :2], pivot=np.zeros(2), n_segments=TRAY_N_SEGMENTS,
    )
    c, s = math.cos(TRAY_YAW), math.sin(TRAY_YAW)
    rot = np.array([[c, -s], [s, c]])
    tray_polygon_local = [seg @ rot.T for seg in segments]
    pivot = cfg["pivot"]
    return tp.SortingNode(
        target_centerline_x=cfg["target_x"],
        target_y_range=cfg["y_range"],
        source_centerline_y=MAIN_BELT_Y,
        source_x_range=(pivot[0] - SOURCE_X_WINDOW_M, pivot[0] + SOURCE_X_WINDOW_M),
        belt_width_m=BELT_WIDTH_M,
        safe_margin_m=SAFE_MARGIN_M,
        tray_pivot=pivot,
        tray_polygon_local=tray_polygon_local,
        angle_limits=(0.0, DEPLOY_ANGLE),
        target_velocity=(0.0, cfg["direction"] * BELT_SPEED_M_S),
        source_velocity=(TRANSPORT_DIRECTION * BELT_SPEED_M_S, 0.0),
        angular_rate_max=ANGULAR_RATE_MAX,
        angular_acceleration=HINGE_ACCELERATION,
        k_rot=k_rot,
    )


# Тот же порядок величины, что ENGAGE_LEAD_S в tray_controller.py — не
# импортируется напрямую (модуль контроллера тянет ``controller.Supervisor``,
# недоступный вне Webots), поэтому продублирован здесь как отдельная
# константа с пояснением, а не тихо рассинхронизирован.
LEAD_TIME_S = 3.0


def evaluate(node: tp.SortingNode, length_m: float, width_m: float, seed: int = 0) -> dict:
    """Многотактовая симуляция сближения — тот же тактовый цикл, что
    ``tray_controller.py._update_engaging`` (пересчёт ``plan()`` каждые
    ``CONTROL_PERIOD_S``, прогрев CEM от предыдущего такта).

    Отчитывается по ПЕРВОМУ допустимому плану за время сближения, а не по
    последнему такту. Это соответствует тому, что делает контроллер: пока
    допустимого плана нет, ковш держится в покое и ничего не предпринимает;
    как только план найден — он и исполняется. Замер по последнему такту
    (у самого ``trigger_x``) меряет один шумный сэмпл CEM в момент, когда
    манёвр уже практически не нужен, и систематически занижает оценку:
    потактовая диагностика показывает допустимые планы с выносом 10–19 мм
    на всём отрезке 1.7→0 м, тогда как отдельно взятый последний такт часто
    оказывается недопустимым."""
    trigger_x = node.tray_pivot[0]
    x = trigger_x + LEAD_TIME_S * BELT_SPEED_M_S
    first_feasible = None
    first_feasible_distance = None
    last_result = None
    last_product = None
    while True:
        distance = x - trigger_x
        product = tp.ProductState.from_box(
            center=(x, node.source_centerline_y), yaw=0.0, length=length_m, width=width_m,
        )
        result = tp.plan(
            node, product,
            approach_time_s=max(0.0, distance) / BELT_SPEED_M_S,
        )
        last_result, last_product = result, product
        if result.feasible and first_feasible is None:
            first_feasible, first_feasible_distance = result, distance
            first_feasible_product = product
        if distance <= 0:
            break
        x -= BELT_SPEED_M_S * tp.CONTROL_PERIOD_S

    chosen = first_feasible if first_feasible is not None else last_result
    chosen_product = first_feasible_product if first_feasible is not None else last_product
    center, yaw, on_target, stuck, elapsed = tp.rollout(
        node, chosen_product,
        np.array([chosen.params.t_start]), np.array([chosen.params.omega]),
        np.array([chosen.params.phi_end]), phi0=chosen.params.phi0,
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
        "--k-rot", type=float, default=0.4,
        help="гейн кинематической поправки поворота при контакте (план v2, §2.1)",
    )
    args = parser.parse_args(argv)

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    trays = ("C", "D") if args.tray == "both" else (args.tray,)
    nodes = {key: build_node(key, k_rot=args.k_rot) for key in trays}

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
