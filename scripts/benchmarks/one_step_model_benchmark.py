#!/usr/bin/env python3
"""Сравнение локальных моделей динамики против ground truth из Webots.

Отвечает на один вопрос: какая модель :math:`F(q,u)` лучше предсказывает то,
что реально делает физика — на ОДНОМ коротком шаге, из одного и того же
измеренного состояния.

Одношаговость принципиальна: длинный прогон смешивает ошибку модели с её
накоплением. В MPC с обратной связью модель обязана быть точной только
локально, каждый такт прогноз выбрасывается и заменяется измерением.

Стенд не знает внутреннего устройства моделей — только интерфейс
``simcv.rollout_models.RolloutModel``. Датасет собирается самим
``webots/controllers/tray_controller`` на каждом physics-step при заданной
переменной ``SIMCV_SYSID_OUT`` и содержит геометрию узла, поэтому здесь она
не восстанавливается заново (иначе сравнение шло бы не на той геометрии, на
которой собирались данные).

Разбор по режимам A/B/C/D обязателен: если суммарная ошибка упала, но
непонятно, какая часть модели улучшилась, вывод бесполезен.

* ``A`` — только исходная лента, без ковша: sanity-проверка самого стенда,
  здесь любая разумная модель обязана быть почти точной;
* ``B`` — обе ленты, без ковша: проверяет ИМЕННО модель перехода;
* ``C`` — одна лента + контакт: проверяет ИМЕННО модель контакта;
* ``D`` — всё вместе.

Запуск::

    python -m scripts.benchmarks.one_step_model_benchmark out/sysid/sysid_0.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from simcv import projected_kinematics as pk
from simcv.rollout_models import LegacyModel, Pose2D, ProjectedModel, prediction_errors


def load_dataset(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def contours_from_dataset(data: dict) -> tuple[list[np.ndarray], np.ndarray, str]:
    """Вернуть локальный контур каждой строки и его индекс.

    Новая physics-step схема хранит контуры переменной длины как
    ``contour_0``, ..., ``contour_N`` и связывает строку с ними полем
    ``contour_index``. Старые датасеты с прямоугольником ``hl/hw`` остаются
    читаемыми, чтобы baseline можно было воспроизвести после смены схемы.
    """
    n = len(np.asarray(data["x0"]))
    if "contour_index" in data:
        raw = np.asarray(data["contour_index"], dtype=float)
        if raw.shape != (n,) or not np.all(np.isfinite(raw)):
            raise ValueError("contour_index должен содержать по одному конечному числу на строку")
        rounded = np.rint(raw)
        if not np.allclose(raw, rounded, atol=1e-9, rtol=0.0):
            raise ValueError("contour_index должен содержать целые индексы")
        indices = rounded.astype(np.int64)
        if np.any(indices < 0):
            raise ValueError("contour_index не может быть отрицательным")

        declared_count = None
        for count_key in ("contours_count", "contour_count"):
            if count_key in data:
                count_values = np.asarray(data[count_key]).reshape(-1)
                if len(count_values) != 1:
                    raise ValueError(f"{count_key} должен быть скаляром")
                declared_count = int(count_values[0])
                break
        if declared_count is not None and len(indices) and int(indices.max()) >= declared_count:
            raise ValueError("contour_index выходит за объявленное число контуров")

        cache: dict[int, np.ndarray] = {}
        for index in np.unique(indices):
            key = f"contour_{int(index)}"
            if key not in data:
                raise ValueError(f"в датасете отсутствует {key}")
            contour = np.asarray(data[key], dtype=float)
            if (
                contour.ndim != 2 or contour.shape[0] < 3
                or contour.shape[1] != 2 or not np.all(np.isfinite(contour))
            ):
                raise ValueError(f"{key} должен иметь форму (M>=3, 2) и конечные координаты")
            cache[int(index)] = contour
        return [cache[int(index)] for index in indices], indices, "exact contour_N"

    if "hl" not in data or "hw" not in data:
        raise ValueError(
            "нет ни новой схемы contour_index/contour_N, ни старых полей hl/hw"
        )
    hl = np.asarray(data["hl"], dtype=float)
    hw = np.asarray(data["hw"], dtype=float)
    if hl.shape != (n,) or hw.shape != (n,):
        raise ValueError("hl/hw должны содержать по одному значению на строку")
    contours = [
        np.array([[a, b], [-a, b], [-a, -b], [a, -b]], dtype=float)
        for a, b in zip(hl, hw)
    ]
    # В старом файле отдельного идентификатора товара нет. Считаем строки
    # одной непрерывной серией; это повторяет прежнее поведение стенда.
    return contours, np.zeros(n, dtype=np.int64), "legacy hl/hw"


def tray_motion_from_dataset(data: dict) -> tuple[np.ndarray, np.ndarray, str]:
    """Получить фактические ``phi0`` и среднюю ``omega`` каждого physics-step.

    В новой схеме первичны два измерения датчика ``phi0/phi1``. Сохранённая
    ``omega`` может быть диагностикой, но не должна подменять фактическое
    приращение. Старые файлы без ``phi1`` читаются через прежнее поле
    ``omega``.
    """
    phi0 = np.asarray(data["phi0"], dtype=float)
    dt = np.asarray(data["dt"], dtype=float)
    if phi0.ndim != 1 or dt.shape != phi0.shape:
        raise ValueError("phi0 и dt должны быть одномерными массивами одинаковой длины")
    if not np.all(np.isfinite(phi0)) or not np.all(np.isfinite(dt)) or np.any(dt <= 0.0):
        raise ValueError("phi0 и dt должны быть конечными, dt — положительным")
    if "phi1" in data:
        phi1 = np.asarray(data["phi1"], dtype=float)
        if phi1.shape != phi0.shape or not np.all(np.isfinite(phi1)):
            raise ValueError("phi1 должен иметь ту же форму, что phi0, и конечные значения")
        delta = np.arctan2(np.sin(phi1 - phi0), np.cos(phi1 - phi0))
        return phi0, delta / dt, "measured phi0/phi1"
    if "omega" not in data:
        raise ValueError("старой схеме без phi1 требуется поле omega")
    omega = np.asarray(data["omega"], dtype=float)
    if omega.shape != phi0.shape or not np.all(np.isfinite(omega)):
        raise ValueError("omega должен иметь ту же форму, что phi0, и конечные значения")
    return phi0, omega, "legacy phi0/omega"


def initial_twists_from_dataset(
    data: dict, contour_indices: np.ndarray, source_velocity: np.ndarray,
) -> np.ndarray:
    """Оценить входной twist без использования результата текущей строки.

    Для первой строки товара используется скорость исходного полотна. Для
    следующей непрерывной строки — фактическое приращение ПРЕДЫДУЩЕГО шага.
    Это даёт Projected-модели определённое состояние в зазоре и не
    подглядывает в ground truth прогнозируемого шага.
    """
    n = len(np.asarray(data["x0"]))
    dt = np.asarray(data["dt"], dtype=float)
    indices = np.asarray(contour_indices, dtype=np.int64)
    if indices.shape != (n,):
        raise ValueError("contour_indices имеет неверную длину")
    source_velocity = np.asarray(source_velocity, dtype=float)
    if source_velocity.shape != (2,):
        raise ValueError("source_velocity должен иметь форму (2,)")

    twists = np.tile(
        np.array([source_velocity[0], source_velocity[1], 0.0]), (n, 1),
    )
    last_row: dict[int, int] = {}
    for i, contour_index in enumerate(indices):
        previous = last_row.get(int(contour_index))
        if previous is not None:
            continuous = (
                np.hypot(
                    float(data["x0"][i]) - float(data["x1"][previous]),
                    float(data["y0"][i]) - float(data["y1"][previous]),
                ) <= 1e-5
                and abs(_wrap_pi(
                    float(data["yaw0"][i]) - float(data["yaw1"][previous])
                )) <= 1e-4
            )
            if continuous:
                prev_dt = float(dt[previous])
                twists[i] = np.array([
                    (float(data["x1"][previous]) - float(data["x0"][previous])) / prev_dt,
                    (float(data["y1"][previous]) - float(data["y0"][previous])) / prev_dt,
                    _wrap_pi(
                        float(data["yaw1"][previous]) - float(data["yaw0"][previous])
                    ) / prev_dt,
                ])
        last_row[int(contour_index)] = i
    return twists


def _wrap_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def build_nodes(data: dict):
    """Восстановить геометрию узла ИЗ ДАТАСЕТА, а не из мира."""
    n_parts = int(data["tray_parts_count"][0])
    tray_parts = tuple(data[f"tray_part_{i}"] for i in range(n_parts))

    kin = pk.KinematicNode(
        belts=(
            pk.BeltRegion(data["source_polygon"], data["source_velocity"],
                          data["source_centerline"]),
            pk.BeltRegion(data["target_polygon"], data["target_velocity"],
                          data["target_centerline"]),
        ),
        source_index=0, target_index=1,
        tray_pivot=data["tray_pivot"],
        tray_parts_local=tray_parts,
        angle_limits=(0.0, float(np.pi)),
    )

    # LegacyModel требует SortingNode со ОСЕВЫМИ параметрами — восстанавливаем
    # их из полигонов ровно для того, чтобы старая модель вообще запустилась.
    # Это ограничение старой модели, а не стенда.
    from simcv import tray_planner as tp

    src, tgt = data["source_polygon"], data["target_polygon"]
    legacy = tp.SortingNode(
        target_centerline_x=float(tgt[:, 0].mean()),
        target_y_range=(float(tgt[:, 1].min()), float(tgt[:, 1].max())),
        source_centerline_y=float(src[:, 1].mean()),
        source_x_range=(float(src[:, 0].min()), float(src[:, 0].max())),
        belt_width_m=float(tgt[:, 0].max() - tgt[:, 0].min()),
        safe_margin_m=0.03,
        tray_pivot=tuple(float(v) for v in data["tray_pivot"]),
        tray_polygon_local=list(tray_parts),
        angle_limits=(0.0, float(np.pi)),
        target_velocity=tuple(float(v) for v in data["target_velocity"]),
        source_velocity=tuple(float(v) for v in data["source_velocity"]),
    )
    return kin, legacy


def classify_mode(kin: pk.KinematicNode, contour: np.ndarray,
                  pose: Pose2D, tray_angle: float) -> str:
    """Отнести наблюдение к режиму A/B/C/D по геометрии.

    Классификация делается ЗДЕСЬ, а не при записи: датасет тогда остаётся
    сырым (позы + управление), и режимы можно переопределить, не пересобирая
    дорогой прогон.
    """
    world = pk.product_polygon(contour, pk.Pose2D(pose.x, pose.y, pose.yaw))
    on_src = len(pk.convex_intersection(world, kin.belts[0].polygon)) >= 3
    on_tgt = len(pk.convex_intersection(world, kin.belts[1].polygon)) >= 3
    contact = False
    for part in kin.tray_parts_local:
        tray_world = pk.rotate_polygon(part, kin.tray_pivot, tray_angle)
        gap, _, _, _ = pk.signed_polygon_gap(world, tray_world)
        if gap <= 0.0:
            contact = True
            break
    both = bool(on_src and on_tgt)
    if contact and both:
        return "D"
    if contact and bool(on_src != on_tgt):
        return "C"
    if both:
        return "B"
    if on_src:
        return "A"
    if on_tgt:
        return "T"  # только принимающая лента: вне обязательных A/B/C/D
    return "U"      # нет опоры либо контакт без опоры


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument(
        "--by-slug", action="store_true",
        help="дополнительно разбить по именам товаров (историческое имя флага)",
    )
    args = ap.parse_args(argv)

    data = load_dataset(args.dataset)
    kin_node, legacy_node = build_nodes(data)
    models = {
        "legacy(MTV+k_rot)": (LegacyModel(), legacy_node),
        "projected(QP)": (ProjectedModel(kin_node), None),
    }

    n = len(data["x0"])
    contours, contour_indices, contour_schema = contours_from_dataset(data)
    phi0, tray_omega, tray_schema = tray_motion_from_dataset(data)
    initial_twists = initial_twists_from_dataset(
        data, contour_indices, kin_node.source.velocity,
    )
    modes = []
    for i in range(n):
        modes.append(classify_mode(
            kin_node, contours[i],
            Pose2D(float(data["x0"][i]), float(data["y0"][i]), float(data["yaw0"][i])),
            float(phi0[i]),
        ))
    modes = np.array(modes)
    if "product_name" in data:
        slugs = np.asarray(data["product_name"]).astype(str)
    elif "slug" in data:  # совместимость со старым коллектором
        slugs = np.asarray(data["slug"]).astype(str)
    else:
        slugs = np.array(["?"] * n)
    print(f"датасет: {args.dataset}  наблюдений: {n}")
    print(f"схема: {contour_schema}; привод: {tray_schema}")
    mode_order = [m for m in "ABCDTU" if np.any(modes == m)]
    print(
        "режимы: "
        + ", ".join(f"{m}={int((modes == m).sum())}" for m in mode_order)
    )
    print()

    results: dict[str, dict[str, list]] = {name: {} for name in models}
    failures: dict[str, dict[str, int]] = {name: {} for name in models}
    for i in range(n):
        contour = contours[i]
        start = Pose2D(float(data["x0"][i]), float(data["y0"][i]), float(data["yaw0"][i]))
        truth = Pose2D(float(data["x1"][i]), float(data["y1"][i]), float(data["yaw1"][i]))
        for name, (model, node) in models.items():
            try:
                pred = model.step(
                    node, contour, start,
                    float(phi0[i]), float(tray_omega[i]), float(data["dt"][i]),
                    initial_twist=initial_twists[i],
                )
            except Exception:
                key = str(modes[i])
                failures[name][key] = failures[name].get(key, 0) + 1
                if args.by_slug:
                    slug_key = f"{key}:{slugs[i]}"
                    failures[name][slug_key] = failures[name].get(slug_key, 0) + 1
                continue
            err = prediction_errors(pred, truth, start)
            key = str(modes[i])
            results[name].setdefault(key, []).append(err)
            if args.by_slug:
                results[name].setdefault(f"{key}:{slugs[i]}", []).append(err)

    header = (
        f"{'модель':22} {'реж':5} {'N':>4} {'ошиб':>5} {'e_pos,мм':>9} "
        f"{'e_yaw,°':>8} {'e_dir,°':>8} {'знак y':>7} {'знак ψ':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in models:
        keys = sorted(set(results[name]) | set(failures[name]))
        for key in keys:
            if ":" in key and not args.by_slug:
                continue
            rows = results[name].get(key, [])
            failed = failures[name].get(key, 0)
            if not rows:
                print(
                    f"{name:22} {key:5} {0:4d} {failed:5d} "
                    f"{'—':>9} {'—':>8} {'—':>8} {'—':>7} {'—':>7}"
                )
                continue
            e_pos = np.median([r["e_pos"] for r in rows]) * 1000
            e_yaw = np.degrees(np.median([r["e_yaw"] for r in rows]))
            dirs = [r["e_dir"] for r in rows if np.isfinite(r["e_dir"])]
            e_dir = np.degrees(np.median(dirs)) if dirs else float("nan")
            sy = 100 * np.mean([r["sign_ok_y"] for r in rows])
            sp = 100 * np.mean([r["sign_ok_yaw"] for r in rows])
            print(
                f"{name:22} {key:5} {len(rows):4d} {failed:5d} "
                f"{e_pos:9.2f} {e_yaw:8.2f} "
                f"{e_dir:8.1f} {sy:6.0f}% {sp:6.0f}%"
            )
        print()

    print("медианы; e_dir — угол между предсказанным и фактическим смещением.")
    print("Знаковые доли важнее амплитудных: MPC с обратной связью прощает")
    print("ошибку амплитуды, но не прощает неверное направление реакции.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
