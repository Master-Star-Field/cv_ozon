r"""Единственный источник геометрии конвейера для всех потребителей.

Проблема, которую решает модуль
-------------------------------
Геометрия узла сортировки восстанавливалась в каждом потребителе по-своему:
контроллер лотка брал её из ``controllerArgs`` (``--target-x``,
``--source-y``), офлайн-бенчмарк — из зашитой таблицы координат, сборщик
sysid — из смещений вида ``source_y = tray_y - 0.32``. Это гарантированно
расходится, а хуже всего — модель валидируется на одной геометрии, а
исполняется на другой.

Здесь один загрузчик, которым пользуются ``tray_controller``,
``sysid_collector``, офлайн-бенчмарк и ``tray_viz``.

Контракт
--------
Полотна описываются manifest'ом в ``customData`` узла конвейерной системы —
в ЛОКАЛЬНОЙ системе каждого полотна, со ссылкой на его ``DEF``:

.. code-block:: json

    {
      "geometry_version": 1,
      "belts": [
        {"id": "main", "def": "CONV_MAIN",
         "footprint_local": [[-2.3635,-0.26],[2.3635,-0.26],
                             [2.3635,0.26],[-2.3635,0.26]],
         "velocity_local_m_s": [1.0, 0.0],
         "centerline_local": [[-2.3125,0.0],[2.3125,0.0]]}
      ]
    }

В мировую систему всё переводится ТОЛЬКО через фактическую позу узла
(``Node.getPose``). Поэтому запись ``footprint_local`` — это геометрический
параметр установки (как размеры STL), а не топология сцены, зашитая в
алгоритм: повернули ветку на произвольный угол — менять нечего.

Скорость хранится полным вектором в м/с, а не парой «модуль + знак
направления»: у планировщика тогда вовсе нет понятий ``transport_direction``
/ ``target_direction`` / ``reverse``, есть просто :math:`v_j\in\mathbb R^2`.

Защита от расхождения
---------------------
Manifest живёт в мире, а физические размеры — в полях PROTO (``MvpTrack``:
``halfWheelDistance``, ``wheelRadius``, ``width``). Это два места, поэтому загрузчик СВЕРЯЕТ
их и падает при расхождении (``validate=True`` по умолчанию). Без проверки
манифест рано или поздно разъехался бы с физикой молча — ровно тот класс
ошибок, который в этом проекте уже стоил нескольких дней отладки.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np

GEOMETRY_VERSION = 1

# Допуск сверки manifest'а с полями PROTO. Не подгоночный параметр: это
# порог «числа записаны с разной точностью округления», а не физическая
# величина.
_VALIDATE_TOL_M = 1e-6


@dataclass(frozen=True)
class BeltGeometry:
    """Полотно в общей (мировой либо reference) системе координат."""

    id: str
    polygon: np.ndarray      # (N,2)
    velocity: np.ndarray     # (2,) м/с
    centerline: np.ndarray   # (K,2)


@dataclass(frozen=True)
class ConveyorGeometry:
    belts: dict[str, BeltGeometry]

    def __getitem__(self, belt_id: str) -> BeltGeometry:
        try:
            return self.belts[belt_id]
        except KeyError:
            known = ", ".join(sorted(self.belts))
            raise KeyError(f"нет полотна {belt_id!r}; есть: {known}") from None


def transform_points(points_local: np.ndarray, pose) -> np.ndarray:
    """Локальные 2D-точки -> общая система по матрице позы Webots (16 чисел)."""
    T = np.asarray(pose, dtype=float).reshape(4, 4)
    pts = np.asarray(points_local, dtype=float)
    homo = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts)), np.ones(len(pts))])
    return (T @ homo.T).T[:, :2]


def transform_vector(vector_local: np.ndarray, pose) -> np.ndarray:
    """Локальный 2D-вектор -> общая система. БЕЗ переноса: это скорость."""
    T = np.asarray(pose, dtype=float).reshape(4, 4)
    v = np.asarray(vector_local, dtype=float)
    return (T[:3, :3] @ np.array([v[0], v[1], 0.0]))[:2]


def _validate_footprint(belt_id: str, track_node, footprint_local: np.ndarray) -> None:
    """Сверить manifest с фактическими полями ``MvpTrack``.

    Полный footprint ``MvpTrack`` имеет длину
    ``2*(halfWheelDistance + wheelRadius)`` вдоль локальной X и ``width``
    вдоль локальной Y. Прямые ветви заканчиваются на осях барабанов, но
    крайние цилиндры физически продолжают опору ещё на ``wheelRadius``.
    Если manifest говорит иное,
    дальше считать нельзя: модель будет проверяться не на той геометрии,
    которая физически исполняется.
    """
    half_field = track_node.getField("halfWheelDistance")
    radius_field = track_node.getField("wheelRadius")
    width_field = track_node.getField("width")
    if half_field is None or radius_field is None or width_field is None:
        return  # не MvpTrack — сверять нечего, доверяем manifest'у
    half = float(half_field.getSFFloat())
    radius = float(radius_field.getSFFloat())
    width = float(width_field.getSFFloat())

    lo = footprint_local.min(axis=0)
    hi = footprint_local.max(axis=0)
    extent = half + radius
    expected_lo = np.array([-extent, -0.5 * width])
    expected_hi = np.array([extent, 0.5 * width])
    if (np.abs(lo - expected_lo) > _VALIDATE_TOL_M).any() or (
        np.abs(hi - expected_hi) > _VALIDATE_TOL_M
    ).any():
        raise ValueError(
            f"полотно {belt_id!r}: manifest расходится с полями PROTO. "
            f"manifest x∈[{lo[0]:.4f},{hi[0]:.4f}] y∈[{lo[1]:.4f},{hi[1]:.4f}], "
            f"а halfWheelDistance={half:.4f}, wheelRadius={radius:.4f}, "
            f"width={width:.4f} дают x∈[{-extent:.4f},{extent:.4f}] "
            f"y∈[{-0.5*width:.4f},{0.5*width:.4f}]"
        )


def _find_belt_node(supervisor, system, belt_def: str):
    """Найти узел полотна по DEF, объявленному ВНУТРИ PROTO.

    ``getFromProtoDef`` работает только на PROTO-экземпляре. Узел, несущий
    manifest (``CONVEYOR_SYSTEM``), — это обычный ``Robot`` из мира, а сам
    PROTO лежит у него в children, поэтому вызывать надо на потомке. Порядок
    поиска: обычный DEF мира -> сам узел, если он PROTO -> его потомки.
    """
    node = supervisor.getFromDef(belt_def)
    if node is not None:
        return node

    candidates = [system]
    children = system.getField("children")
    if children is not None:
        candidates += [
            children.getMFNode(i) for i in range(children.getCount())
        ]
    for cand in candidates:
        if cand is None or not _is_proto_instance(cand):
            continue
        try:
            found = cand.getFromProtoDef(belt_def)
        except Exception:
            continue
        if found is not None:
            return found
    return None


def _is_proto_instance(node) -> bool:
    """Является ли узел экземпляром PROTO.

    У PROTO-экземпляра тип — имя самого PROTO, а базовый тип — узел, которым
    он раскрывается (``MvpConveyorSystem`` -> ``Pose``). У обычного узла они
    совпадают. Проверка нужна, чтобы не звать ``getFromProtoDef`` на
    не-PROTO: Webots в этом случае пишет ошибку в stderr, хотя возвращает
    None и работать не мешает.
    """
    try:
        return node.getTypeName() != node.getBaseTypeName()
    except Exception:
        return False


def conveyor_geometry_from_world(
    supervisor, conveyor_system_def: str, reference_node=None, validate: bool = True,
) -> ConveyorGeometry:
    """Собрать геометрию всех полотен из manifest'а + фактических поз узлов."""
    system = supervisor.getFromDef(conveyor_system_def)
    if system is None:
        raise RuntimeError(f"не найден DEF {conveyor_system_def!r}")

    field = system.getField("customData")
    if field is None:
        raise RuntimeError(f"у {conveyor_system_def} нет customData")
    metadata = json.loads(field.getSFString() or "{}")

    version = metadata.get("geometry_version")
    if version != GEOMETRY_VERSION:
        raise RuntimeError(
            f"customData {conveyor_system_def}: geometry_version={version!r}, "
            f"поддерживается {GEOMETRY_VERSION}"
        )

    belts: dict[str, BeltGeometry] = {}
    for spec in metadata["belts"]:
        belt_id, belt_def = str(spec["id"]), str(spec["def"])
        node = _find_belt_node(supervisor, system, belt_def)
        if node is None:
            raise RuntimeError(f"полотно {belt_id!r}: не найден DEF {belt_def!r}")

        footprint_local = np.asarray(spec["footprint_local"], dtype=float)
        if validate:
            _validate_footprint(belt_id, node, footprint_local)

        pose = node.getPose(reference_node)
        belts[belt_id] = BeltGeometry(
            id=belt_id,
            polygon=transform_points(footprint_local, pose),
            velocity=transform_vector(
                np.asarray(spec["velocity_local_m_s"], dtype=float), pose,
            ),
            centerline=transform_points(
                np.asarray(spec["centerline_local"], dtype=float), pose,
            ),
        )
    return ConveyorGeometry(belts=belts)
