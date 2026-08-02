"""Загрузка 2D-сцены лотка непосредственно из мира Webots.

Модуль не импортирует ``controller`` и не запускает Webots. Он читает ровно
те данные, из которых рабочий контроллер строит ``SortingNode``:

* положение и ``controllerArgs`` экземпляра ``MvpSortingTray`` из ``.wbt``;
* ``customData`` опорного ``CONVEYOR_SYSTEM``;
* параметры привода и путь к мешу из подключённого PROTO;
* точный XY-силуэт физического STL и его выпуклое разбиение.

Это позволяет офлайн-визуализации и тестам не копировать координаты мира в
Python. Поддерживается нынешний контракт проекта: экземпляры лотков и
опорный DEF являются верхнеуровневыми узлами мира, а движение механизма
плоское, вокруг мировой оси Z.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from . import geometry
from .conveyor_geometry import GEOMETRY_VERSION, transform_points, transform_vector
from .meshio import load_mesh
from .tray_planner import SortingNode

# Допуск сверки размеров: порог «числа записаны с разной точностью
# округления», а не физическая величина.
_VALIDATE_TOL_M = 1e-6


class SceneFormatError(ValueError):
    """Мир или PROTO не соответствует поддерживаемому контракту сцены."""


@dataclass(frozen=True)
class LoadedTrayScene:
    """Узел планировщика вместе с происхождением его геометрии."""

    node: SortingNode
    category: str
    tray_name: str
    world_path: Path
    proto_path: Path
    mesh_path: Path
    conveyor_def: str
    conveyor_metadata: dict[str, Any]
    controller_args: tuple[str, ...]


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    offset: int


_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+)
    # Вставки процедурного PROTO (`%< ... >%` и `%<= ... >%`) пропускаются
    # целиком: Python читает из PROTO только объявления полей и параметры
    # привода, а тело геометрии Webots собирает сам из тех же полей.
  | (?P<template>%<.*?>%)
  | (?P<comment>\#[^\r\n]*)
  | (?P<string>"(?:\\.|[^"\\])*")
  | (?P<number>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<identifier>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punctuation>[\{\}\[\],])
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokenize(text: str, source: Path) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            excerpt = text[position:position + 24].splitlines()[0]
            raise SceneFormatError(
                f"{source}: не удалось разобрать VRML около {excerpt!r}"
            )
        kind = match.lastgroup or ""
        raw = match.group()
        if kind not in {"space", "comment", "template"}:
            value = json.loads(raw) if kind == "string" else raw
            tokens.append(_Token(kind, value, position))
        position = match.end()
    return tokens


def _matching(tokens: list[_Token], opening: int, left: str, right: str) -> int:
    if tokens[opening].value != left:
        raise SceneFormatError(f"ожидался символ {left!r}")
    depth = 0
    for index in range(opening, len(tokens)):
        value = tokens[index].value
        if value == left:
            depth += 1
        elif value == right:
            depth -= 1
            if depth == 0:
                return index
    raise SceneFormatError(f"нет закрывающего символа {right!r}")


def _blocks(tokens: list[_Token], node_type: str) -> list[tuple[int, int]]:
    result = []
    for index in range(len(tokens) - 1):
        if tokens[index].value == node_type and tokens[index + 1].value == "{":
            opening = index + 1
            result.append((opening, _matching(tokens, opening, "{", "}")))
    return result


def _named_block(
    tokens: list[_Token], node_type: str, node_name: str,
) -> tuple[int, int]:
    """Найти устройство по его контрактному полю ``name``."""
    matches = []
    for block in _blocks(tokens, node_type):
        start = _field_start(tokens, *block, "name")
        if (
            start is not None
            and tokens[start].kind == "string"
            and tokens[start].value == node_name
        ):
            matches.append(block)
    if len(matches) != 1:
        raise SceneFormatError(
            f"ожидался ровно один {node_type} с name={node_name!r}, "
            f"найдено {len(matches)}"
        )
    return matches[0]


def _def_block(tokens: list[_Token], def_name: str) -> tuple[int, int]:
    for index in range(len(tokens) - 3):
        if (
            tokens[index].value == "DEF"
            and tokens[index + 1].value == def_name
            and tokens[index + 3].value == "{"
        ):
            opening = index + 3
            return opening, _matching(tokens, opening, "{", "}")
    raise SceneFormatError(f"в мире не найден DEF {def_name!r}")


def _field_start(
    tokens: list[_Token], opening: int, closing: int, field_name: str,
) -> int | None:
    """Найти значение поля непосредственно в данном узле, не во вложенном."""
    brace_depth = 0
    bracket_depth = 0
    for index in range(opening + 1, closing):
        value = tokens[index].value
        if value == "{":
            brace_depth += 1
        elif value == "}":
            brace_depth -= 1
        elif value == "[":
            bracket_depth += 1
        elif value == "]":
            bracket_depth -= 1
        elif brace_depth == 0 and bracket_depth == 0 and value == field_name:
            return index + 1
    return None


def _numbers(tokens: list[_Token], start: int, count: int, label: str) -> tuple[float, ...]:
    values = []
    for token in tokens[start:start + count]:
        if token.kind != "number":
            raise SceneFormatError(f"{label}: ожидалось {count} чисел")
        values.append(float(token.value))
    if len(values) != count or not np.isfinite(values).all():
        raise SceneFormatError(f"{label}: ожидалось {count} конечных чисел")
    return tuple(values)


def _string_list(tokens: list[_Token], start: int, label: str) -> tuple[str, ...]:
    if tokens[start].value != "[":
        raise SceneFormatError(f"{label}: ожидался список строк")
    closing = _matching(tokens, start, "[", "]")
    values = tuple(token.value for token in tokens[start + 1:closing] if token.kind == "string")
    if not values and closing != start + 1:
        raise SceneFormatError(f"{label}: список содержит не строки")
    return values


def _field_numbers(
    tokens: list[_Token], block: tuple[int, int], name: str,
    count: int, default: tuple[float, ...], label: str,
) -> tuple[float, ...]:
    start = _field_start(tokens, *block, name)
    return default if start is None else _numbers(tokens, start, count, label)


_axis_angle_matrix = geometry.axis_angle_matrix


def _pose_matrix(
    translation: tuple[float, float, float],
    rotation: tuple[float, float, float, float],
) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = _axis_angle_matrix(rotation)
    transform[:3, 3] = translation
    return transform


def _planar_yaw(rotation: np.ndarray, label: str) -> float:
    if (
        np.linalg.norm(rotation[:2, 2]) > 1e-7
        or np.linalg.norm(rotation[2, :2]) > 1e-7
        or abs(rotation[2, 2] - 1.0) > 1e-7
    ):
        raise SceneFormatError(f"{label}: планировщик поддерживает только поворот вокруг Z")
    return float(math.atan2(rotation[1, 0], rotation[0, 0]))


def _parse_cli(
    values: tuple[str, ...], label: str,
) -> dict[str, str | bool | tuple[str, ...]]:
    """Разобрать ``controllerArgs`` в словарь.

    Флаг без значения даёт ``True``, с одним значением — строку, с
    несколькими подряд — кортеж (``--blade-rotation X Y Z ANGLE``).
    Отрицательные числа не спутать с флагом: у него ДВА дефиса.
    """
    result: dict[str, str | bool | tuple[str, ...]] = {}
    index = 0
    while index < len(values):
        key = values[index]
        if not key.startswith("--"):
            raise SceneFormatError(f"{label}: неожиданный аргумент {key!r}")
        if key in result:
            raise SceneFormatError(f"{label}: аргумент {key!r} указан дважды")
        index += 1
        start = index
        while index < len(values) and not values[index].startswith("--"):
            index += 1
        taken = values[start:index]
        if not taken:
            result[key] = True
        elif len(taken) == 1:
            result[key] = taken[0]
        else:
            result[key] = tuple(taken)
    return result


def _required_arg(args: dict[str, str | bool], key: str, label: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise SceneFormatError(f"{label}: требуется аргумент {key}")
    return value


def _float_arg(
    args: dict[str, str | bool], key: str, label: str,
    default: float | None = None,
) -> float:
    value = args.get(key)
    if value is None and default is not None:
        return float(default)
    if not isinstance(value, str):
        raise SceneFormatError(f"{label}: требуется числовой аргумент {key}")
    try:
        number = float(value)
    except ValueError as error:
        raise SceneFormatError(f"{label}: {key}={value!r} не является числом") from error
    if not math.isfinite(number):
        raise SceneFormatError(f"{label}: {key} должен быть конечным")
    return number


def _externproto_path(
    world_tokens: list[_Token], world_path: Path, filename: str,
) -> Path:
    for index in range(len(world_tokens) - 1):
        if world_tokens[index].value != "EXTERNPROTO" or world_tokens[index + 1].kind != "string":
            continue
        reference = world_tokens[index + 1].value
        if Path(reference).name != filename:
            continue
        if "://" in reference:
            raise SceneFormatError(
                f"{world_path}: удалённый {filename} нельзя загрузить офлайн"
            )
        return (world_path.parent / reference).resolve()
    raise SceneFormatError(f"{world_path}: не найден EXTERNPROTO {filename}")


def _proto_defaults(tokens: list[_Token], proto_name: str) -> dict[str, Any]:
    for index in range(len(tokens) - 3):
        if (
            tokens[index].value == "PROTO"
            and tokens[index + 1].value == proto_name
            and tokens[index + 2].value == "["
        ):
            opening = index + 2
            closing = _matching(tokens, opening, "[", "]")
            break
    else:
        raise SceneFormatError(f"в PROTO не найдено объявление {proto_name}")

    counts = {"SFFloat": 1, "SFVec3f": 3, "SFRotation": 4}
    defaults: dict[str, Any] = {}
    index = opening + 1
    while index < closing:
        if tokens[index].value != "field" or index + 3 >= closing:
            index += 1
            continue
        field_type = tokens[index + 1].value
        name = tokens[index + 2].value
        value_start = index + 3
        if field_type in counts:
            values = _numbers(tokens, value_start, counts[field_type], f"поле PROTO {name}")
            defaults[name] = values[0] if len(values) == 1 else values
            index = value_start + counts[field_type]
        elif field_type == "SFString":
            if tokens[value_start].kind != "string":
                raise SceneFormatError(f"поле PROTO {name}: ожидалась строка")
            defaults[name] = tokens[value_start].value
            index = value_start + 1
        elif field_type == "MFString" and tokens[value_start].value == "[":
            list_closing = _matching(tokens, value_start, "[", "]")
            defaults[name] = tuple(
                token.value for token in tokens[value_start + 1:list_closing]
                if token.kind == "string"
            )
            index = list_closing + 1
        else:
            index += 3
    return defaults


def _instance_value(
    tokens: list[_Token], block: tuple[int, int], defaults: dict[str, Any],
    name: str, count: int,
) -> Any:
    start = _field_start(tokens, *block, name)
    if start is None:
        if name not in defaults:
            raise SceneFormatError(f"PROTO не задаёт поле {name!r}")
        return defaults[name]
    values = _numbers(tokens, start, count, f"поле экземпляра {name}")
    return values[0] if count == 1 else values


def _instance_string_list(
    tokens: list[_Token], block: tuple[int, int], defaults: dict[str, Any],
    name: str,
) -> tuple[str, ...]:
    start = _field_start(tokens, *block, name)
    if start is None:
        if name not in defaults:
            raise SceneFormatError(f"PROTO не задаёт поле {name!r}")
        return tuple(defaults[name])
    return _string_list(tokens, start, f"поле экземпляра {name}")


def _resolved_motor_value(
    proto_tokens: list[_Token], motor_block: tuple[int, int], field_name: str,
    instance_tokens: list[_Token], instance_block: tuple[int, int],
    defaults: dict[str, Any],
) -> float:
    start = _field_start(proto_tokens, *motor_block, field_name)
    if start is None:
        raise SceneFormatError(f"RotationalMotor не задаёт {field_name}")
    token = proto_tokens[start]
    if token.kind == "number":
        return float(token.value)
    if token.value != "IS" or start + 1 >= len(proto_tokens):
        raise SceneFormatError(f"RotationalMotor.{field_name}: неподдерживаемое значение")
    proto_field = proto_tokens[start + 1].value
    return float(_instance_value(
        instance_tokens, instance_block, defaults, proto_field, 1,
    ))


def _enclosing_blocks(tokens: list[_Token], index: int) -> list[tuple[int, int]]:
    """Все узлы-предки токена ``index``, снаружи внутрь.

    Возвращаются только фигурные блоки (узлы). Списки ``children [ ... ]``
    трансформации не несут, поэтому в цепочку не входят.
    """
    spans = []
    for position, token in enumerate(tokens):
        if token.value != "{":
            continue
        closing = _matching(tokens, position, "{", "}")
        if position < index < closing:
            spans.append((position, closing))
    spans.sort()
    return spans


def _node_transform(
    tokens: list[_Token], block: tuple[int, int],
    instance_tokens: list[_Token], instance_block: tuple[int, int],
    defaults: dict[str, Any],
) -> np.ndarray:
    """Матрица 4x4 одного узла по его ``translation``/``rotation``/``scale``.

    Значение поля может быть как числами, так и ``IS <параметр PROTO>`` — во
    втором случае берётся значение из экземпляра в мире, а если экземпляр его
    не переопределяет, то из объявления PROTO. ``scale`` есть только у
    ``Transform`` (у ``Pose``/``Solid``/``Robot`` его нет — тогда остаётся
    единичным по умолчанию).
    """
    def resolve(name: str, count: int, default: tuple[float, ...]) -> tuple[float, ...]:
        start = _field_start(tokens, *block, name)
        if start is None:
            return default
        token = tokens[start]
        if token.kind == "number":
            return _numbers(tokens, start, count, f"{name}")
        if token.value != "IS" or start + 1 >= len(tokens):
            raise SceneFormatError(f"{name}: неподдерживаемое значение")
        value = _instance_value(
            instance_tokens, instance_block, defaults, tokens[start + 1].value, count,
        )
        return tuple(float(v) for v in value)

    pose = _pose_matrix(
        resolve("translation", 3, (0.0, 0.0, 0.0)),
        resolve("rotation", 4, (0.0, 0.0, 1.0, 0.0)),
    )
    scale = resolve("scale", 3, (1.0, 1.0, 1.0))
    if scale != (1.0, 1.0, 1.0):
        pose[:3, :3] = pose[:3, :3] @ np.diag(scale)
    return pose


def _belt_pose_local(
    proto_tokens: list[_Token], belt_def: str,
    instance_tokens: list[_Token], instance_block: tuple[int, int],
    defaults: dict[str, Any],
) -> np.ndarray:
    """Поза полотна ``belt_def`` в системе несущего его узла (4x4).

    Композиция трансформаций всех узлов-предков внутри PROTO плюс собственная
    трансформация самого полотна. Благодаря этому офлайн-загрузчик ставит
    полотна туда же, куда их ставит Webots через ``Node.getPose``, и координаты
    веток больше не приходится дублировать числами в ``controllerArgs``.
    """
    block = _def_block(proto_tokens, belt_def)
    chain = _enclosing_blocks(proto_tokens, block[0]) + [block]
    pose = np.eye(4)
    for node_block in chain:
        pose = pose @ _node_transform(
            proto_tokens, node_block, instance_tokens, instance_block, defaults,
        )
    return pose


def _tray_mesh_pose_local(
    proto_tokens: list[_Token],
    instance_tokens: list[_Token], instance_block: tuple[int, int],
    defaults: dict[str, Any],
) -> np.ndarray:
    """Поза ``MVP_TRAY_MESH`` относительно оси шарнира (4x4).

    Как ``_belt_pose_local``, но первые ДВА самых внешних блока цепочки
    сознательно исключены: (1) обёртка тела самого PROTO (``] { ... }``
    сразу после списка полей — синтаксический контейнер без своих полей
    translation/rotation, всегда ровно один) и (2) корневой ``Robot`` —
    его translation/rotation это мировое размещение лотка целиком (то, что
    ``load_tray_scene`` отдельно читает как ``tray_yaw``/``tray_pivot`` из
    фактической позы экземпляра). В отличие от ``MvpConveyorSystem.proto``,
    где корень PROTO — это ``Pose`` ВНУТРИ отдельного размещающего ``Robot``
    (два уровня), у ``MvpSortingTray.proto`` корень PROTO и есть тот самый
    размещающий ``Robot`` (один уровень) — включать его здесь означало бы
    применить мировое размещение дважды.
    """
    block = _def_block(proto_tokens, "MVP_TRAY_MESH")
    chain = _enclosing_blocks(proto_tokens, block[0])[2:] + [block]
    pose = np.eye(4)
    for node_block in chain:
        pose = pose @ _node_transform(
            proto_tokens, node_block, instance_tokens, instance_block, defaults,
        )
    return pose


def _mesh_path(
    proto_tokens: list[_Token], proto_path: Path,
    world_tokens: list[_Token], instance_block: tuple[int, int],
    defaults: dict[str, Any],
) -> Path:
    """Путь до STL меша ковша.

    ``url`` в PROTO может быть либо литеральным списком строк, либо
    ``IS meshUrl`` — во втором случае значение резолвится так же, как
    ``translation``/``rotation`` в ``_node_transform``: из экземпляра в
    мире, если он его переопределяет (см. лоток B), иначе из дефолта PROTO.
    """
    mesh_block = _def_block(proto_tokens, "MVP_TRAY_MESH")
    start = _field_start(proto_tokens, *mesh_block, "url")
    if start is None:
        raise SceneFormatError(f"{proto_path}: Mesh не задаёт url")
    token = proto_tokens[start]
    if token.value == "[":
        urls = _string_list(proto_tokens, start, "Mesh.url")
    elif token.value == "IS" and start + 1 < len(proto_tokens):
        urls = _instance_string_list(
            world_tokens, instance_block, defaults, proto_tokens[start + 1].value,
        )
    else:
        raise SceneFormatError(f"{proto_path}: Mesh.url — неподдерживаемое значение")
    if not urls:
        raise SceneFormatError(f"{proto_path}: Mesh.url пуст")
    reference = urls[0]
    if "://" in reference:
        raise SceneFormatError(f"{proto_path}: удалённый STL нельзя загрузить офлайн")
    return (proto_path.parent / reference).resolve()


def load_tray_scene(
    world_path: str | Path,
    category: str,
    *,
    default_safe_margin_m: float = 0.03,
) -> LoadedTrayScene:
    """Построить актуальный ``SortingNode`` выбранной категории из ``.wbt``.

    ``default_safe_margin_m`` — политика планировщика, а не размер сцены.
    Если ``--safe-margin`` указан в ``controllerArgs``, он имеет приоритет.
    Размер исходной дорожки всегда читается из manifest мира.
    """
    world_path = Path(world_path).expanduser().resolve()
    if not world_path.is_file():
        raise FileNotFoundError(world_path)
    category = str(category).strip()
    if not category:
        raise ValueError("category не может быть пустой")
    if (
        not math.isfinite(default_safe_margin_m)
        or default_safe_margin_m < 0.0
    ):
        raise ValueError("safe margin должен быть неотрицательным")

    world_tokens = _tokenize(world_path.read_text(encoding="utf-8"), world_path)
    proto_path = _externproto_path(world_tokens, world_path, "MvpSortingTray.proto")
    if not proto_path.is_file():
        raise FileNotFoundError(proto_path)
    proto_tokens = _tokenize(proto_path.read_text(encoding="utf-8"), proto_path)
    defaults = _proto_defaults(proto_tokens, "MvpSortingTray")

    candidates = []
    for block in _blocks(world_tokens, "MvpSortingTray"):
        args_start = _field_start(world_tokens, *block, "controllerArgs")
        if args_start is None:
            continue
        raw_args = _string_list(world_tokens, args_start, "MvpSortingTray.controllerArgs")
        args = _parse_cli(raw_args, "MvpSortingTray.controllerArgs")
        classes = {
            item.strip() for item in _required_arg(args, "--classes", "MvpSortingTray").split(",")
            if item.strip()
        }
        if category in classes:
            candidates.append((block, raw_args, args))
    if not candidates:
        raise SceneFormatError(f"в {world_path.name} нет лотка для категории {category!r}")
    if len(candidates) > 1:
        raise SceneFormatError(f"категорию {category!r} обслуживают несколько лотков")
    tray_block, raw_args, args = candidates[0]

    reference_def = _required_arg(args, "--reference-def", "MvpSortingTray")
    reference_block = _def_block(world_tokens, reference_def)
    metadata_start = _field_start(world_tokens, *reference_block, "customData")
    if metadata_start is None or world_tokens[metadata_start].kind != "string":
        raise SceneFormatError(f"DEF {reference_def!r} не задаёт строковый customData")
    try:
        metadata = json.loads(world_tokens[metadata_start].value)
    except json.JSONDecodeError as error:
        raise SceneFormatError(f"customData {reference_def!r} содержит неверный JSON") from error
    if not isinstance(metadata, dict):
        raise SceneFormatError(f"customData {reference_def!r} должен содержать JSON-объект")
    if metadata.get("geometry_version") != GEOMETRY_VERSION:
        raise SceneFormatError(
            f"geometry_version={metadata.get('geometry_version')!r}, "
            f"поддерживается {GEOMETRY_VERSION}"
        )

    try:
        speed_m_s = abs(float(metadata["speed_m_s"]))
        source_belt_width_m = float(metadata["belt_width_m"])
        belt_specs = {
            str(item["id"]): item for item in metadata["belts"]
        }
    except (KeyError, TypeError, ValueError) as error:
        raise SceneFormatError(f"customData {reference_def!r}: неполная геометрия") from error
    if (
        not math.isfinite(speed_m_s) or speed_m_s <= 0.0
        or not math.isfinite(source_belt_width_m) or source_belt_width_m <= 0.0
    ):
        raise SceneFormatError(f"customData {reference_def!r}: неверные скорость/ширина")
    if "main" not in belt_specs or category not in belt_specs:
        raise SceneFormatError(
            f"customData {reference_def!r}: нужны полотна 'main' и {category!r}"
        )
    try:
        source_footprint = np.asarray(
            belt_specs["main"]["footprint_local"], dtype=float,
        )
        target_footprint = np.asarray(
            belt_specs[category]["footprint_local"], dtype=float,
        )
        source_x_range = (
            float(np.min(source_footprint[:, 0])),
            float(np.max(source_footprint[:, 0])),
        )
        source_width_from_footprint = float(np.ptp(source_footprint[:, 1]))
        target_belt_width_m = float(np.ptp(target_footprint[:, 1]))
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise SceneFormatError(
            f"customData {reference_def!r}: неверный footprint полотна {category!r}"
        ) from error
    if (
        not np.isfinite(source_footprint).all()
        or not np.isfinite(target_footprint).all()
        or source_x_range[1] <= source_x_range[0]
        or source_width_from_footprint <= 0.0
        or not math.isclose(
            source_width_from_footprint, source_belt_width_m,
            rel_tol=0.0, abs_tol=1e-9,
        )
        or not math.isfinite(target_belt_width_m)
        or target_belt_width_m <= 0.0
    ):
        raise SceneFormatError(
            f"customData {reference_def!r}: footprint полотен расходится с "
            "шириной или имеет неверный размер"
        )

    # Позы полотен разрешаются по дереву подключённого MvpConveyorSystem — так
    # же, как Webots делает это через Node.getPose. Раньше вместо этого
    # координаты веток дублировались числами в controllerArgs лотка
    # (--target-x/--target-y-near/--target-y-far/--source-y/--target-direction),
    # и при переносе ветки их приходилось править вручную в двух местах.
    system_proto_path = _externproto_path(
        world_tokens, world_path, "MvpConveyorSystem.proto",
    )
    if not system_proto_path.is_file():
        raise FileNotFoundError(system_proto_path)
    system_tokens = _tokenize(
        system_proto_path.read_text(encoding="utf-8"), system_proto_path,
    )
    system_defaults = _proto_defaults(system_tokens, "MvpConveyorSystem")
    system_blocks = [
        block for block in _blocks(world_tokens, "MvpConveyorSystem")
        if reference_block[0] < block[0] < reference_block[1]
    ]
    if len(system_blocks) != 1:
        raise SceneFormatError(
            f"в DEF {reference_def!r} ожидался ровно один MvpConveyorSystem, "
            f"найдено {len(system_blocks)}"
        )

    def _belt_frame(belt_id: str) -> tuple[np.ndarray, np.ndarray]:
        spec = belt_specs[belt_id]
        try:
            belt_def = str(spec["def"])
            velocity_local = np.asarray(spec["velocity_local_m_s"], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise SceneFormatError(
                f"customData {reference_def!r}: полотно {belt_id!r} без def/скорости"
            ) from error
        pose = _belt_pose_local(
            system_tokens, belt_def, world_tokens, system_blocks[0], system_defaults,
        )
        footprint = np.asarray(spec["footprint_local"], dtype=float)
        return (
            transform_points(footprint, pose),
            transform_vector(velocity_local * speed_m_s, pose),
        )

    source_world, source_velocity = _belt_frame("main")
    target_world, target_velocity = _belt_frame(category)
    source_y = float(0.5 * (source_world[:, 1].min() + source_world[:, 1].max()))
    target_x = float(0.5 * (target_world[:, 0].min() + target_world[:, 0].max()))
    target_y_near = float(target_world[:, 1].min())
    target_y_far = float(target_world[:, 1].max())
    source_x_range = (
        float(source_world[:, 0].min()), float(source_world[:, 0].max()),
    )
    target_belt_width_m = float(np.ptp(target_world[:, 0]))

    tray_translation = tuple(_instance_value(
        world_tokens, tray_block, defaults, "translation", 3,
    ))
    tray_rotation = tuple(_instance_value(
        world_tokens, tray_block, defaults, "rotation", 4,
    ))
    reference_translation = _field_numbers(
        world_tokens, reference_block, "translation", 3,
        (0.0, 0.0, 0.0), f"DEF {reference_def}.translation",
    )
    reference_rotation = _field_numbers(
        world_tokens, reference_block, "rotation", 4,
        (0.0, 0.0, 1.0, 0.0), f"DEF {reference_def}.rotation",
    )
    relative_pose = np.linalg.inv(_pose_matrix(reference_translation, reference_rotation)) @ _pose_matrix(
        tray_translation, tray_rotation,
    )
    tray_yaw = _planar_yaw(relative_pose[:3, :3], "поза лотка")
    tray_pivot = (float(relative_pose[0, 3]), float(relative_pose[1, 3]))

    motor = _named_block(proto_tokens, "RotationalMotor", "hinge_motor")
    # Дом (парковка) — minPosition, рабочий конец — maxPosition. Лоток-
    # заслонка ПАРКУЕТСЯ УЖЕ ПОВЁРНУТЫМ к дорожке (-90°) и ждёт там: доворот
    # на 90° под конкретный товар в такт не укладывается — живой прогон
    # показывал, что за окно допустимости ковш успевал дойти лишь до -26°.
    # Рабочий ход — это ВОЗВРАТ к нулю, он же и заталкивает товар на ветвь;
    # после чего лоток снова уходит в парковку под следующий товар.
    rest_angle = _resolved_motor_value(
        proto_tokens, motor, "minPosition", world_tokens, tray_block, defaults,
    )
    deploy_angle = _resolved_motor_value(
        proto_tokens, motor, "maxPosition", world_tokens, tray_block, defaults,
    )
    angular_rate = _resolved_motor_value(
        proto_tokens, motor, "maxVelocity", world_tokens, tray_block, defaults,
    )
    angular_acceleration = _resolved_motor_value(
        proto_tokens, motor, "acceleration", world_tokens, tray_block, defaults,
    )

    mesh_path = _mesh_path(proto_tokens, proto_path, world_tokens, tray_block, defaults)
    mesh = load_mesh(mesh_path)
    mesh_pose = _tray_mesh_pose_local(proto_tokens, world_tokens, tray_block, defaults)
    mesh_vertices = transform_points(mesh.vertices, mesh_pose)
    silhouette = geometry.silhouette_from_mesh_2d(mesh_vertices, mesh.faces)
    segments = geometry.convex_decomposition_2d(silhouette)
    c, s = math.cos(tray_yaw), math.sin(tray_yaw)
    planar_rotation = np.array([[c, -s], [s, c]])
    tray_parts = [segment @ planar_rotation.T for segment in segments]

    name_start = _field_start(world_tokens, *tray_block, "name")
    tray_name = (
        str(world_tokens[name_start].value)
        if name_start is not None and world_tokens[name_start].kind == "string"
        else str(defaults.get("name", category))
    )
    safe_margin = _float_arg(
        args, "--safe-margin", "MvpSortingTray", default_safe_margin_m,
    )
    target_span = abs(target_y_far - target_y_near)
    if (
        safe_margin < 0.0
        or 2.0 * safe_margin >= min(target_belt_width_m, target_span)
    ):
        raise SceneFormatError(
            "safe margin должен оставлять положительную ширину safe-зоны"
        )
    # Планировщик поддерживает осевую компоновку: главная лента вдоль X,
    # принимающая ветка вдоль Y. Направления берутся из самих векторов
    # скоростей, а не из знаковых аргументов вроде --target-direction.
    axis_tolerance = 1e-4 * speed_m_s
    if (
        abs(source_velocity[1]) > axis_tolerance
        or abs(target_velocity[0]) > axis_tolerance
    ):
        raise SceneFormatError(
            "поддерживается осевая компоновка: main вдоль X, ветка вдоль Y; "
            f"получено v_main={source_velocity.tolist()}, "
            f"v_target={target_velocity.tolist()}"
        )

    node = SortingNode(
        target_centerline_x=target_x,
        target_y_range=(target_y_near, target_y_far),
        source_centerline_y=source_y,
        source_x_range=source_x_range,
        belt_width_m=source_belt_width_m,
        safe_margin_m=safe_margin,
        tray_pivot=tray_pivot,
        tray_polygon_local=tray_parts,
        angle_limits=(rest_angle, deploy_angle),
        target_velocity=(0.0, float(target_velocity[1])),
        source_velocity=(float(source_velocity[0]), 0.0),
        target_belt_width_m=target_belt_width_m,
        angular_rate_max=angular_rate,
        angular_acceleration=angular_acceleration,
    )
    return LoadedTrayScene(
        node=node,
        category=category,
        tray_name=tray_name,
        world_path=world_path,
        proto_path=proto_path,
        mesh_path=mesh_path,
        conveyor_def=reference_def,
        conveyor_metadata=metadata,
        controller_args=raw_args,
    )


def load_sorting_node(
    world_path: str | Path, category: str, **kwargs,
) -> SortingNode:
    """Краткая форма ``load_tray_scene(...).node``."""
    return load_tray_scene(world_path, category, **kwargs).node
