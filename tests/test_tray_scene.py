"""Тесты офлайн-загрузки геометрии лотков из мира Webots."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from simcv import geometry
from simcv.meshio import load_mesh
from simcv.tray_scene import SceneFormatError, load_sorting_node, load_tray_scene


ROOT = Path(__file__).resolve().parents[1]
MVP_WORLD = ROOT / "webots" / "worlds" / "mvp.wbt"
# Синтетический мир ниже использует свой собственный простой PROTO-шаблон
# (без Transform/scale) — ему нужен меш уже в метрах с началом координат в
# оси шарнира, как раньше. Реальный mvp.wbt с REAL_TRAY_MESH проверяется
# отдельно, с учётом translation+rotation из MvpSortingTray.proto (меш уже
# заранее отмасштабирован в метры на диске — см. covsh_500mm_m.stl).
TRAY_MESH = ROOT / "webots" / "assets" / "conveyors" / "mvp" / "covsh_less_m.stl"
REAL_TRAY_MESH = ROOT / "webots" / "assets" / "conveyors" / "mvp" / "covsh_500mm_m.stl"
# Посадка ковша: начало координат STL и есть кромка у оси шарнира, поэтому
# перенос — только подъём по Z, а поворот разворачивает серп вокруг его
# СОБСТВЕННОЙ длинной оси, подставляя товару вогнутую сторону
# (meshTranslation/meshRotation в MvpSortingTray.proto).
REAL_TRAY_MESH_TRANSLATION = np.array([0.0, 0.0, 0.3])
REAL_TRAY_MESH_ROTATION = (0.0, 1.0, 0.0, math.pi)


def _polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))))


def _write_synthetic_scene(tmp_path: Path, duplicate: bool = False) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    proto = tmp_path / "MvpSortingTray.proto"
    proto.write_text(
        f'''#VRML_SIM R2025a utf8
PROTO MvpSortingTray [
  field SFVec3f translation 0 0 0
  field SFRotation rotation 0 0 1 0
  field SFString name "лоток"
  field MFString controllerArgs []
  field SFFloat deployAngle 3
  field SFFloat maxVelocity 4
  field SFFloat hingeAcceleration 10
] {{
  Robot {{
    translation IS translation
    rotation IS rotation
    children [
      HingeJoint {{
        device [
          RotationalMotor {{
            name "hinge_motor"
            minPosition -0.2
            maxPosition IS deployAngle
            maxVelocity IS maxVelocity
            acceleration IS hingeAcceleration
          }}
        ]
        endPoint Solid {{
          children [
            Shape {{ geometry DEF MVP_TRAY_MESH Mesh {{ url [ {json.dumps(str(TRAY_MESH))} ] }} }}
          ]
        }}
      }}
    ]
  }}
}}
''',
        encoding="utf-8",
    )

    # Геометрия ветвей задаётся ТОЛЬКО позами узлов внутри конвейерной
    # системы; manifest описывает полотно в его собственной системе. Ни одной
    # мировой координаты дорожки в controllerArgs больше нет.
    system_proto = tmp_path / "MvpConveyorSystem.proto"
    system_proto.write_text(
        '''#VRML_SIM R2025a utf8
PROTO MvpConveyorSystem [
  field SFVec3f mainTranslation 0 -0.35 0
  field SFVec3f branchTranslation 0.25 0.9 0
] {
  Pose {
    children [
      Pose {
        translation IS mainTranslation
        children [ DEF CONV_MAIN Pose { } ]
      }
      Pose {
        translation IS branchTranslation
        rotation 0 0 1 1.5707963267948966
        children [ DEF CONV_X Pose { } ]
      }
    ]
  }
}
''',
        encoding="utf-8",
    )

    metadata = {
        "geometry_version": 1,
        "speed_m_s": 1.2,
        "belt_width_m": 0.7,
        "belts": [
            {
                "id": "main",
                "def": "CONV_MAIN",
                "footprint_local": [[-1, -0.35], [1, -0.35], [1, 0.35], [-1, 0.35]],
                "velocity_local_m_s": [-1.0, 0.0],
                "centerline_local": [[-1, 0.0], [1, 0.0]],
            },
            {
                "id": "X",
                "def": "CONV_X",
                "footprint_local": [[-1, -0.45], [1, -0.45], [1, 0.45], [-1, 0.45]],
                "velocity_local_m_s": [-1.0, 0.0],
                "centerline_local": [[-1, 0.0], [1, 0.0]],
            },
        ],
    }
    args = '''
  controllerArgs [
    "--classes" "C,X"
    "--reference-def" "FRAME"
    "--safe-margin" "0.04"
  ]'''
    tray = f'''MvpSortingTray {{
  translation 1 3 0
  rotation 0 0 1 {math.pi / 2 + 0.3}
  name "тестовый X"
  deployAngle 1.25
  maxVelocity 2.5
  hingeAcceleration 7
{args}
}}
'''
    world = tmp_path / "scene.wbt"
    world.write_text(
        f'''#VRML_SIM R2025a utf8
EXTERNPROTO "MvpSortingTray.proto"
EXTERNPROTO "MvpConveyorSystem.proto"
DEF FRAME Robot {{
  translation 1 2 0
  rotation 0 0 1 {math.pi / 2}
  customData {json.dumps(json.dumps(metadata, separators=(",", ":")))}
  children [
    MvpConveyorSystem {{
    }}
  ]
}}
{tray}
{tray if duplicate else ""}
''',
        encoding="utf-8",
    )
    return world


def test_real_mvp_uses_exact_stl_decomposition_for_both_trays():
    c = load_tray_scene(MVP_WORLD, "C")
    d = load_tray_scene(MVP_WORLD, "D")

    assert c.mesh_path == REAL_TRAY_MESH.resolve()
    assert d.mesh_path == c.mesh_path
    assert c.tray_name == "лоток C"
    assert d.tray_name == "лоток D"
    assert c.node.tray_pivot != d.node.tray_pivot
    assert len(c.node.tray_polygon_local) == len(d.node.tray_polygon_local)
    assert c.node.belt_width_m == pytest.approx(0.52)
    assert d.node.belt_width_m == pytest.approx(0.52)
    # Ширина ветви берётся как габарит её footprint'а, приведённого к опорной
    # системе фактическими позами узлов, а не числом из controllerArgs. В
    # сохранённом мире ручные rotation несут остаток порядка 5e-6 рад
    # (точность экспорта GUI, не диагональная компоновка), поэтому габарит
    # чуть-чуть шире номинала — допуск ослаблен ровно на эту величину.
    assert c.node.target_width_m == pytest.approx(0.74, abs=1e-4)
    assert d.node.target_width_m == pytest.approx(0.74, abs=1e-4)
    assert c.node.source_x_range == pytest.approx((-2.3635, 2.3635), abs=1e-4)
    assert d.node.source_x_range == pytest.approx((-2.3635, 2.3635), abs=1e-4)

    mesh = load_mesh(REAL_TRAY_MESH)
    rot = geometry.axis_angle_matrix(REAL_TRAY_MESH_ROTATION)
    vertices = mesh.vertices @ rot.T + REAL_TRAY_MESH_TRANSLATION
    silhouette = geometry.silhouette_from_mesh_2d(vertices, mesh.faces)
    source_area = _polygon_area(silhouette)
    parts_area = sum(_polygon_area(part) for part in c.node.tray_polygon_local)
    # rel=1e-9 держалось, пока меш не проходил через переносимую позу (scale+
    # rotate+translate) — теперь тест и load_tray_scene считают эквивалентное
    # преобразование в разном порядке float-операций, накапливая ~1.6e-6
    # относительной погрешности (замерено). 1e-5 всё ещё на порядки строже,
    # чем реальный баг декомпозиции (потеря/дублирование куска) дал бы.
    assert parts_area == pytest.approx(source_area, rel=1e-5, abs=1e-12)


def test_loader_reads_changed_world_proto_and_reference_pose(tmp_path: Path):
    scene = load_tray_scene(_write_synthetic_scene(tmp_path), "X")
    node = scene.node

    # FRAME повёрнут на +90°, поэтому мировая разность (0, 1) становится
    # локальной координатой pivot=(1, 0), а относительный yaw равен 0.3.
    assert node.tray_pivot == pytest.approx((1.0, 0.0), abs=1e-9)
    assert node.source_x_range == pytest.approx((-1.0, 1.0))
    assert node.target_centerline_x == pytest.approx(0.25)
    assert node.target_y_range == pytest.approx((-0.1, 1.9))
    assert node.source_centerline_y == pytest.approx(-0.35)
    assert node.belt_width_m == pytest.approx(0.7)
    assert node.target_belt_width_m == pytest.approx(0.9)
    assert node.safe_margin_m == pytest.approx(0.04)
    assert node.source_velocity == pytest.approx((-1.2, 0.0))
    assert node.target_velocity == pytest.approx((0.0, -1.2))
    assert node.angle_limits == pytest.approx((-0.2, 1.25))
    assert node.angular_rate_max == pytest.approx(2.5)
    assert node.angular_acceleration == pytest.approx(7.0)
    assert scene.tray_name == "тестовый X"
    assert scene.conveyor_def == "FRAME"

    # Поворот частей берётся из позы мира, а не из отдельной константы.
    mesh = load_mesh(TRAY_MESH)
    silhouette = geometry.silhouette_from_mesh_2d(mesh.vertices, mesh.faces)
    expected = geometry.convex_decomposition_2d(silhouette)[0]
    c, s = math.cos(0.3), math.sin(0.3)
    rotation = np.array([[c, -s], [s, c]])
    assert scene.node.tray_polygon_local[0] == pytest.approx(expected @ rotation.T)


def test_short_form_returns_node_and_ambiguous_category_is_rejected(tmp_path: Path):
    world = _write_synthetic_scene(tmp_path)
    assert load_sorting_node(world, "X").target_centerline_x == pytest.approx(0.25)

    duplicate_world = _write_synthetic_scene(tmp_path / "duplicate", duplicate=True)
    with pytest.raises(SceneFormatError, match="несколько лотков"):
        load_tray_scene(duplicate_world, "X")


def test_missing_tray_category_is_reported():
    with pytest.raises(SceneFormatError, match="нет лотка"):
        load_tray_scene(MVP_WORLD, "Z")


def test_branch_move_in_proto_alone_changes_derived_geometry(tmp_path: Path):
    """Перенос ветви в PROTO меняет геометрию узла без правок где-либо ещё.

    Это и есть контракт, ради которого из controllerArgs убраны
    ``--target-x``/``--target-y-near``/``--target-y-far``/``--source-y``/
    ``--target-direction``: раньше те же координаты жили ВТОРЫМ экземпляром в
    аргументах лотка, и перенос ветви требовал согласованной правки в двух
    файлах. Рассогласование при этом ничем не ловилось до запуска Webots.
    """
    world = _write_synthetic_scene(tmp_path)
    before = load_sorting_node(world, "X")

    proto = tmp_path / "MvpConveyorSystem.proto"
    proto.write_text(
        proto.read_text(encoding="utf-8").replace(
            "branchTranslation 0.25 0.9 0", "branchTranslation 0.55 0.9 0",
        ),
        encoding="utf-8",
    )
    after = load_sorting_node(world, "X")

    assert before.target_centerline_x == pytest.approx(0.25)
    assert after.target_centerline_x == pytest.approx(0.55)
    # Всё остальное не сдвинулось: перенос ветви по X не трогает ни главную
    # ленту, ни ось лотка, ни протяжённость самой ветви вдоль хода.
    assert after.target_y_range == pytest.approx(before.target_y_range)
    assert after.source_centerline_y == pytest.approx(before.source_centerline_y)
    assert after.tray_pivot == pytest.approx(before.tray_pivot)
