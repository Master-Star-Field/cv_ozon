#!/usr/bin/env python3
"""Подготовить товары в метрах и отдельный мир Webots для каждого STL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simcv import meshio


PRODUCTS = [
    ("bottle", "Бутылка.stl", 0.6, (0.15, 0.42, 0.82)),
    ("box_300_200_200", "Короб 300х200х200.stl", 2.0, (0.62, 0.42, 0.20)),
    ("box_400_400_300", "Короб 400х400х300.stl", 4.0, (0.48, 0.30, 0.15)),
    ("lunchbox", "ЛанчБокс.stl", 0.8, (0.20, 0.62, 0.42)),
    ("bag", "Мешок.stl", 2.0, (0.68, 0.64, 0.52)),
    ("detergent", "Моющее средство.STL", 1.8, (0.14, 0.50, 0.82)),
    ("pouf", "Пуфик.stl", 5.0, (0.52, 0.22, 0.55)),
    ("handle", "Ручка.stl", 0.12, (0.22, 0.24, 0.26)),
    ("plate", "Тарелка.stl", 0.45, (0.86, 0.86, 0.82)),
    ("cylinder", "Цилиндр.stl", 4.0, (0.76, 0.28, 0.16)),
    ("helmet", "Шлем.stl", 1.2, (0.90, 0.55, 0.10)),
]

CONVEYOR_SIZE_M = (4.0, 0.5, 0.114)
CONVEYOR_SPEED_M_S = 1.0
# Товар появляется над полотном и опускается на него под действием физики
# Webots. Зазор достаточно велик, чтобы падение было настоящим, но товар
# успевал стабилизироваться до измерительной зоны.
PRODUCT_DROP_CLEARANCE_M = 0.05
WEBOTS_CONVEYOR_URL = (
    "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/"
    "projects/objects/factory/conveyors/protos/ConveyorBelt.proto"
)


WORLD_TEMPLATE = """#VRML_SIM R2025a utf8

EXTERNPROTO "{conveyor_url}"
EXTERNPROTO "../protos/SensorRig.proto"
EXTERNPROTO "../protos/Product.proto"

WorldInfo {{
  title "Ozon reconstruction conveyor: {slug}"
  basicTimeStep 1
  coordinateSystem "ENU"
  randomSeed 20250717
  contactProperties [
    ContactProperties {{
      material1 "default"
      material2 "product material"
      coulombFriction [ 1.2 ]
      bounce 0
    }}
  ]
}}
Viewpoint {{
  orientation 0.2225866536176449 0.4018237185427318 -0.8882527122659352 0.9023252803012283
  position -1.6853969269380153 1.767902190497559 1.4076103346972046
  fieldOfView 0.72
}}
Background {{
  skyColor [ 1 1 1 ]
  luminosity 1
}}
DirectionalLight {{
  direction 0.35 0.25 -1
  intensity 1.4
  ambientIntensity 0.45
  color 1 1 1
  castShadows TRUE
}}
PointLight {{
  location 0.45 -0.35 1.25
  intensity 0.75
  ambientIntensity 0
  attenuation 0 0 1
  color 0.86 0.92 1
  castShadows TRUE
}}
Solid {{
  translation 0 0 -0.105
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColor 0.92 0.92 0.92
        roughness 0.82
        metalness 0
      }}
      geometry DEF FLOOR_BOX Box {{
        size 5 2 0.1
      }}
    }}
  ]
  name "factory floor"
  boundingObject USE FLOOR_BOX
}}
DEF CONVEYOR ConveyorBelt {{
  name "recognition conveyor"
  size {conveyor_x:.6f} {conveyor_y:.6f} {conveyor_z:.6f}
  appearance PBRAppearance {{
    baseColor 0.045 0.050 0.055
    roughness 0.92
    metalness 0
  }}
  speed {conveyor_speed:.6f}
  acceleration -1
  timer 0
  borderThickness 0.03
  borderHeight 0.01
}}
SensorRig {{
  translation 0 0 {conveyor_z:.6f}
}}
DEF PRODUCT Product {{
  translation -1.55 0 {product_z:.6f}
  name "{slug}"
  visualUrl [ "../assets/products/{slug}/visual.stl" ]
  collisionSize {collision_x:.7f} {collision_y:.7f} {collision_z:.7f}
  collisionCenter {center_x:.7f} {center_y:.7f} {center_z:.7f}
  baseColor {r:.5f} {g:.5f} {b:.5f}
  roughness 0.58
  metalness 0
  mass {mass:.5f}
}}
"""


def _stable_rest_pose(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, float]:
    """Поставить произвольный меш на наиболее вероятную устойчивую грань."""
    try:
        transforms, probabilities = trimesh.poses.compute_stable_poses(
            mesh, sigma=0.0, n_samples=1,
        )
        if len(transforms):
            index = int(np.argmax(probabilities))
            placed = mesh.copy()
            placed.apply_transform(transforms[index])
            return meshio.rest_on_conveyor(placed), float(probabilities[index])
    except Exception as error:
        print(f"  не удалось найти устойчивую позу, используется исходная: {error}")
    return meshio.rest_on_conveyor(mesh), 0.0


def prepare_one(source: Path, target: Path) -> dict:
    loaded = trimesh.load_mesh(source, process=True)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    mesh, stable_probability = _stable_rest_pose(loaded)
    mesh.apply_scale(0.001)
    target.mkdir(parents=True, exist_ok=True)
    mesh.export(target / "visual.stl")
    bounds = np.asarray(mesh.bounds, dtype=float)
    collision_size = bounds[1] - bounds[0]
    collision_center = 0.5 * (bounds[0] + bounds[1])
    return {
        "source": str(source.relative_to(ROOT)),
        "bounds_m": np.asarray(mesh.bounds).round(7).tolist(),
        "dimensions_mm": (1000.0 * mesh.extents).round(3).tolist(),
        "stable_pose_probability": round(stable_probability, 6),
        "visual_faces": int(len(mesh.faces)),
        "collision": {
            "type": "Box",
            "size_m": collision_size.round(7).tolist(),
            "center_m": collision_center.round(7).tolist(),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)
    webots = ROOT / "webots"
    assets = webots / "assets" / "products"
    worlds = webots / "worlds"
    if args.clean:
        shutil.rmtree(assets, ignore_errors=True)
    assets.mkdir(parents=True, exist_ok=True)
    worlds.mkdir(parents=True, exist_ok=True)

    catalog = {}
    for slug, filename, mass, color in PRODUCTS:
        source = ROOT / "data" / "Stl" / filename
        if not source.exists():
            raise FileNotFoundError(source)
        metadata = prepare_one(source, assets / slug)
        metadata.update({"slug": slug, "mass_kg": mass, "color": color})
        catalog[slug] = metadata
        collision = metadata["collision"]
        world = WORLD_TEMPLATE.format(
            slug=slug, mass=mass, r=color[0], g=color[1], b=color[2],
            conveyor_url=WEBOTS_CONVEYOR_URL,
            conveyor_x=CONVEYOR_SIZE_M[0],
            conveyor_y=CONVEYOR_SIZE_M[1],
            conveyor_z=CONVEYOR_SIZE_M[2],
            conveyor_speed=CONVEYOR_SPEED_M_S,
            product_z=CONVEYOR_SIZE_M[2] + PRODUCT_DROP_CLEARANCE_M,
            collision_x=collision["size_m"][0],
            collision_y=collision["size_m"][1],
            collision_z=collision["size_m"][2],
            center_x=collision["center_m"][0],
            center_y=collision["center_m"][1],
            center_z=collision["center_m"][2],
        )
        (worlds / f"conveyor_{slug}.wbt").write_text(world, encoding="utf-8")
        print(f"{slug:20} {metadata['dimensions_mm']} мм")

    (assets / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copyfile(
        worlds / "conveyor_cylinder.wbt",
        worlds / "conveyor_reconstruction.wbt",
    )
    print(f"Готово: {len(catalog)} товаров, мир: {worlds / 'conveyor_reconstruction.wbt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
