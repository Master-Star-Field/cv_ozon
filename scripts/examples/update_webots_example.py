#!/usr/bin/env python3
"""Собрать компактный пример из последнего успешного запуска Webots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "out" / "webots"
DEFAULT_OUTPUT = ROOT / "examples" / "webots_cylinder"
CAMERAS = (
    "cam_left",
    "cam_right",
    "cam_top",
    "cam_front_left_45",
    "cam_front_right_45",
)


def latest_run(root: Path) -> Path:
    """Найти последний каталог с полным набором измерений и изображений."""
    candidates = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        required = [folder / "measurement_and_reconstruction.npz"]
        required.extend(folder / f"{name}_overlay.png" for name in CAMERAS)
        if all(path.is_file() for path in required):
            candidates.append(folder)
    if not candidates:
        raise FileNotFoundError(f"В {root} нет полного запуска Webots")
    return max(candidates, key=lambda path: path.name)


def camera_montage(
    source: Path, data: np.lib.npyio.NpzFile, output: Path,
) -> None:
    """Разместить пять наложений сегментации на одной иллюстрации."""
    tile_size = (612, 512)
    margin = 24
    title_height = 42
    canvas = Image.new(
        "RGB",
        (3 * tile_size[0] + 4 * margin, 2 * (tile_size[1] + title_height) + 3 * margin),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font_path = font_manager.findfont("DejaVu Sans")
    font = ImageFont.truetype(font_path, size=22)
    result_font = ImageFont.truetype(font_path, size=28)
    positions = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1))
    for name, (column, row) in zip(CAMERAS, positions):
        image = Image.open(source / f"{name}_overlay.png").convert("RGB")
        image.thumbnail(tile_size, Image.Resampling.LANCZOS)
        x = margin + column * (tile_size[0] + margin)
        y = margin + row * (tile_size[1] + title_height + margin)
        canvas.paste(image, (x, y + title_height))
        draw.text((x, y + 8), name, fill=(25, 25, 25), font=font)

    aabb = np.asarray(data["aabb_dims"], dtype=float)
    obb = np.sort(np.asarray(data["obb_dims"], dtype=float))[::-1]
    card_x = margin + 2 * (tile_size[0] + margin)
    card_y = margin + tile_size[1] + title_height + margin
    lines = (
        "Результат Webots",
        f"Категория: {data['category'].item()}",
        f"AABB: {aabb[0]:.1f} × {aabb[1]:.1f} × {aabb[2]:.1f} мм",
        f"OBB: {obb[0]:.1f} × {obb[1]:.1f} × {obb[2]:.1f} мм",
        f"Вершины: {len(data['surface_points']):,}",
        f"Треугольники: {len(data['surface_faces']):,}",
        "Красным показана сегментация товара.",
    )
    for index, line in enumerate(lines):
        draw.text(
            (card_x, card_y + 18 + 48 * index),
            line,
            fill=(35, 35, 35),
            font=result_font if index == 0 else font,
        )
    canvas.save(output, optimize=True)


def heightmap_figure(data: np.lib.npyio.NpzFile, output: Path) -> None:
    """Сохранить непосредственно измеренную карту верхней поверхности."""
    height = data["height"]
    x = data["x_coords"]
    y = data["y_coords"]
    figure, axis = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    image = axis.imshow(
        height,
        origin="lower",
        extent=(x[0], x[-1], y[0], y[-1]),
        aspect="equal",
        cmap="turbo",
    )
    axis.set_title("Карта высот профилометра")
    axis.set_xlabel("x, мм")
    axis.set_ylabel("y, мм")
    figure.colorbar(image, ax=axis, label="z, мм")
    figure.savefig(output, dpi=160, facecolor="white")
    plt.close(figure)


def reconstruction_figure(data: np.lib.npyio.NpzFile, output: Path) -> None:
    """Отрисовать восстановленную поверхность на белом фоне."""
    points = np.asarray(data["surface_points"], dtype=float)
    triangles = np.asarray(data["surface_faces"], dtype=np.int64)
    faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
    mesh = pv.PolyData(points, faces)

    plotter = pv.Plotter(off_screen=True, window_size=(1400, 800))
    plotter.set_background("white")
    plotter.add_mesh(
        mesh,
        color="#d86b35",
        smooth_shading=True,
        specular=0.18,
        show_edges=False,
    )
    plotter.add_axes(line_width=3, color="black")
    plotter.camera_position = (
        (420.0, -520.0, 310.0),
        (0.0, 0.0, 20.0),
        (0.0, 0.0, 1.0),
    )
    plotter.camera.zoom(1.35)
    plotter.screenshot(output, transparent_background=False)
    plotter.close()


def summary(data: np.lib.npyio.NpzFile, source: Path, output: Path) -> None:
    """Записать численные результаты, показанные на иллюстрациях."""
    payload = {
        "source": "Webots: cylinder",
        "category": str(data["category"].item()),
        "aabb_mm": np.asarray(data["aabb_dims"], dtype=float).round(3).tolist(),
        "obb_mm": sorted(
            np.asarray(data["obb_dims"], dtype=float).round(3).tolist(),
            reverse=True,
        ),
        "heightmap_shape": list(data["height"].shape),
        "valid_height_samples": int(np.isfinite(data["height"]).sum()),
        "surface_vertices": int(len(data["surface_points"])),
        "surface_triangles": int(len(data["surface_faces"])),
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="каталог конкретного запуска; по умолчанию берётся последний полный",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source = args.run.resolve() if args.run else latest_run(DEFAULT_SOURCE)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source / "measurement_and_reconstruction.npz", allow_pickle=False) as data:
        camera_montage(source, data, output / "camera_segmentation.png")
        heightmap_figure(data, output / "heightmap.png")
        reconstruction_figure(data, output / "reconstruction.png")
        summary(data, source, output / "result.json")
    shutil.copy2(source / "cam_top_rgb.png", output / "cam_top_rgb.png")
    print(f"Пример обновлён из {source}")
    print(f"Результат: {output}")


if __name__ == "__main__":
    main()
