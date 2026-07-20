#!/usr/bin/env python3
"""Сгенерировать PNG-вывески с буквой категории для лотков-отсекателей.

Цвет фона каждой вывески совпадает с цветом соответствующего
``CollectionBin``, чтобы в сцене визуально было видно, какая вывеска,
ковш и приёмный короб относятся друг к другу.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = ROOT / "webots" / "assets" / "mechanisms" / "tray"

# (буква, цвет фона 0-255, цвет текста)
LABELS = {
    "C": ((176, 64, 51), (255, 255, 255)),
    "D": ((51, 77, 140), (255, 255, 255)),
    "B": ((59, 122, 87), (255, 255, 255)),
}

SIZE = 512


def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> int:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    font = _font(int(SIZE * 0.62))
    for letter, (bg, fg) in LABELS.items():
        image = Image.new("RGB", (SIZE, SIZE), bg)
        draw = ImageDraw.Draw(image)
        bbox = draw.textbbox((0, 0), letter, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            ((SIZE - w) / 2 - bbox[0], (SIZE - h) / 2 - bbox[1]),
            letter, fill=fg, font=font,
        )
        border = 10
        draw.rectangle(
            [border, border, SIZE - border, SIZE - border],
            outline=fg, width=border,
        )
        path = TARGET_DIR / f"label_{letter}.png"
        image.save(path)
        print(f"{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
