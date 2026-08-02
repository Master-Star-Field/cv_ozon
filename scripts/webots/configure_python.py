#!/usr/bin/env python3
"""Подключить контроллеры Webots к виртуальному окружению проекта."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import subprocess


ROOT = Path(__file__).resolve().parents[2]
CONTROLLERS = (
    ROOT / "webots" / "controllers" / "reconstruction_controller",
    ROOT / "webots" / "controllers" / "rig_editor_controller",
    ROOT / "webots" / "controllers" / "tray_controller",
    ROOT / "webots" / "controllers" / "product_spawner",
)


def venv_python(root: Path = ROOT) -> Path:
    """Интерпретатор внутри .venv на любой ОС.

    Windows кладёт его в ``.venv/Scripts/python.exe``, POSIX — в
    ``.venv/bin/python``. Жёсткий ``bin/python`` делал запуск
    неработоспособным на Windows.
    """
    candidates = (
        root / ".venv" / "bin" / "python",
        root / ".venv" / "bin" / "python3",
        root / ".venv" / "Scripts" / "python.exe",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def venv_bin(root: Path = ROOT) -> Path:
    """Каталог исполняемых файлов .venv (bin или Scripts)."""
    scripts = root / ".venv" / "Scripts"
    return scripts if scripts.is_dir() else root / ".venv" / "bin"


def configure() -> Path:
    # Сохраняем путь внутри .venv. После resolve() Webots мог бы запустить
    # базовый интерпретатор без установленных зависимостей проекта.
    python = venv_python()
    if not python.exists():
        raise FileNotFoundError(
            f"Не найден {python}. Сначала создайте .venv проекта."
        )
    content = (
        "; создано scripts/webots/configure_python.py\n"
        "[python]\n"
        f"COMMAND = {python}\n\n"
        "[environment variables]\n"
        f"PYTHONPATH = {ROOT}\n"
    )
    for folder in CONTROLLERS:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "runtime.ini").write_text(content, encoding="utf-8")
    return python


def configure_preferences(python: Path) -> None:
    if platform.system() != "Darwin":
        raise RuntimeError(
            "Автонастройка Preferences реализована только для macOS."
        )
    subprocess.run(
        [
            "defaults", "write", "com.cyberbotics.Webots-R2025a",
            "General.pythonCommand", "-string", str(python),
        ],
        check=True,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preferences", action="store_true",
        help="записать путь также в Webots R2025a Preferences на macOS",
    )
    args = parser.parse_args(argv)
    python = configure()
    print(f"Python для Webots: {python}")
    for folder in CONTROLLERS:
        print(f"  {folder / 'runtime.ini'}")
    if args.preferences:
        configure_preferences(python)
        print("Настройки Webots обновлены. Полностью перезапустите Webots.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
