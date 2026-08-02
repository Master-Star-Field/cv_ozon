#!/usr/bin/env python3
"""Открыть подготовленный мир с товаром в Webots R2025a."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from configure_python import configure, venv_bin, venv_python


ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = (
    "bottle", "box_300_200_200", "box_400_400_300", "box_500_500_375", "lunchbox",
    "bag", "detergent", "pouf", "handle", "plate", "cylinder", "helmet",
)


def find_webots() -> str:
    """Исполняемый файл Webots: сперва PATH, затем типовые места установки."""
    command = shutil.which("webots")
    if command:
        return command
    candidates = (
        # macOS
        Path("/Applications/Webots.app/Contents/MacOS/webots"),
        Path.home() / "Applications/Webots.app/Contents/MacOS/webots",
        # Linux (tarball, apt, snap)
        Path("/usr/local/webots/webots"),
        Path("/usr/share/webots/webots"),
        Path("/snap/bin/webots"),
        Path.home() / "webots/webots",
        # Windows
        Path("C:/Program Files/Webots/msys64/mingw64/bin/webots.exe"),
        Path("C:/Program Files/Webots/webots.exe"),
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "Webots не найден. Установите R2025a или добавьте webots в PATH.\n"
        "Проверенные места:\n  " + "\n  ".join(str(c) for c in candidates)
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--product",
        choices=PRODUCTS,
        default=None,
        help=(
            "товар для однотоварного мира; вместе с --mvp временно заменяет "
            "последовательность спавнера, не изменяя mvp.wbt"
        ),
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="число товаров при запуске --mvp с --product (по умолчанию 1)",
    )
    parser.add_argument(
        "--products-dir", default=None,
        help=(
            "директория с произвольными STL для мира mvp_custom.wbt. "
            "Путь абсолютный или относительно корня проекта; поиск рекурсивный. "
            "Габариты, масса и цвет считаются из самих мешей на лету."
        ),
    )
    parser.add_argument(
        "--interval", type=float, default=None,
        help=(
            "интервал подачи товаров, с (перекрывает значение из .wbt). "
            "При скорости ленты 1 м/с это же и шаг между товарами в метрах."
        ),
    )
    parser.add_argument(
        "--mvp", action="store_true",
        help="открыть полный физический мир mvp.wbt",
    )
    parser.add_argument(
        "--rig-editor", action="store_true",
        help="открыть отдельный мир ручной настройки SensorRig",
    )
    parser.add_argument(
        "--world", default=None,
        help="имя файла в webots/worlds/ для запуска напрямую, в обход --product",
    )
    parser.add_argument("--fast", action="store_true", help="Webots fast mode")
    parser.add_argument("--batch", action="store_true", help="скрыть GUI controls")
    parser.add_argument(
        "--stdio", action="store_true", help="печатать stdout/stderr Webots"
    )
    parser.add_argument(
        "--speed-diagnostics", action="store_true",
        help="печатать фактическую скорость товаров и real-time factor",
    )
    args = parser.parse_args(argv)
    configure()
    if args.world:
        world = ROOT / "webots" / "worlds" / args.world
    elif args.mvp:
        world = ROOT / "webots" / "worlds" / "mvp.wbt"
    elif args.rig_editor:
        world = ROOT / "webots" / "worlds" / "sensor_rig_calibration.wbt"
    else:
        product = args.product or "cylinder"
        world = ROOT / "webots" / "worlds" / f"conveyor_{product}.wbt"
    if not world.exists():
        subprocess.run(
            [str(venv_python()),
             str(ROOT / "scripts" / "webots" / "prepare_assets.py")],
            check=True,
            cwd=ROOT,
        )
    command = [find_webots()]
    if args.batch:
        command.append("--batch")
    if args.fast:
        command.append("--mode=fast")
    if args.stdio:
        command.extend(("--stdout", "--stderr"))
    command.append(str(world))
    environment = os.environ.copy()
    environment["PATH"] = (
        str(venv_bin()) + os.pathsep + environment.get("PATH", "")
    )
    environment["PYTHONPATH"] = (
        str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    )
    environment["SIMCV_WEBOTS_RECON_WINDOW"] = "0" if args.batch else "1"
    # Контроллеры Webots запускаются из собственных каталогов. Относительный
    # sysid-путь иначе оказался бы внутри webots/controllers/... вместо
    # ожидаемого каталога проекта.
    sysid_out = environment.get("SIMCV_SYSID_OUT")
    if sysid_out:
        sysid_path = Path(sysid_out).expanduser()
        if not sysid_path.is_absolute():
            sysid_path = ROOT / sysid_path
        environment["SIMCV_SYSID_OUT"] = str(sysid_path.resolve())
    if args.speed_diagnostics:
        environment["SIMCV_WEBOTS_SPEED_DIAGNOSTICS"] = "1"
    if args.interval is not None:
        environment["SIMCV_WEBOTS_SPAWN_INTERVAL"] = str(args.interval)
    if args.products_dir:
        environment["SIMCV_WEBOTS_PRODUCTS_DIR"] = str(
            Path(args.products_dir).expanduser()
        )
    if args.mvp and args.product:
        environment["SIMCV_WEBOTS_SPAWN_SEQUENCE"] = args.product
        environment["SIMCV_WEBOTS_SPAWN_COUNT"] = str(
            1 if args.count is None else max(0, args.count)
        )
    return subprocess.run(
        command, cwd=ROOT, env=environment, check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
