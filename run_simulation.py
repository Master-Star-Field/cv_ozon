#!/usr/bin/env python3
"""Симуляция-тестбенч: объект едет по конвейеру, датчики его измеряют,
пайплайн оценивает габариты и «круг в сечении» и сравнивает с эталоном из STL.

Открывает два окна:
  1) 3-D среда (конвейер + движущийся объект + камеры/лазер + оверлей метрик);
  2) 3-D реконструкция объекта из датчиков + таблица оценка/эталон.

Примеры:
    python run_simulation.py --stl "data/Stl/Цилиндр.stl"
    python run_simulation.py --stl ".../Тарелка.stl" --offscreen
    python run_simulation.py --stl ".../Мешок.stl" --no-noise
"""
from __future__ import annotations

import argparse
from pathlib import Path

from simcv import config, groundtruth
from simcv.paths import OUT
from simcv.pipeline import simulate_stl
from simcv.poses import POSE_SUITE, pose_by_name


def print_report(stl_path, est, gt):
    print(f"\n=== {stl_path.name} ===")
    print("[ЭТАЛОН из STL]")
    print(groundtruth_indent(gt.summary()))
    print("[ОЦЕНКА из датчиков]")
    print(groundtruth_indent(est.summary()))
    same = est.decision.category == gt.decision.category
    print(f">> Категория: оценка={est.decision.category} эталон={gt.decision.category} "
          f"-> {'СОВПАДЕНИЕ' if same else 'РАСХОЖДЕНИЕ'}")


def groundtruth_indent(text: str) -> str:
    return "\n".join("  " + ln for ln in text.splitlines())


def save_segmentation_debug(readings, stem: str):
    """Сохранить RGB/background/mask overlay для RGB segmenter path."""
    import cv2
    import numpy as np

    folder = OUT / f"{stem}_segmentation"
    folder.mkdir(parents=True, exist_ok=True)
    for reading in readings:
        if getattr(reading, "source_rgb", None) is None:
            continue
        rgb = reading.source_rgb
        background = reading.background_rgb
        overlay = rgb.astype(np.float32).copy()
        red = np.array([235.0, 45.0, 45.0])
        overlay[reading.mask] = 0.55 * overlay[reading.mask] + 0.45 * red
        outputs = {
            "rgb": rgb,
            "background": background,
            "mask": reading.mask.astype(np.uint8) * 255,
            "overlay": np.clip(overlay, 0, 255).astype(np.uint8),
        }
        for suffix, image in outputs.items():
            if image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(folder / f"{reading.name}_{suffix}.png"), image)
    print(f"Сегментация сохранена: {folder}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Симуляция-тестбенч CV-оценки (Трек 3)")
    ap.add_argument("--stl", required=True, help="путь к STL")
    ap.add_argument("--offscreen", action="store_true",
                    help="без GUI: сохранить GIF среды и PNG реконструкции в out/")
    ap.add_argument("--no-noise", action="store_true", help="отключить шум датчиков")
    ap.add_argument("--no-recon-window", action="store_true",
                    help="не открывать окно реконструкции")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--save-segmentation", action="store_true",
        help="сохранить RGB, empty-belt, mask и overlay в out/",
    )
    ap.add_argument("--camera-config", choices=sorted(config.CAMERA_CONFIGS),
                    default="new", help="расположение камер: old или new")
    ap.add_argument("--high-quality", action="store_true",
                    help="HQ: laser 0.5×0.2 мм, voxel 1.5 мм, камеры 2448 px")
    ap.add_argument(
        "--refinement", choices=("off", "auto", "always"), default="auto",
        help="surface refinement: off, auto у порога K, always для качества",
    )
    ap.add_argument(
        "--camera-fusion", choices=("strict", "robust"),
        default=config.RECON.camera_fusion_mode,
        help="strict=min всех камер; robust=consensus с одним допустимым outlier",
    )
    ap.add_argument(
        "--pose", choices=[pose.name for pose in POSE_SUITE], default="natural",
        help="детерминированный поворот/сдвиг товара из pose benchmark",
    )
    ap.add_argument(
        "--camera-input", choices=("masks", "rgb-segmented", "rgb-mvs"),
        default="rgb-segmented",
        help=("rgb-segmented: RGB→foreground без STL-mask; "
              "masks: идеальный baseline; rgb-mvs: экспериментальный stereo"),
    )
    args = ap.parse_args(argv)

    stl_path = Path(args.stl)
    if not stl_path.exists():
        ap.error(f"нет файла: {stl_path}")

    mesh, recon, est, gt, readings = simulate_stl(
        stl_path, use_noise=not args.no_noise, seed=args.seed,
        cameras=config.CAMERA_CONFIGS[args.camera_config],
        high_quality=args.high_quality,
        refinement=args.refinement,
        camera_fusion=args.camera_fusion,
        pose=pose_by_name(args.pose),
        camera_input=args.camera_input,
    )
    print_report(stl_path, est, gt)
    if args.save_segmentation:
        save_segmentation_debug(readings, stl_path.stem)

    # Импорт визуализации откладываем, чтобы отчёт/пайплайн не требовал VTK-окна.
    import pyvista as pv

    from simcv import scene as scene_mod
    from simcv import viz

    if args.offscreen:
        OUT.mkdir(exist_ok=True)
        gif = OUT / f"{stl_path.stem}_scene.gif"
        sp = pv.Plotter(off_screen=True, window_size=(1000, 700),
                        title="Конвейер")
        sc = scene_mod.SimulationScene(
            sp, mesh, gt, est, cameras=config.CAMERA_CONFIGS[args.camera_config]
        )
        scene_mod.animate(sc, off_screen=True, gif_path=str(gif), n_frames=60)
        # реконструкция с нескольких ракурсов
        views = viz.save_reconstruction_views(
            recon, est, gt, str(OUT / f"{stl_path.stem}_recon"))
        print("\nСохранено:")
        print(f"  {gif}")
        for v in views:
            print(f"  {v}")
        return 0

    # Интерактив: окно реконструкции (не блокирующее) + анимация среды.
    if not args.no_recon_window:
        rp = pv.Plotter(window_size=(800, 650), title="Реконструкция объекта")
        viz.add_reconstruction(rp, recon, est, gt)
        rp.show(interactive_update=True, auto_close=False)

    sp = pv.Plotter(window_size=(1100, 750), title="Конвейер — участок распознавания")
    sc = scene_mod.SimulationScene(
        sp, mesh, gt, est, cameras=config.CAMERA_CONFIGS[args.camera_config]
    )
    print("\nЗапускаю анимацию конвейера (~3 с). После проезда закройте окна PyVista, "
          "чтобы завершить программу.", flush=True)
    scene_mod.animate(sc, off_screen=False)
    sp.show()  # финальный блокирующий показ среды
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
