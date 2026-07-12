#!/usr/bin/env python3
"""Симуляция-тестбенч: объект едет по конвейеру, датчики его измеряют,
пайплайн оценивает габариты и «круг в сечении» и сравнивает с эталоном из STL.

Открывает два окна:
  1) 3-D среда (конвейер + движущийся объект + камеры/лазер + оверлей метрик);
  2) 3-D реконструкция объекта из датчиков + таблица оценка/эталон.

Примеры:
    python run_simulation.py --stl "data/doc-1782987733/Stl/Цилиндр.stl"
    python run_simulation.py --stl ".../Тарелка.stl" --offscreen
    python run_simulation.py --stl ".../Мешок.stl" --no-noise
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config
from simcv import estimate as est_mod
from simcv import groundtruth, meshio, reconstruct
from simcv.sensors.base import WorldState, build_default_rig

OUT = Path(__file__).parent / "out"


def run_pipeline(stl_path: Path, use_noise=True, seed=0):
    """Полный сенсорный проход + эталон. Возвращает (recon, est, gt, readings)."""
    np.random.seed(seed)
    config.NOISE.enable = use_noise

    mesh = meshio.rest_on_conveyor(meshio.load_mesh(stl_path))
    # На сенсорном пути используем упрощённый меш (допуск ~1 см) — кратно быстрее.
    sensor_mesh = mesh
    if config.RECON.decimate_faces:
        sensor_mesh = meshio.decimate_mesh(mesh, config.RECON.decimate_faces)
    rig = build_default_rig(config.CAMERAS, config.LASER, config.NOISE)
    world = WorldState(mesh=sensor_mesh, t=0.0, speed=config.CONVEYOR_SPEED)
    readings = [s.capture(world) for s in rig]
    hm = next(r for r in readings if r.kind == "heightmap")

    # Габариты — быстро из карты высот; форма (мелкий воксель) нужна только если
    # объект проходит по габаритам (иначе категория уже C по приоритету).
    aabb = est_mod.dims_from_heightmap(hm)
    from simcv import classify
    size_ok, _ = classify.size_fits(aabb)
    voxel = config.RECON.voxel_mm if size_ok else config.RECON.voxel_coarse_mm

    recon = reconstruct.visual_hull(
        readings, voxel=voxel, margin=config.RECON.margin_mm
    )
    est = est_mod.estimate(recon, heightmap=hm, do_roundness=size_ok,
                           max_slices_per_axis=config.RECON.max_slices_per_axis)
    gt = groundtruth.analyze_mesh(meshio.load_mesh(stl_path))
    return mesh, recon, est, gt, readings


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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Симуляция-тестбенч CV-оценки (Трек 3)")
    ap.add_argument("--stl", required=True, help="путь к STL")
    ap.add_argument("--offscreen", action="store_true",
                    help="без GUI: сохранить GIF среды и PNG реконструкции в out/")
    ap.add_argument("--no-noise", action="store_true", help="отключить шум датчиков")
    ap.add_argument("--no-recon-window", action="store_true",
                    help="не открывать окно реконструкции")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    stl_path = Path(args.stl)
    if not stl_path.exists():
        ap.error(f"нет файла: {stl_path}")

    mesh, recon, est, gt, readings = run_pipeline(
        stl_path, use_noise=not args.no_noise, seed=args.seed
    )
    print_report(stl_path, est, gt)

    # Импорт визуализации откладываем, чтобы отчёт/пайплайн не требовал VTK-окна.
    import pyvista as pv

    from simcv import scene as scene_mod
    from simcv import viz

    if args.offscreen:
        OUT.mkdir(exist_ok=True)
        gif = OUT / f"{stl_path.stem}_scene.gif"
        sp = pv.Plotter(off_screen=True, window_size=(1000, 700),
                        title="Конвейер")
        sc = scene_mod.SimulationScene(sp, mesh, gt, est)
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
    sc = scene_mod.SimulationScene(sp, mesh, gt, est)
    scene_mod.animate(sc, off_screen=False)
    sp.show()  # финальный блокирующий показ среды
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
