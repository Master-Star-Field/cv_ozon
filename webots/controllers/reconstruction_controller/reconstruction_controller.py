"""Собрать измерения Webots и запустить реконструкцию без остановки ленты.

Webots отвечает за физику, движение ConveyorBelt, изображения Camera и лучи
Lidar. Контроллер преобразует фактические показания в структуры ``simcv`` и
запускает расчёт в отдельном потоке. Меш, идеальная маска, глубина камеры и
поза товара в рабочий алгоритм не передаются.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

from controller import Display, Supervisor
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simcv import config
from simcv.pipeline import infer_readings
from simcv.segmentation import BackgroundSegmenter
from simcv.webots_adapter import (
    ProfileAccumulator,
    bgra_to_rgb,
    profile_from_lidar_pose,
    rgb_reading_from_webots_pose,
)


CAMERA_PERIOD_MS = 10
PROFILE_PERIOD_MS = 1
BACKGROUND_FRAME_COUNT = 10
BACKGROUND_PROFILE_COUNT = 50
MIN_PROFILE_SAMPLES = 8
END_EMPTY_PROFILES = 20
MAX_BUFFERED_CAMERA_SETS = 50
LASER_DISPLAY_PERIOD_MS = 20
WEBOTS_AUTO_REFINE_K_MARGIN = 0.10

TIMING_NAMES = {
    "reconstruct": "грубая реконструкция",
    "estimate": "оценка габаритов",
    "refine": "уточнение",
    "reestimate": "повторная оценка",
}

CAMERA_PROTO_DEFS = (
    "CAM_LEFT",
    "CAM_RIGHT",
    "CAM_TOP",
    "CAM_FRONT_LEFT_45",
    "CAM_FRONT_RIGHT_45",
)


def _save_debug(folder: Path, silhouettes, heightmap, recon, result) -> None:
    """Сохранить входы и результат без обращений к API Webots."""
    folder.mkdir(parents=True, exist_ok=True)
    for reading in silhouettes:
        overlay = reading.source_rgb.astype(np.float32).copy()
        overlay[reading.mask] = (
            0.55 * overlay[reading.mask]
            + 0.45 * np.array([235.0, 45.0, 45.0])
        )
        cv2.imwrite(
            str(folder / f"{reading.name}_rgb.png"),
            cv2.cvtColor(reading.source_rgb, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(folder / f"{reading.name}_mask.png"),
            reading.mask.astype(np.uint8) * 255,
        )
        cv2.imwrite(
            str(folder / f"{reading.name}_overlay.png"),
            cv2.cvtColor(
                np.clip(overlay, 0, 255).astype(np.uint8),
                cv2.COLOR_RGB2BGR,
            ),
        )
    np.savez_compressed(
        folder / "measurement_and_reconstruction.npz",
        height=heightmap.height,
        x_coords=heightmap.x_coords,
        y_coords=heightmap.y_coords,
        surface_points=recon.surface_points,
        surface_faces=recon.surface_faces,
        category=result.decision.category,
        aabb_dims=result.aabb_dims,
        obb_dims=result.obb_dims,
    )


def _inference_job(segmenter, current, backgrounds, heightmap):
    """Выполнить вычислительный тракт в рабочем потоке."""
    started = perf_counter()
    segmentation_started = perf_counter()
    silhouettes = [
        segmenter.segment(frame, background, heightmap)
        for frame, background in zip(current, backgrounds)
    ]
    timings = {"сегментация": perf_counter() - segmentation_started}
    recon, result = infer_readings(
        silhouettes + [heightmap],
        refinement="auto",
        # Меняется только условие запуска уже существующего уточнения. Поле,
        # шаг сетки и правила классификации остаются общими для всех трактов.
        auto_refine_k_margin=WEBOTS_AUTO_REFINE_K_MARGIN,
        timings=timings,
    )
    timings["всего"] = perf_counter() - started
    return silhouettes, heightmap, recon, result, timings


class ReconstructionController:
    def __init__(self) -> None:
        self.robot = Supervisor()
        self.time_step = int(self.robot.getBasicTimeStep())
        self.rig_node = self.robot.getSelf()

        self.cameras = [self.robot.getDevice(cfg.name) for cfg in config.CAMERAS]
        self.profiler = self.robot.getDevice("laser_profile")
        self.laser_display = self.robot.getDevice("laser_display")
        self.result_display = self.robot.getDevice("result_display")
        self.camera_nodes = [
            self._node_in_rig(name) for name in CAMERA_PROTO_DEFS
        ]
        self.profiler_node = self._node_in_rig("LASER_PROFILE")
        for camera in self.cameras:
            camera.enable(CAMERA_PERIOD_MS)
        self.profiler.enable(PROFILE_PERIOD_MS)

        # Транслирует итоговую категорию лоткам-отсекателям в непрерывном
        # режиме сортировки; для одно-товарных миров реконструкции устройство
        # присутствует (см. SensorRig.proto), но никто его не слушает.
        self.emitter = self.robot.getDevice("category_emitter")
        self.continuous = os.environ.get("SIMCV_WEBOTS_CONTINUOUS", "0") == "1"

        conveyor = self.robot.getFromDef("CONVEYOR")
        if conveyor is None:
            raise RuntimeError("В мире отсутствует DEF CONVEYOR")
        self.conveyor_speed_mm_s = (
            1000.0 * conveyor.getField("speed").getSFFloat()
        )
        conveyor_size = conveyor.getField("size").getSFVec3f()
        self.belt_width_mm = 1000.0 * float(conveyor_size[1])

        self.segmenter = BackgroundSegmenter(
            color_threshold=config.RECON.segmentation_color_threshold,
            soft_width=config.RECON.segmentation_soft_width,
            roi_margin_px=config.RECON.segmentation_roi_margin_px,
        )
        self.accumulator = ProfileAccumulator(
            belt_z_mm=0.0,
            object_threshold_mm=1.5,
            x_step_mm=(
                self.conveyor_speed_mm_s * PROFILE_PERIOD_MS / 1000.0
            ),
            y_step_mm=0.2,
            y_min_mm=-0.5 * self.belt_width_mm,
            y_max_mm=0.5 * self.belt_width_mm,
            uncertainty_mm=0.15,
        )

        self.background_frames: list[list[np.ndarray]] = []
        self.background_rgb: list[np.ndarray] | None = None
        self.empty_profile_z: list[np.ndarray] = []
        self.lidar_zero_z: np.ndarray | None = None
        self.frames = deque(maxlen=MAX_BUFFERED_CAMERA_SETS)
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.future: Future | None = None
        self.debug_future: Future | None = None
        self.reconstruction_plotter = None
        self.show_reconstruction_window = (
            os.environ.get("SIMCV_WEBOTS_RECON_WINDOW", "1") != "0"
        )
        self.output: Path | None = None
        self.inference_started_wall: float | None = None
        self.inference_started_sim: float | None = None
        self.scanning = False
        self.completed = False
        self.empty_profiles = 0
        self.first_profile_t: float | None = None
        self.last_profile_t: float | None = None
        self.step_index = 0
        self._draw_result("ОЖИДАНИЕ", ["Калибровка пустой ленты"])

    def _node_in_rig(self, def_name: str):
        """Найти датчик в PROTO или в раскрытом калибровочном мире."""
        node = self.rig_node.getFromProtoDef(def_name)
        if node is None:
            node = self.robot.getFromDef(def_name)
        if node is None:
            raise RuntimeError(f"В SensorRig не найден DEF {def_name}")
        return node

    def _pose_in_rig(self, node) -> tuple[np.ndarray, np.ndarray]:
        pose = np.asarray(node.getPose(self.rig_node), dtype=float).reshape(4, 4)
        return pose[:3, 3], pose[:3, :3]

    @property
    def encoder_mm(self) -> float:
        """Идеальный энкодер штатной ленты с постоянной скоростью."""
        return self.conveyor_speed_mm_s * self.robot.getTime()

    def _camera_images(self) -> list[np.ndarray]:
        return [
            bgra_to_rgb(camera.getImage(), camera.getWidth(), camera.getHeight())
            for camera in self.cameras
        ]

    def _raw_lidar_points(self) -> np.ndarray:
        ranges = np.asarray(self.profiler.getRangeImage(), dtype=np.float32)
        position, orientation = self._pose_in_rig(self.profiler_node)
        return profile_from_lidar_pose(
            ranges,
            horizontal_fov=self.profiler.getFov(),
            position_m=position,
            orientation=orientation,
        )

    def _read_profile(self) -> tuple[np.ndarray, np.ndarray]:
        points = self._raw_lidar_points()
        y_mm = points[:, 1].copy()
        z_mm = points[:, 2].copy()
        if self.lidar_zero_z is not None:
            z_mm -= self.lidar_zero_z
        valid = (
            np.isfinite(y_mm) & np.isfinite(z_mm)
            & (y_mm >= self.accumulator.y_min_mm)
            & (y_mm <= self.accumulator.y_max_mm)
        )
        y_mm[~valid] = np.nan
        z_mm[~valid] = np.nan
        return y_mm, z_mm

    def _capture_background(self, images: list[np.ndarray]) -> None:
        if self.lidar_zero_z is None:
            points = self._raw_lidar_points()
            self.empty_profile_z.append(points[:, 2].copy())
            if len(self.empty_profile_z) >= BACKGROUND_PROFILE_COUNT:
                self.lidar_zero_z = np.nanmedian(
                    np.stack(self.empty_profile_z), axis=0,
                )
                print("[webots] Профиль пустой ленты сохранён.")

        if self.background_rgb is None and images:
            self.background_frames.append([image.copy() for image in images])
            if len(self.background_frames) >= BACKGROUND_FRAME_COUNT:
                self.background_rgb = [
                    np.median(
                        np.stack([frames[index] for frames in self.background_frames]),
                        axis=0,
                    ).astype(np.uint8)
                    for index in range(len(self.cameras))
                ]
                print("[webots] RGB-эталон пустой ленты сохранён.")

    @staticmethod
    def _show_rgb(display, rgb: np.ndarray) -> None:
        width, height = display.getWidth(), display.getHeight()
        image = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        image = np.ascontiguousarray(image, dtype=np.uint8)
        handle = display.imageNew(image.tobytes(), Display.RGB, width, height)
        display.imagePaste(handle, 0, 0, False)
        display.imageDelete(handle)

    def _show_laser_profile(self, y_mm: np.ndarray, z_mm: np.ndarray) -> None:
        width, height = self.laser_display.getWidth(), self.laser_display.getHeight()
        image = np.full((height, width, 3), 255, dtype=np.uint8)
        valid = self.accumulator.object_mask(y_mm, z_mm)
        if np.any(valid):
            u = np.rint(
                (y_mm[valid] - self.accumulator.y_min_mm)
                / (self.accumulator.y_max_mm - self.accumulator.y_min_mm)
                * (width - 1)
            ).astype(np.int32)
            z_max = max(550.0, float(np.nanmax(z_mm[valid])) + 10.0)
            v = np.rint((1.0 - z_mm[valid] / z_max) * (height - 1)).astype(np.int32)
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            image[v[inside], u[inside]] = (230, 35, 35)
        cv2.putText(
            image, "ПРОФИЛЬ ТОВАРА", (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (20, 20, 20), 1, cv2.LINE_AA,
        )
        self._show_rgb(self.laser_display, image)

    def _draw_result(self, title: str, lines: list[str]) -> None:
        display = self.result_display
        display.setColor(0xFFFFFF)
        display.fillRectangle(0, 0, display.getWidth(), display.getHeight())
        display.setColor(0x202020)
        display.setFont("Arial", 18, True)
        display.drawText(title, 12, 10)
        display.setFont("Arial", 13, False)
        for index, line in enumerate(lines):
            display.drawText(line, 12, 42 + 23 * index)

    def _open_reconstruction_window(self, recon, result) -> None:
        """Открыть неблокирующее окно восстановленной поверхности."""
        if not self.show_reconstruction_window:
            return
        try:
            import pyvista as pv
            from simcv import viz

            plotter = pv.Plotter(
                window_size=(900, 700), title="Реконструкция объекта"
            )
            viz.add_reconstruction(plotter, recon, result, gt=None)
            plotter.show(interactive_update=True, auto_close=False)
            self.reconstruction_plotter = plotter
        except Exception:
            print("[webots] Не удалось открыть окно реконструкции:")
            traceback.print_exc()

    def _update_reconstruction_window(self) -> None:
        """Обслужить события PyVista, не блокируя шаги Webots."""
        if self.reconstruction_plotter is None:
            return
        try:
            self.reconstruction_plotter.update()
        except Exception:
            try:
                self.reconstruction_plotter.close()
            finally:
                self.reconstruction_plotter = None

    def _rgb_readings(
        self,
        images: list[np.ndarray],
        exposure_encoder_mm: float,
        reference_encoder_mm: float,
    ):
        shift = exposure_encoder_mm - reference_encoder_mm
        readings = []
        for image, cfg, camera, node in zip(
            images, config.CAMERAS, self.cameras, self.camera_nodes
        ):
            position, orientation = self._pose_in_rig(node)
            readings.append(rgb_reading_from_webots_pose(
                image,
                name=cfg.name,
                horizontal_fov=camera.getFov(),
                position_m=position,
                orientation=orientation,
                object_shift_mm=shift,
            ))
        return readings

    def _finish_scan(self) -> None:
        if not self.frames or self.background_rgb is None:
            raise RuntimeError("Нет синхронного набора кадров камер")
        assert self.first_profile_t is not None and self.last_profile_t is not None
        reference_t = 0.5 * (self.first_profile_t + self.last_profile_t)
        frame_t, frame_encoder, images = min(
            self.frames, key=lambda item: abs(item[0] - reference_t)
        )
        reference_encoder = self.conveyor_speed_mm_s * reference_t
        heightmap = self.accumulator.finalize(reference_encoder)
        current = self._rgb_readings(images, frame_encoder, reference_encoder)
        backgrounds = self._rgb_readings(
            self.background_rgb, frame_encoder, reference_encoder,
        )
        self.output = ROOT / "out" / "webots" / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        self.inference_started_wall = perf_counter()
        self.inference_started_sim = self.robot.getTime()
        self.future = self.executor.submit(
            _inference_job,
            self.segmenter,
            current,
            backgrounds,
            heightmap,
        )
        self._draw_result("РАСЧЁТ", ["Лента продолжает движение"])
        print(
            "[webots] Асинхронный расчёт запущен: "
            f"кадр={frame_t:.3f} с, профилей={len(self.accumulator.profiles)}"
        )

    def _poll_inference(self) -> None:
        if self.future is None or not self.future.done() or self.completed:
            return
        self.completed = True
        try:
            silhouettes, heightmap, recon, result, timings = self.future.result()
        except Exception:
            traceback.print_exc()
            self._draw_result("ОШИБКА", ["Подробности в консоли Webots"])
            # Раньше здесь был return без сброса состояния: в непрерывном
            # режиме это навсегда останавливало конвейер (future/completed
            # никогда не сбрасывались, следующий товар не сканировался
            # вообще), а лотки ждали трансляцию класса, которая никогда не
            # приходила. Теперь при сбое реконструкции шлём безопасный
            # запасной класс C (реши в пользу отбраковки, а не пропуска) и
            # сбрасываем состояние как при успехе — конвейер и очереди
            # лотков остаются в порядке для следующего товара.
            if self.emitter is not None:
                self.emitter.send("C")
            if self.continuous:
                self._reset_for_next_item()
            return

        wall = perf_counter() - float(self.inference_started_wall)
        simulation = self.robot.getTime() - float(self.inference_started_sim)
        travel = self.conveyor_speed_mm_s * wall
        dims = result.decision.dims_sorted
        self._draw_result("ГОТОВО", [
            f"Категория: {result.decision.category}",
            f"Габариты: {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} мм",
            f"Задержка: {wall:.3f} с",
            f"Путь за расчёт: {travel:.0f} мм",
        ])
        print("\n=== РЕКОНСТРУКЦИЯ ПО ДАТЧИКАМ WEBOTS ===")
        print(result.summary())
        print(
            f"Задержка={wall:.3f} с, модельное время={simulation:.3f} с, "
            f"физический путь при расчёте={travel:.0f} мм"
        )
        print("Время по этапам: " + ", ".join(
            f"{TIMING_NAMES.get(name, name)}={value:.3f} с"
            for name, value in timings.items()
        ))
        self._open_reconstruction_window(recon, result)
        assert self.output is not None
        self.output.mkdir(parents=True, exist_ok=True)
        self.robot.exportImage(str(self.output / "scene_view.png"), 100)
        self.debug_future = self.executor.submit(
            _save_debug, self.output, silhouettes, heightmap, recon, result,
        )
        print(f"Диагностика: {self.output}")

        if self.emitter is not None:
            self.emitter.send(result.decision.category)

        if self.continuous:
            self._reset_for_next_item()

    def _reset_for_next_item(self) -> None:
        self.future = None
        self.completed = False
        self.scanning = False
        self.empty_profiles = 0
        self.first_profile_t = None
        self.last_profile_t = None
        self.frames.clear()
        self.accumulator.clear()
        self._draw_result("ОЖИДАНИЕ", ["Ожидание следующего товара"])
        print("[webots] Готов к следующему товару (непрерывный режим).")

    def run(self) -> None:
        print(
            "[webots] Штатный ConveyorBelt движется непрерывно; "
            "алгоритм получает только Camera и Lidar."
        )
        while self.robot.step(self.time_step) != -1:
            self.step_index += 1
            if self.step_index % 20 == 0:
                self._update_reconstruction_window()
            now = self.robot.getTime()
            images = None
            if self.step_index % CAMERA_PERIOD_MS == 0:
                images = self._camera_images()

            calibrated = (
                self.background_rgb is not None and self.lidar_zero_z is not None
            )
            if not calibrated:
                self._capture_background(images or [])
                continue

            if images is not None and not self.completed:
                self.frames.append((now, self.encoder_mm, images))

            if self.future is not None:
                self._poll_inference()
                continue

            y_mm, z_mm = self._read_profile()
            if self.step_index % LASER_DISPLAY_PERIOD_MS == 0:
                self._show_laser_profile(y_mm, z_mm)
            count = int(np.count_nonzero(self.accumulator.object_mask(y_mm, z_mm)))
            if count >= MIN_PROFILE_SAMPLES:
                self.accumulator.add(self.encoder_mm, y_mm, z_mm)
                self.empty_profiles = 0
                self.last_profile_t = now
                if not self.scanning:
                    self.scanning = True
                    self.first_profile_t = now
                    print(f"[webots] Лазер начал сканирование: t={now:.3f} с")
            elif self.scanning:
                self.empty_profiles += 1
                if self.empty_profiles >= END_EMPTY_PROFILES:
                    print(f"[webots] Лазер завершил сканирование: t={now:.3f} с")
                    try:
                        self._finish_scan()
                    except Exception:
                        traceback.print_exc()
                        self.completed = True
                        self._draw_result("ОШИБКА", ["Не удалось завершить сканирование"])


if __name__ == "__main__":
    ReconstructionController().run()
