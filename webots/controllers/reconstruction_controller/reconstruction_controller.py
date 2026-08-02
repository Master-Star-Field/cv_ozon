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
import json
import math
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

from simcv import config, estimate, tray_protocol
from simcv.pipeline import heightmap_size_decision, infer_readings
from simcv.segmentation import BackgroundSegmenter
from simcv.webots_adapter import (
    ProfileAccumulator,
    bgra_to_rgb,
    profile_from_lidar_pose,
    rgb_reading_from_webots_pose,
)


# Подобраны эмпирически на живых прогонах в Webots, формальным расчётом не
# выведены — при пересмотре сверяться с реальным поведением, а не с формулой.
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
    "size_gate": "проверка габаритов",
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
        top_view_K=result.top_view_K,
        top_view_round=result.top_view_round,
    )


def _inference_job(segmenter, current, backgrounds, heightmap):
    """Выполнить вычислительный тракт в рабочем потоке."""
    started = perf_counter()
    _, _, size_decision = heightmap_size_decision(heightmap)
    if not size_decision.fits_size:
        timings = {"сегментация": 0.0}
        recon, result = infer_readings(
            [heightmap],
            refinement="off",
            timings=timings,
        )
        timings["всего"] = perf_counter() - started
        return [], heightmap, recon, result, timings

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
        self.top_roundness_display = self.robot.getDevice(
            "top_roundness_display"
        )
        self.size_measurement_display = self.robot.getDevice(
            "size_measurement_display"
        )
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
        self.continuous = (
            self.robot.getCustomData().strip().lower() == "continuous"
        ) or (
            os.environ.get("SIMCV_WEBOTS_CONTINUOUS", "0") == "1"
        )

        conveyor = self.robot.getFromDef("CONVEYOR")
        conveyor_system = None
        if conveyor is None:
            conveyor_system = self.robot.getFromDef("CONVEYOR_SYSTEM")
            conveyor = conveyor_system
        if conveyor is None:
            raise RuntimeError(
                "В мире отсутствует DEF CONVEYOR или DEF CONVEYOR_SYSTEM"
            )
        self.conveyor_node = conveyor

        metadata = {}
        custom_data_field = conveyor.getField("customData")
        if custom_data_field is not None:
            try:
                decoded = json.loads(custom_data_field.getSFString() or "{}")
                if isinstance(decoded, dict):
                    metadata = decoded
            except (json.JSONDecodeError, TypeError):
                pass

        speed_field = conveyor.getField("speed")
        if speed_field is not None:
            speed_m_s = float(speed_field.getSFFloat())
        elif "speed_m_s" in metadata:
            speed_m_s = float(metadata["speed_m_s"])
        else:
            raise RuntimeError(
                "Скорость ленты не задана в speed или customData.speed_m_s"
            )
        self.conveyor_speed_mm_s = 1000.0 * speed_m_s

        direction_field = conveyor.getField("transportDirection")
        if direction_field is not None:
            try:
                self.transport_direction = float(direction_field.getSFString())
            except (AttributeError, TypeError, ValueError):
                self.transport_direction = float(direction_field.getSFFloat())
        else:
            self.transport_direction = float(
                metadata.get("transport_direction", 1.0)
            )

        if conveyor_system is None:
            conveyor_size = conveyor.getField("size").getSFVec3f()
            belt_width_m = float(conveyor_size[1])
        elif "belt_width_m" in metadata:
            belt_width_m = float(metadata["belt_width_m"])
        else:
            raise RuntimeError(
                "Ширина ленты не задана в customData.belt_width_m"
            )
        self.belt_width_mm = 1000.0 * belt_width_m

        self.segmenter = BackgroundSegmenter(
            color_threshold=config.RECON.segmentation_color_threshold,
            soft_width=config.RECON.segmentation_soft_width,
            roi_margin_px=config.RECON.segmentation_roi_margin_px,
            min_component_px=config.RECON.segmentation_min_component_px,
            require_laser_component_support=(
                config.RECON.segmentation_require_laser_component_support
            ),
            component_support_margin_px=(
                config.RECON.segmentation_component_support_margin_px
            ),
            min_laser_support_px=(
                config.RECON.segmentation_min_laser_support_px
            ),
        )
        self.accumulator = ProfileAccumulator(
            belt_z_mm=0.0,
            object_threshold_mm=config.LASER.object_threshold_mm,
            x_step_mm=(
                self.conveyor_speed_mm_s * PROFILE_PERIOD_MS / 1000.0
            ),
            y_step_mm=config.LASER.x_resolution,
            y_min_mm=-0.5 * self.belt_width_mm,
            y_max_mm=0.5 * self.belt_width_mm,
            uncertainty_mm=config.LASER.height_noise_std,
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
        self.scan_event: dict[str, object] | None = None
        self.scan_sequence = 0
        self.active_scan_id: str | None = None
        self.active_product_id: str | None = None
        self.active_product_yaw: float | None = None
        self.step_index = 0
        self._draw_result("ОЖИДАНИЕ", ["Калибровка пустой ленты"])
        self._draw_diagnostic_message(
            self.top_roundness_display,
            "TOP VIEW ROUNDNESS",
            "Waiting for an object",
        )
        self._draw_diagnostic_message(
            self.size_measurement_display,
            "PROFILER DIMENSIONS",
            "Waiting for a laser profile",
        )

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

    @staticmethod
    def _tracking_id(node) -> str:
        """Стабильный в пределах запуска Webots идентификатор товара."""
        name_field = node.getField("name")
        name = (
            name_field.getSFString().strip()
            if name_field is not None else node.getTypeName()
        )
        return f"{name or 'product'}#{int(node.getId())}"

    def _associate_product_with_scan(self) -> None:
        """Связать лазерный проход с ближайшим физическим товаром.

        Это симуляционный эквивалент внешнего tracker ID. Поза используется
        только для идентификации и преобразования системы координат контура;
        в RGB/лазерную реконструкцию, классификацию и оценку размеров она не
        передаётся. В реальной линии эти два поля должен выдавать трекер.
        """
        self.scan_sequence += 1
        self.active_scan_id = str(self.scan_sequence)
        self.active_product_id = None
        self.active_product_yaw = None

        profiler_pose = np.asarray(
            self.profiler_node.getPose(self.conveyor_node), dtype=float,
        ).reshape(4, 4)
        laser_xy = profiler_pose[:2, 3]
        children = self.robot.getRoot().getField("children")
        candidates = []
        for index in range(children.getCount()):
            node = children.getMFNode(index)
            if node is None or node.getTypeName() != "Product":
                continue
            pose = np.asarray(
                node.getPose(self.conveyor_node), dtype=float,
            ).reshape(4, 4)
            # Ближайший к фактической плоскости профилометра товар. Никакой
            # FIFO и никакой зависимости от порядка узлов мира.
            distance2 = float(np.sum((pose[:2, 3] - laser_xy) ** 2))
            candidates.append((distance2, int(node.getId()), node, pose))
        if not candidates:
            print(
                f"[webots] scan_id={self.active_scan_id}: "
                "tracker не нашёл Product; команда лоткам будет отвергнута"
            )
            return

        _, _, node, pose = min(candidates, key=lambda item: (item[0], item[1]))
        self.active_product_id = self._tracking_id(node)
        self.active_product_yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
        print(
            f"[webots] scan_id={self.active_scan_id}, "
            f"product_id={self.active_product_id}"
        )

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

    @staticmethod
    def _draw_diagnostic_message(display, title: str, message: str) -> None:
        """Показать нейтральную заставку диагностического overlay.

        Текст внутри OpenCV-изображений оставлен в ASCII: встроенный
        FONT_HERSHEY_SIMPLEX не содержит кириллицу.
        """
        image = np.full(
            (display.getHeight(), display.getWidth(), 3), 248, dtype=np.uint8
        )
        cv2.putText(
            image, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (25, 25, 25), 2, cv2.LINE_AA,
        )
        cv2.putText(
            image, message, (20, 82), cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (80, 80, 80), 1, cv2.LINE_AA,
        )
        ReconstructionController._show_rgb(display, image)

    def _show_top_roundness(
        self, silhouettes, result,
    ) -> None:
        """Показать кадр сверху, маску, контур и решение круглости."""
        reading = next(
            (
                item for item in silhouettes
                if item.name == config.TOP_VIEW.camera_name
            ),
            None,
        )
        if reading is None or reading.source_rgb is None:
            self._draw_diagnostic_message(
                self.top_roundness_display,
                "TOP VIEW ROUNDNESS",
                (
                    "Skipped: category C from size grid"
                    if result.decision.category == "C"
                    else "Top camera mask is unavailable"
                ),
            )
            return

        image = reading.source_rgb.copy()
        mask = reading.mask.astype(bool)
        overlay = image.astype(np.float32)
        overlay[mask] = (
            0.68 * overlay[mask]
            + 0.32 * np.array([235.0, 55.0, 45.0], dtype=np.float32)
        )
        image = np.clip(overlay, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(
            reading.mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        contour_color = (
            (35, 210, 70) if result.top_view_round else (255, 185, 35)
        )
        cv2.drawContours(image, contours, -1, contour_color, 3)
        cv2.rectangle(image, (0, 0), (image.shape[1], 76), (248, 248, 248), -1)
        cv2.putText(
            image, "TOP VIEW ROUNDNESS", (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA,
        )
        status = "ROUND" if result.top_view_round else "NOT CONFIRMED"
        cv2.putText(
            image, f"K={result.top_view_K:.3f}  {status}", (14, 59),
            cv2.FONT_HERSHEY_SIMPLEX, 0.68, contour_color, 2, cv2.LINE_AA,
        )
        self._show_rgb(self.top_roundness_display, image)

    def _show_profiler_dimensions(self, heightmap, result) -> None:
        """Показать нативные отсчёты, контур и измеренные габариты."""
        measurement = estimate.measure_profiler_footprint(heightmap)
        display = self.size_measurement_display
        canvas = np.full(
            (display.getHeight(), display.getWidth(), 3), 248, dtype=np.uint8
        )
        occupancy = measurement.occupancy
        if not occupancy.size or not np.any(occupancy):
            self._draw_diagnostic_message(
                display, "PROFILER DIMENSIONS", "No measured object points"
            )
            return

        plot_left, plot_top = 20, 92
        plot_width = display.getWidth() - 40
        plot_height = display.getHeight() - plot_top - 20
        scale = min(
            plot_width / max(occupancy.shape[1], 1),
            plot_height / max(occupancy.shape[0], 1),
        )
        scaled_width = max(1, int(round(occupancy.shape[1] * scale)))
        scaled_height = max(1, int(round(occupancy.shape[0] * scale)))
        cell_image = np.full(
            (occupancy.shape[0], occupancy.shape[1], 3), 235, dtype=np.uint8
        )
        cell_image[occupancy.astype(bool)] = (55, 125, 215)
        resized = cv2.resize(
            cell_image, (scaled_width, scaled_height),
            interpolation=cv2.INTER_NEAREST,
        )
        x0 = plot_left + (plot_width - scaled_width) // 2
        y0 = plot_top + (plot_height - scaled_height) // 2
        canvas[y0:y0 + scaled_height, x0:x0 + scaled_width] = resized

        contours, _ = cv2.findContours(
            occupancy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        scaled_contours = [
            np.rint(contour.astype(float) * scale + np.array([x0, y0]))
            .astype(np.int32)
            for contour in contours
        ]
        cv2.drawContours(canvas, scaled_contours, -1, (15, 70, 145), 2)
        if len(measurement.rectangle_world) == 4:
            x_span = max(float(np.ptp(heightmap.x_coords)), 1e-9)
            y_span = max(float(np.ptp(heightmap.y_coords)), 1e-9)
            rectangle_cells = np.column_stack((
                (
                    measurement.rectangle_world[:, 0]
                    - float(heightmap.x_coords[0])
                ) / x_span * max(occupancy.shape[1] - 1, 1),
                (
                    measurement.rectangle_world[:, 1]
                    - float(heightmap.y_coords[0])
                ) / y_span * max(occupancy.shape[0] - 1, 1),
            ))
            rectangle = np.rint(
                rectangle_cells * scale + np.array([x0, y0])
            ).astype(np.int32)
            cv2.polylines(
                canvas, [rectangle], True, (25, 190, 65), 3, cv2.LINE_AA
            )

        width, length, height = measurement.dims
        cv2.putText(
            canvas, "PROFILER DIMENSIONS", (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82, (20, 20, 20), 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            (
                f"XY={width:.1f} x {length:.1f} mm   H={height:.1f} mm   "
                f"sampling={self.accumulator.x_step_mm:g} x "
                f"{self.accumulator.y_step_mm:g} mm"
            ),
            (20, 64), cv2.FONT_HERSHEY_SIMPLEX,
            0.56, (40, 40, 40), 1, cv2.LINE_AA,
        )
        category_color = (
            (205, 40, 35)
            if result.decision.category == "C" else (25, 145, 55)
        )
        cv2.putText(
            canvas, f"CATEGORY {result.decision.category}", (470, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.64, category_color, 2, cv2.LINE_AA,
        )
        self._show_rgb(display, canvas)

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
        # Геометрия CV и время берутся только из показаний профилометра и
        # энкодера. Supervisor-поза ниже служит лишь симуляционным аналогом
        # внешнего трекера: задаёт product_id и переводит уже измеренный
        # контур в product_local. В реконструкцию, размеры и класс она не
        # передаётся; меш товара рабочий тракт также не читает.
        # length_mm/width_mm — одна и та же пара из повёрнутого
        # прямоугольника минимальной площади (тот же вызов, что уже
        # используется для оверлея size_measurement_display в
        # _show_profiler_dimensions) — согласованная пара сторон нужна
        # геометрическому MPC лотка (simcv.tray_planner) как 2D-контур
        # товара, а не только для картинки.
        footprint = estimate.measure_profiler_footprint(heightmap)
        width_mm, length_mm = float(footprint.dims[0]), float(footprint.dims[1])
        profiler_pose = np.asarray(
            self.profiler_node.getPose(self.conveyor_node), dtype=float
        ).reshape(4, 4)
        if self.active_scan_id is None:
            # Защита для прямого вызова _finish_scan в тестовом/старом мире.
            self._associate_product_with_scan()
        product_yaw = (
            float(self.active_product_yaw)
            if self.active_product_yaw is not None else 0.0
        )
        rig_pose = np.asarray(
            self.rig_node.getPose(self.conveyor_node), dtype=float,
        ).reshape(4, 4)
        rig_yaw = math.atan2(float(rig_pose[1, 0]), float(rig_pose[0, 0]))
        contour_local_m = tray_protocol.contour_to_product_local(
            np.asarray(footprint.contour_local_mm, dtype=float) * 0.001,
            sensor_yaw_world=rig_yaw,
            product_yaw_world=product_yaw,
        )
        self.scan_event = {
            "scan_id": self.active_scan_id,
            "product_id": self.active_product_id or "",
            "scan_started_s": float(self.first_profile_t),
            "scan_ended_s": float(self.last_profile_t),
            "length_mm": length_mm,
            "width_mm": width_mm,
            # Реальный контур (не только пара габаритов) — 2D-модель контакта
            # simcv.tray_planner (v2) использует его как ProductState.contour,
            # чтобы верно отследить поворот от эксцентричного контакта с
            # ковшом (docs/tray_activation_algorithm.md, раздел про v2).
            # Версия 2: единицы и frame заданы явно. Контур уже переведён из
            # локальных осей SensorRig в систему товара, поэтому лоток лишь
            # применяет текущую позу и не поворачивает его повторно.
            "contour_frame": tray_protocol.CONTOUR_FRAME_PRODUCT_LOCAL,
            "contour_m": contour_local_m.tolist(),
            "yaw_rad": product_yaw,
            "speed_mm_s": abs(float(self.conveyor_speed_mm_s)),
            "laser_x_m": float(profiler_pose[0, 3]),
            "direction": float(np.sign(self.transport_direction) or 1.0),
        }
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
        self._draw_diagnostic_message(
            self.top_roundness_display,
            "TOP VIEW ROUNDNESS",
            "Computing",
        )
        self._draw_diagnostic_message(
            self.size_measurement_display,
            "PROFILER DIMENSIONS",
            "Computing native laser contour",
        )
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
            self._emit_decision("C")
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
        self._show_top_roundness(silhouettes, result)
        self._show_profiler_dimensions(heightmap, result)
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

        self._emit_decision(result.decision.category)

        if self.continuous:
            self._reset_for_next_item()

    def _reset_for_next_item(self) -> None:
        self.future = None
        self.completed = False
        self.scanning = False
        self.empty_profiles = 0
        self.first_profile_t = None
        self.last_profile_t = None
        self.scan_event = None
        self.active_scan_id = None
        self.active_product_id = None
        self.active_product_yaw = None
        self.frames.clear()
        self.accumulator.clear()
        self._draw_result("ОЖИДАНИЕ", ["Ожидание следующего товара"])
        self._draw_diagnostic_message(
            self.top_roundness_display,
            "TOP VIEW ROUNDNESS",
            "Waiting for the next object",
        )
        self._draw_diagnostic_message(
            self.size_measurement_display,
            "PROFILER DIMENSIONS",
            "Waiting for the next object",
        )
        print("[webots] Готов к следующему товару (непрерывный режим).")

    def _emit_decision(self, category: str) -> None:
        """Передать класс и лазерную временную метку исполнительным лоткам."""
        if self.emitter is None:
            return
        if not self.continuous or self.scan_event is None:
            self.emitter.send(category)
            return
        event = {
            "type": tray_protocol.MESSAGE_TYPE,
            "version": tray_protocol.PROTOCOL_VERSION,
            "category": category,
            "decision_ready_s": float(self.robot.getTime()),
            **self.scan_event,
        }
        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        self.emitter.send(payload)
        print(
            "[webots] Команда лоткам: "
            f"класс={category}, длина={event['length_mm']:.1f} мм, "
            f"скан={event['scan_started_s']:.3f}–"
            f"{event['scan_ended_s']:.3f} с"
        )

    def run(self) -> None:
        print(
            "[webots] Движущаяся лента Webots работает непрерывно; "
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
                    self._associate_product_with_scan()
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
