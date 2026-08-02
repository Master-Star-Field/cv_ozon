"""Локальные модели динамики товара — сменные реализации одного шага F(q,u).

Планировщик (``simcv.tray_planner``) прогнозирует движение товара, но САМА
модель этого движения — отдельный вопрос, который решается не спором, а
измерением: какая модель лучше предсказывает то, что реально делает Webots.
Поэтому модели вынесены за общий интерфейс ``RolloutModel`` и сравниваются
стендом ``scripts/benchmarks/one_step_model_benchmark.py``, который НЕ знает
их внутреннего устройства.

Интерфейс намеренно узкий — один короткий шаг из полностью заданного
состояния:

.. code-block:: text

    (поза товара, угол ковша, скорость ковша, dt) -> новая поза товара

Одношаговость принципиальна. Длинный прогон смешивает ошибку модели с её же
накоплением, и по итогу нельзя сказать, где именно модель неправа. В MPC с
обратной связью модель и обязана быть точной только локально: каждый такт
прогноз выбрасывается и заменяется новым измерением.

Реализации
----------

``LegacyModel`` — то, что работает сейчас (baseline
``geometric_mpc_v3_baseline``): переключение скорости по попаданию центроида
на принимающую ленту + выталкивание из проникновения по MTV + поворот через
эмпирический коэффициент ``k_rot``.

Дальнейшие модели добавляются сюда же и меряются тем же стендом.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import tray_planner as tp
from .geometry import wrap_angle as _wrap_pi


@dataclass(frozen=True)
class Pose2D:
    """Поза товара в плоскости конвейера."""

    x: float
    y: float
    yaw: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw], dtype=float)

    @staticmethod
    def from_array(a) -> "Pose2D":
        a = np.asarray(a, dtype=float)
        return Pose2D(float(a[0]), float(a[1]), float(a[2]))


class RolloutModel:
    """Общий интерфейс локальной модели динамики.

    Реализация обязана быть ЧИСТОЙ функцией состояния: никакой памяти между
    вызовами. Иначе одношаговое сравнение перестаёт быть воспроизводимым.
    """

    name = "base"

    def step(
        self,
        node: tp.SortingNode,
        contour: np.ndarray,
        pose: Pose2D,
        tray_angle: float,
        tray_omega: float,
        dt: float,
        initial_twist: np.ndarray | None = None,
    ) -> Pose2D:
        """Один шаг: где окажется товар через ``dt`` секунд.

        ``contour`` — локальный контур товара (M,2), центроид в нуле.
        ``tray_angle`` — угол ковша В НАЧАЛЕ шага, ``tray_omega`` — его
        угловая скорость на этом шаге (ковш за шаг доворачивает на
        ``tray_omega * dt``).

        ``initial_twist`` — измеренная или перенесённая с предыдущего шага
        скорость ``(vx, vy, yaw_rate)``. Она обязательна для физически
        определённого движения в зазоре без опоры; модели, которым скорость
        не нужна, вправе её игнорировать.
        """
        raise NotImplementedError


class LegacyModel(RolloutModel):
    """Текущая модель baseline: centroid-switch + MTV + k_rot.

    Извлечена из тела ``tray_planner.rollout`` один в один, чтобы сравнение
    шло именно с тем, что реально исполняется, а не с его пересказом. Любое
    расхождение с ``rollout`` — ошибка извлечения, а не другая модель.
    """

    name = "legacy_mtv_krot"

    def step(
        self,
        node: tp.SortingNode,
        contour: np.ndarray,
        pose: Pose2D,
        tray_angle: float,
        tray_omega: float,
        dt: float,
        initial_twist: np.ndarray | None = None,
    ) -> Pose2D:
        center = np.array([[pose.x, pose.y]], dtype=float)
        yaw = np.array([pose.yaw], dtype=float)
        contour = np.asarray(contour, dtype=float)

        pivot = np.asarray(node.tray_pivot, dtype=float)
        source_v = np.asarray(node.source_velocity, dtype=float)
        target_v = np.asarray(node.target_velocity, dtype=float)
        segments = [np.asarray(s, dtype=float) for s in node.tray_polygon_local]

        # Контакт по всем сегментам ковша при угле начала шага.
        rect = tp._product_polygon(center, yaw, contour)
        angle = np.array([float(tray_angle)])
        tray_polys, masks = [], []
        for seg in segments:
            tray_polys.append(tp._rotate_polygon(seg, node.tray_pivot, angle))
            masks.append(np.array([True]))
        overlap, axis, proj = tp._sat_mtv_multi(rect, tray_polys, masks)
        colliding = overlap > 0
        if colliding.any():
            center, yaw = tp._contact_correction(
                center, yaw, rect, overlap, axis, proj, pivot, colliding, node.k_rot,
            )

        # Скорость ленты по попаданию ЦЕНТРОИДА в принимающую дорожку.
        on_target = tp._point_in_axis_rect(center, node.target_full_polygon)
        velocity = np.where(on_target[:, None], target_v, source_v)
        center = center + velocity * dt

        return Pose2D(float(center[0, 0]), float(center[0, 1]), float(yaw[0]))


def prediction_errors(pred: Pose2D, truth: Pose2D, start: Pose2D) -> dict:
    """Ошибки одношагового прогноза относительно ground truth.

    Все величины считаются по ПРИРАЩЕНИЮ от общего начального состояния —
    сравнивать абсолютные позы бессмысленно, они почти совпадают на коротком
    шаге и разница тонет в самой позе.

    ``e_dir`` (угол между предсказанным и фактическим смещением) и знаковые
    метрики важнее амплитудных: MPC с обратной связью прощает ошибку
    амплитуды в десятки процентов, но не прощает неверный знак реакции —
    он разворачивает управление в противоположную сторону.
    """
    d_pred = pred.as_array()[:2] - start.as_array()[:2]
    d_true = truth.as_array()[:2] - start.as_array()[:2]
    dyaw_pred = _wrap_pi(pred.yaw - start.yaw)
    dyaw_true = _wrap_pi(truth.yaw - start.yaw)

    n_pred = float(np.linalg.norm(d_pred))
    n_true = float(np.linalg.norm(d_true))
    if n_pred > 1e-9 and n_true > 1e-9:
        cos = float(np.clip(np.dot(d_pred, d_true) / (n_pred * n_true), -1.0, 1.0))
        e_dir = float(np.arccos(cos))
    else:
        e_dir = float("nan")

    return {
        "e_pos": float(np.linalg.norm(d_pred - d_true)),
        "e_yaw": float(abs(_wrap_pi(dyaw_pred - dyaw_true))),
        "e_dir": e_dir,
        "disp_pred": n_pred,
        "disp_true": n_true,
        # Знак поперечного смещения и поворота — то, на что реагирует MPC.
        "sign_ok_y": bool(np.sign(d_pred[1]) == np.sign(d_true[1])) if abs(d_true[1]) > 1e-6 else True,
        "sign_ok_yaw": bool(np.sign(dyaw_pred) == np.sign(dyaw_true)) if abs(dyaw_true) > 1e-6 else True,
    }


class ProjectedModel(RolloutModel):
    """Адаптер ``projected_kinematics.ProjectedKinematicModel`` под общий
    интерфейс — чтобы стенд сравнивал модели, ничего не зная про их устройство.

    Требует ``KinematicNode`` (полотна-полигоны), а не ``SortingNode``
    (осевые ``target_x``/``source_y``), поэтому узел передаётся при создании,
    а не берётся из аргумента ``node`` метода ``step``.
    """

    name = "projected_kinematic"

    def __init__(self, kinematic_node) -> None:
        from . import projected_kinematics as pk

        self._pk = pk
        self._node = kinematic_node
        self._impl = pk.ProjectedKinematicModel()

    def step(
        self,
        node,                      # игнорируется: геометрия задана при создании
        contour: np.ndarray,
        pose: Pose2D,
        tray_angle: float,
        tray_omega: float,
        dt: float,
        initial_twist: np.ndarray | None = None,
    ) -> Pose2D:
        out = self._impl.step(
            self._node, contour,
            self._pk.Pose2D(pose.x, pose.y, pose.yaw),
            tray_angle, tray_omega, dt,
            initial_twist=initial_twist,
        )
        return Pose2D(out.x, out.y, out.yaw)


MODELS: dict[str, RolloutModel] = {
    LegacyModel.name: LegacyModel(),
}
