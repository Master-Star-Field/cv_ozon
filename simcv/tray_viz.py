"""Диагностическая 2D-визуализация геометрического MPC лотков.

Показывает ровно то, чем оперирует ``simcv.tray_planner`` при выборе
траектории: безопасную зону принимающей дорожки, контур ковша в покое и на
текущем угле, товар и его накопленный + предсказанный путь. Не входит в
рабочий расчёт — как и pyvista-окно 3D-реконструкции (``simcv.viz``), это
только диагностика для человека.

В отличие от pyvista-окна реконструкции (новое окно на каждый товар — там
это не проблема, товаров штучно и окна дешёвые с точки зрения GL-контекста)
здесь одно matplotlib-окно переиспользуется на весь прогон.

Геометрия (безопасная зона, контур ковша в покое, границы осей) создаётся
**один раз** в ``__init__`` и переиспользуется; на каждый такт обновляются
только координаты подвижных артистов (``set_xy``/``set_data``), а не полный
``ax.clear()`` + пересоздание всех patch'ей. Это не только быстрее — эмпирически
``ax.clear()`` на каждый такт (10 Гц) вместе с backend'ом Cocoa
(``matplotlib`` по умолчанию на macOS — ``macosx``) приводил к сильным
подвисаниям окна: у ``macosx``-backend'а исторически ненадёжен
``flush_events()``, из-за чего перерисовки копятся быстрее, чем ОС успевает
их обработать. Явный выбор ``TkAgg`` (или ``Qt5Agg``, если Tk недоступен)
избегает этой проблемы.
"""
from __future__ import annotations

import os

import numpy as np

from . import tray_planner as tp

# Диагностика диагностики: если задана, draw() дополнительно сохраняет PNG
# каждого кадра в этот каталог (по счётчику) — временный инструмент для
# офлайн-разбора живого прогона без визуального доступа к самому окну.
_SNAPSHOT_DIR = os.environ.get("SIMCV_TRAY_VIZ_SNAPSHOT_DIR")


def _select_backend() -> None:
    """Выбрать надёжный интерактивный backend, если он ещё не выбран.

    ``macosx`` (backend по умолчанию на macOS) не годится для частых
    неблокирующих перерисовок — см. docstring модуля. Пробуем по порядку
    более надёжные варианты, оставляем то, что уже было выбрано, если ни
    один из них не доступен (не наша ответственность чинить окружение).
    """
    import matplotlib

    if matplotlib.get_backend().lower() not in ("macosx", ""):
        return
    for candidate in ("TkAgg", "Qt5Agg"):
        try:
            matplotlib.use(candidate)
            return
        except Exception:
            continue


def _polygon_patch(points: np.ndarray, **kwargs):
    from matplotlib.patches import Polygon

    return Polygon(np.asarray(points), closed=True, **kwargs)


class PlannerView:
    """Неблокирующее matplotlib-окно с 2D-картой планировщика одного лотка."""

    def __init__(self, node: tp.SortingNode, title: str = "Геометрический MPC лотка") -> None:
        _select_backend()
        import matplotlib.pyplot as plt

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(6.4, 6.4))
        try:
            self.fig.canvas.manager.set_window_title(title)
        except Exception:
            pass

        ax = self.ax
        self._trail_xy: list[tuple[float, float]] = []
        self._snapshot_i = 0
        if _SNAPSHOT_DIR:
            os.makedirs(_SNAPSHOT_DIR, exist_ok=True)

        half_w = 0.5 * node.belt_width_m
        near, far = node.target_y_range
        full_belt = np.array([
            [node.target_centerline_x - half_w, near],
            [node.target_centerline_x + half_w, near],
            [node.target_centerline_x + half_w, far],
            [node.target_centerline_x - half_w, far],
        ])
        ax.add_patch(_polygon_patch(full_belt, facecolor="0.93", edgecolor="0.6", zorder=0))
        ax.add_patch(_polygon_patch(
            node.safe_polygon, facecolor="#d7f2d7", edgecolor="#4caf50",
            alpha=0.6, zorder=1, label="безопасная зона",
        ))
        ax.axvline(node.target_centerline_x, color="#4caf50", ls="--", lw=1, zorder=1)

        # Ковш — не один выпуклый полигон, а список выпуклых секторов
        # (``SortingNode.tray_polygon_local`` — веер по углу от pivot,
        # аппроксимирующий вогнутый серп; см. docs/tray_activation_algorithm.md).
        # Каждый сегмент рисуется отдельным patch'ем; подпись — только на
        # первом, чтобы не плодить дубли в легенде.
        rest_angle, _ = node.angle_limits
        for i, seg in enumerate(tp.tray_polygon_at(node, rest_angle)):
            ax.add_patch(_polygon_patch(
                seg, facecolor="none", edgecolor="0.5", ls=":", lw=1.2, zorder=2,
                label="ковш (покой)" if i == 0 else None,
            ))

        # Подвижные артисты — создаются один раз, дальше только .set_xy()/.set_data().
        self._tray_patches = [
            _polygon_patch(
                seg, facecolor="#ffcc80", edgecolor="#e65100", alpha=0.7, zorder=3,
                label="ковш (сейчас)" if i == 0 else None,
            )
            for i, seg in enumerate(tp.tray_polygon_at(node, rest_angle))
        ]
        for patch in self._tray_patches:
            ax.add_patch(patch)
        self._product_patch = _polygon_patch(
            np.zeros((3, 2)), facecolor="#90caf9", edgecolor="#0d47a1",
            zorder=5, label="товар",
        )
        ax.add_patch(self._product_patch)
        (self._trail_line,) = ax.plot(
            [], [], color="#1565c0", lw=1.5, zorder=4, label="пройденный путь",
        )
        (self._forecast_line,) = ax.plot(
            [], [], color="#2e7d32", ls="--", lw=1.5, zorder=4, label="прогноз плана",
        )

        # Оси фиксируются один раз по геометрии узла — без autoscale на
        # каждый кадр: источник (main) далеко от цели, полный охват сразу.
        reach = max(
            (np.linalg.norm(seg, axis=1).max() for seg in node.tray_polygon_local if len(seg)),
            default=0.0,
        )
        source_dir = np.asarray(node.source_velocity, dtype=float)
        source_dir = source_dir / (np.linalg.norm(source_dir) + 1e-9)
        # Только для охвата осей (диагностика, не физика прогона) — берём
        # характерное расстояние, которое товар проходит за мягкий предел
        # rollout (tp.MAX_ROLLOUT_STEPS*tp.ROLLOUT_DT), а не бывший HORIZON_S
        # (константа горизонта, убранная в v2 — см. docs/tray_activation_algorithm.md).
        approach_time_s = tp.MAX_ROLLOUT_STEPS * tp.ROLLOUT_DT
        approach = node.tray_pivot - source_dir * max(approach_time_s * 1.5, 1.0)
        xs = [full_belt[:, 0].min(), full_belt[:, 0].max(),
              node.tray_pivot[0] - reach, node.tray_pivot[0] + reach, approach[0]]
        ys = [full_belt[:, 1].min(), full_belt[:, 1].max(),
              node.tray_pivot[1] - reach, node.tray_pivot[1] + reach, approach[1]]
        margin = 0.15
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(min(ys) - margin, max(ys) + margin)

        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
        self._title = ax.set_title("", fontsize=9)
        self.fig.tight_layout()
        self.fig.show()

    def reset_trail(self) -> None:
        """Начать новую ломаную пройденного пути — вызывать на новый товар."""
        self._trail_xy = []
        self._trail_line.set_data([], [])
        self._forecast_line.set_data([], [])

    def draw(
        self,
        node: tp.SortingNode,
        product: tp.ProductState,
        result: tp.PlanResult | None,
        tray_angle: float,
    ) -> None:
        """Обновить карту под текущее наблюдение (без пересоздания артистов).

        ``result`` — последний ``PlanResult`` (может быть ``None`` до
        первой попытки планирования, например пока состояние ``tracking``).
        ``tray_angle`` — фактический угол ковша (``hinge_sensor``), не
        обязательно совпадает с найденным планом (откат/ещё не доехал).
        """
        self._trail_xy.append(tuple(float(v) for v in product.center))
        trail = np.asarray(self._trail_xy)
        self._trail_line.set_data(trail[:, 0], trail[:, 1])

        for patch, seg in zip(self._tray_patches, tp.tray_polygon_at(node, tray_angle)):
            patch.set_xy(seg)
        self._product_patch.set_xy(tp.product_polygon(product))

        title_bits = [
            f"trigger_x={node.tray_pivot[0]:.3f}  "
            f"центр дорожки X={node.target_centerline_x:.3f}",
        ]
        if result is not None:
            params = result.params
            _, _, _, _, _, path = tp.rollout(
                node, product,
                np.array([params.t_start]), np.array([params.omega]),
                np.array([params.phi_end]), phi0=params.phi0,
                dt=tp.ROLLOUT_DT, return_path=True,
            )
            # Хвост прогноза может быть NaN (прогон завершился раньше
            # max_steps) — отбрасываем, иначе линия уходит в никуда.
            fx, fy = path[:, 0, 0], path[:, 0, 1]
            good = np.isfinite(fx) & np.isfinite(fy)
            self._forecast_line.set_data(fx[good], fy[good])
            status = "ok" if result.feasible else "НЕДОПУСТИМ (ковш в покое)"
            title_bits.append(
                f"взмах [{status}]: старт +{params.t_start:.2f}с  "
                f"ω={params.omega:.2f}рад/с  до {np.degrees(params.phi_end):.0f}°  "
                f"вынос={1000 * result.outside_distance_m:.1f} мм"
            )
        else:
            self._forecast_line.set_data([], [])

        self._title.set_text("\n".join(title_bits))
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        if _SNAPSHOT_DIR:
            path = os.path.join(_SNAPSHOT_DIR, f"frame_{self._snapshot_i:04d}.png")
            self.fig.savefig(path, dpi=110)
            self._snapshot_i += 1

    def close(self) -> None:
        import matplotlib.pyplot as plt

        plt.close(self.fig)
