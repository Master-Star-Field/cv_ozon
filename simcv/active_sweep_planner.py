"""Быстрый планировщик активного взмаха поворотного лотка.

В отличие от старого MPC модуль НЕ пытается моделировать движение товара
после контакта.

Он решает более узкую и надёжную задачу:

1. До контакта товар движется с известной скоростью исходной ленты.
2. Строится реальная acceleration-limited траектория лотка.
3. Для каждого положения лопатки точно вычисляется временной интервал,
   когда движущийся footprint товара пересечёт её.
4. Из всех возможных контактов выбирается тот, где скорость лопатки имеет
   максимальную компоненту в сторону целевой ветви.
5. Вычисляется момент запуска лотка.
6. После начала толчка физика делает реальное движение товара.
   Успех определяется живым трекером (``tray_controller._check_geometric_events``,
   уже общим с MPC-режимом) — этот модуль не дублирует критерий "весь
   footprint внутри target_safe", чтобы не завести второй источник истины.

Никаких k_rot, MTV, response_gain и предсказания "плуга" после контакта.

Два хода вместо одного: докрутка + бросок
------------------------------------------
Направление скорости кромки лопатки становится полезным (проекция на
направление ветви положительна) не с самого начала хода, а лишь после
определённого угла (см. ``first_favorable_hinge_angle``) — на геометрии
лотка C/D из ``mvp.wbt`` это ≈135° из 180°, то есть 75% полного хода.
Значит для быстрого броска нужен весь ход целиком, а полный swept-экстент
лопатки за весь ход (≈1.08 м) шире правдоподобного зазора между соседними
товарами на ленте (см. ``swept_x_extent``/``geometric_cycle_deadline_s``).

Решение: докрутка от угла покоя до ``cock_angle`` (чуть выше порога) не
обязана укладываться в критическое временное окно — её можно сделать заранее,
пока текущий товар ещё далеко (используется тот же запас ``engage_lead_time``,
что и у MPC-режима). В критическое окно попадает только БРОСОК от
``cock_angle`` до ``deploy_angle`` и возврат — их совместный swept-экстент
уже заметно у́же (для 130°→180° на лотке C — ≈0.54 м).

``ActiveSweepPlanner`` синхронизирует именно фазу БРОСКА: ``_samples``/
``_blades`` строятся начиная с ``cock_angle``, а не с угла покоя.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import tray_planner as tp


_EPS = 1e-9


@dataclass(frozen=True)
class SweepPlan:
    """Один заранее синхронизированный активный взмах."""

    # Через сколько секунд от текущего момента начать рабочий ход.
    start_delay_s: float

    # Предсказанный абсолютный момент первого полезного контакта
    # относительно текущего момента.
    contact_time_s: float

    # Состояние шарнира в выбранной фазе контакта.
    contact_angle_rad: float
    contact_omega_rad_s: float

    # Временной интервал, когда свободно движущийся товар пересекает
    # лопатку, замороженную в contact_angle_rad.
    contact_window_s: tuple[float, float]

    # Проекция углового движения лопатки на направление target.
    # Нужна только для выбора лучшей фазы.
    target_speed_projection: float

    deploy_angle_rad: float


@dataclass(frozen=True)
class _ActuatorSample:
    t: float
    phi: float
    omega: float


def _rotation(angle: float) -> np.ndarray:
    c = math.cos(float(angle))
    s = math.sin(float(angle))
    return np.array([
        [c, -s],
        [s,  c],
    ], dtype=float)


def _unit_axes(
    *polygons: np.ndarray,
) -> list[np.ndarray]:
    """Уникальные SAT-оси нескольких выпуклых полигонов."""
    axes: list[np.ndarray] = []

    for poly in polygons:
        p = np.asarray(poly, dtype=float)
        edges = np.roll(p, -1, axis=0) - p

        for edge in edges:
            axis = np.array(
                [-edge[1], edge[0]],
                dtype=float,
            )

            length = float(np.linalg.norm(axis))
            if length <= _EPS:
                continue

            axis /= length

            # n и -n задают одну SAT-ось.
            if (
                axis[0] < -_EPS
                or (
                    abs(axis[0]) <= _EPS
                    and axis[1] < 0.0
                )
            ):
                axis = -axis

            duplicate = any(
                abs(float(axis @ old)) > 1.0 - 1e-10
                for old in axes
            )

            if not duplicate:
                axes.append(axis)

    return axes


def translating_overlap_interval(
    moving_polygon: np.ndarray,
    velocity: np.ndarray,
    static_polygon: np.ndarray,
) -> tuple[float, float] | None:
    """Continuous SAT для поступательно движущегося выпуклого полигона.

    moving_polygon(t) = moving_polygon(0) + velocity * t

    Возвращает точный интервал [t_enter, t_exit], в котором два полигона
    пересекаются.

    Здесь нет временного шага и риска "перепрыгнуть" контакт.
    """
    moving = np.asarray(moving_polygon, dtype=float)
    static = np.asarray(static_polygon, dtype=float)
    velocity = np.asarray(velocity, dtype=float)

    if (
        moving.ndim != 2
        or moving.shape[1] != 2
        or len(moving) < 3
    ):
        raise ValueError(
            "moving_polygon должен иметь форму (N>=3, 2)"
        )

    if (
        static.ndim != 2
        or static.shape[1] != 2
        or len(static) < 3
    ):
        raise ValueError(
            "static_polygon должен иметь форму (M>=3, 2)"
        )

    if (
        velocity.shape != (2,)
        or not np.isfinite(velocity).all()
    ):
        raise ValueError(
            "velocity должен быть конечным вектором (2,)"
        )

    t_enter = -math.inf
    t_exit = math.inf

    for axis in _unit_axes(moving, static):
        a = moving @ axis
        b = static @ axis

        amin = float(a.min())
        amax = float(a.max())

        bmin = float(b.min())
        bmax = float(b.max())

        speed = float(velocity @ axis)

        if abs(speed) <= _EPS:
            # По этой оси интервалы никогда не изменятся.
            if (
                amax < bmin - _EPS
                or bmax < amin - _EPS
            ):
                return None

            continue

        # Условия пересечения интервалов:
        #
        # amin + speed*t <= bmax
        # amax + speed*t >= bmin

        t1 = (bmin - amax) / speed
        t2 = (bmax - amin) / speed

        axis_enter = min(t1, t2)
        axis_exit = max(t1, t2)

        t_enter = max(t_enter, axis_enter)
        t_exit = min(t_exit, axis_exit)

        if t_enter > t_exit + _EPS:
            return None

    return float(t_enter), float(t_exit)


def _move_towards(
    value: float,
    target: float,
    max_delta: float,
) -> float:
    delta = target - value

    if delta > max_delta:
        return value + max_delta

    if delta < -max_delta:
        return value - max_delta

    return target


def actuator_sweep_samples(
    node: tp.SortingNode,
    *,
    phi0: float,
    omega0: float,
    dt: float,
) -> list[_ActuatorSample]:
    """Построить максимально быстрый физически допустимый рабочий ход.

    Используются:
        node.angular_rate_max
        node.angular_acceleration
        node.angle_limits

    Профиль заранее тормозит перед конечным углом.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt должен быть > 0")

    rest, deploy = map(
        float,
        node.angle_limits,
    )

    lo = min(rest, deploy)
    hi = max(rest, deploy)

    phi = float(np.clip(phi0, lo, hi))
    omega = float(omega0)

    direction = float(
        np.sign(deploy - phi)
    )

    if direction == 0.0:
        return [
            _ActuatorSample(
                t=0.0,
                phi=phi,
                omega=0.0,
            )
        ]

    vmax = abs(
        float(node.angular_rate_max)
    )

    acceleration = float(
        node.angular_acceleration
    )

    if vmax <= _EPS:
        raise ValueError(
            "angular_rate_max должен быть > 0"
        )

    samples = [
        _ActuatorSample(
            t=0.0,
            phi=phi,
            omega=omega,
        )
    ]

    distance = abs(deploy - phi)

    if acceleration > 0.0:
        upper_time = (
            2.0
            * math.sqrt(
                distance
                / max(acceleration, _EPS)
            )
            + distance / vmax
            + abs(omega) / acceleration
            + 2.0 * dt
        )
    else:
        upper_time = (
            distance / vmax
            + 2.0 * dt
        )

    max_steps = (
        int(
            math.ceil(
                upper_time / dt
            )
        )
        + 10
    )

    t = 0.0

    for _ in range(max_steps):
        remaining = (
            direction
            * (deploy - phi)
        )

        if (
            remaining <= 1e-8
            and abs(omega) <= 1e-6
        ):
            samples[-1] = _ActuatorSample(
                samples[-1].t,
                deploy,
                0.0,
            )
            return samples

        if acceleration <= 0.0:
            desired_omega = (
                direction * vmax
            )

        else:
            progress_omega = (
                direction * omega
            )

            if progress_omega < 0.0:
                # Сначала гасим движение назад.
                desired_omega = 0.0

            else:
                # Скорость, с которой ещё можно
                # затормозить ровно к deploy.
                braking_limit = math.sqrt(
                    max(
                        0.0,
                        2.0
                        * acceleration
                        * remaining,
                    )
                )

                desired_omega = (
                    direction
                    * min(
                        vmax,
                        braking_limit,
                    )
                )

        if acceleration > 0.0:
            omega_new = _move_towards(
                omega,
                desired_omega,
                acceleration * dt,
            )
        else:
            omega_new = desired_omega

        # Интегрирование скорости трапецией.
        phi_new = (
            phi
            + 0.5
            * (omega + omega_new)
            * dt
        )

        # Не пересекаем физический упор.
        if (
            direction
            * (phi_new - deploy)
            >= 0.0
        ):
            phi_new = deploy
            omega_new = 0.0

        t += dt
        phi = float(phi_new)
        omega = float(omega_new)

        samples.append(
            _ActuatorSample(
                t=t,
                phi=phi,
                omega=omega,
            )
        )

    raise RuntimeError(
        "не удалось построить профиль рабочего хода"
    )


def _blade_outward_axis(
    node: tp.SortingNode,
) -> np.ndarray:
    """Продольная ось реальной лопатки по PCA её footprint."""
    points = np.concatenate(
        [
            np.asarray(part, dtype=float)
            for part
            in node.tray_polygon_local
        ],
        axis=0,
    )

    if len(points) < 2:
        raise ValueError(
            "геометрия лопатки пуста"
        )

    centered = (
        points
        - points.mean(axis=0)
    )

    covariance = (
        centered.T @ centered
    )

    values, vectors = np.linalg.eigh(
        covariance
    )

    axis = vectors[
        :,
        int(np.argmax(values)),
    ]

    axis /= np.linalg.norm(axis)

    # Лопатка начинается у pivot=(0,0)
    # и растёт наружу.
    if (
        float(
            axis @ points.mean(axis=0)
        )
        < 0.0
    ):
        axis = -axis

    return axis


def _target_direction(
    node: tp.SortingNode,
) -> np.ndarray:
    velocity = np.asarray(
        node.target_velocity,
        dtype=float,
    )

    speed = float(
        np.linalg.norm(velocity)
    )

    if speed <= _EPS:
        raise ValueError(
            "target_velocity не может быть нулевым"
        )

    return velocity / speed


_J = np.array([[0.0, -1.0], [1.0, 0.0]])


def first_favorable_hinge_angle(
    node: tp.SortingNode,
    *,
    margin_rad: float = math.radians(3.0),
    n_samples: int = 720,
) -> float:
    """Наименьший угол шарнира, с которого бросок вообще может сработать.

    Скорость точки на кромке лопатки при вращении с угловой скоростью
    :math:`\\omega` равна :math:`\\omega\\,\\hat z\\times r`. Её проекция на
    направление ветви положительна не на всём ходу — до этого угла лопатка
    физически не может толкать товар туда, куда нужно, при ЛЮБОЙ скорости
    привода. ``margin_rad`` — запас внутрь заведомо благоприятной зоны, чтобы
    старт броска не оказался на самой границе знака.

    Возвращает угол в тех же единицах и той же системе отсчёта, что
    ``node.angle_limits`` (0 — угол покоя).
    """
    rest, deploy = map(float, node.angle_limits)
    axis0 = _blade_outward_axis(node)
    target_dir = _target_direction(node)

    angles = np.linspace(rest, deploy, int(n_samples))
    for angle in angles:
        axis = _rotation(angle) @ axis0
        # Знак np.sign(deploy - rest) — направление хода; проекция скорости
        # кромки при движении В СТОРОНУ deploy.
        direction = math.copysign(1.0, deploy - rest)
        projection = float(target_dir @ (direction * (_J @ axis)))
        if projection > 0.0:
            return float(np.clip(
                angle + math.copysign(margin_rad, deploy - rest),
                min(rest, deploy), max(rest, deploy),
            ))
    raise ValueError(
        "на всём ходу лопатки нет угла с благоприятным направлением толчка "
        "— проверьте ориентацию лотка (rotation) в мире"
    )


def swept_x_extent(
    node: tp.SortingNode,
    angle_lo: float,
    angle_hi: float,
    *,
    n_samples: int = 80,
) -> float:
    """Ширина по мировой X, которую лопатка заметает на ``[angle_lo, angle_hi]``.

    Это ФАКТИЧЕСКИЙ геометрический след механизма на ленте, а не отвлечённая
    величина: именно с ним конкурирует зазор между соседними товарами (см.
    ``geometric_cycle_deadline_s``). Ось X, а не направление ленты вообще —
    осевое допущение планировщика (главная лента вдоль X) справедливо здесь
    же, где оно справедливо во всём остальном проекте.
    """
    lo, hi = min(angle_lo, angle_hi), max(angle_lo, angle_hi)
    xs = []
    for angle in np.linspace(lo, hi, max(2, int(n_samples))):
        for part in tp.tray_polygon_at(node, float(angle)):
            xs.append(np.asarray(part, dtype=float)[:, 0])
    if not xs:
        raise ValueError("у лотка нет геометрии (tray_polygon_local пуст)")
    values = np.concatenate(xs)
    return float(values.max() - values.min())


def geometric_cycle_deadline_s(
    node: tp.SortingNode,
    *,
    gap_edge_to_edge_m: float,
    belt_speed_m_s: float,
    angle_lo: float,
    angle_hi: float,
) -> float:
    r"""Запас времени на бросок+возврат при данном зазоре между товарами.

    .. math::
        T = \frac{G - W}{v}

    где :math:`G` — расстояние от задней грани текущего товара до передней
    грани следующего (по ходу главной ленты), :math:`W` —
    ``swept_x_extent(node, angle_lo, angle_hi)``, :math:`v` — скорость
    ленты. Вывод: пока задняя грань текущего товара ещё не покинула
    заметаемую лопаткой область, следующий товар не должен успеть войти в
    неё же своей передней гранью — иначе конфликт неизбежен ПРИ ЛЮБОЙ
    скорости привода, это геометрия, а не характеристика мотора.

    Результат может быть отрицательным — это не ошибка вычисления, а
    диагноз: при таком зазоре и такой ширине заметаемой области бросок
    физически не умещается, сколько мотор ни ускоряй. Отрицательное T надо
    решать шириной ``[angle_lo, angle_hi]`` (короче бросок) или геометрией
    зазора, а не приводом.
    """
    width = swept_x_extent(node, angle_lo, angle_hi)
    speed = abs(float(belt_speed_m_s))
    if speed <= _EPS:
        raise ValueError("belt_speed_m_s должен быть положительным")
    return (float(gap_edge_to_edge_m) - width) / speed


class ActiveSweepPlanner:
    """Планировщик синхронизации ФАЗЫ БРОСКА одного активного толчка.

    Докрутка от угла покоя до ``cock_angle`` сюда не входит — она не
    времякритична и исполняется контроллером отдельно, с обычной обратной
    связью, пока запас по расстоянию большой (см. docstring модуля).
    Траектория броска не зависит от товара и кешируется один раз здесь; для
    каждого нового товара пересчитывается только момент старта.
    """

    def __init__(
        self,
        node: tp.SortingNode,
        *,
        physics_dt_s: float,
        cock_angle: float | None = None,
    ) -> None:
        self.node = node
        self.physics_dt_s = float(
            physics_dt_s
        )

        # cock_angle по умолчанию вычисляется, а не берётся с угла покоя:
        # до first_favorable_hinge_angle бросок в принципе не может толкать
        # товар в нужную сторону, при любой скорости привода (см. модульный
        # docstring). Явный параметр оставлен для тестов и для ручного
        # переопределения запаса.
        self.cock_angle = float(
            first_favorable_hinge_angle(node)
            if cock_angle is None else cock_angle
        )

        rest, _ = node.angle_limits
        self.cock_duration_s = tp.actuator_motion_time(
            node,
            current_angle=float(rest),
            current_omega=0.0,
            target_angle=self.cock_angle,
            speed_limit=float(node.angular_rate_max),
        )

        self._samples = (
            actuator_sweep_samples(
                node,
                phi0=self.cock_angle,
                omega0=0.0,
                dt=self.physics_dt_s,
            )
        )

        self._axis0 = (
            _blade_outward_axis(node)
        )

        self._target_dir = (
            _target_direction(node)
        )

        # Полигоны лопатки для каждой фазы
        # считаются один раз.
        self._blades = [
            tp.tray_polygon_at(
                node,
                sample.phi,
            )
            for sample in self._samples
        ]

    @property
    def sweep_duration_s(self) -> float:
        return self._samples[-1].t

    def predicted_knock_state(self, elapsed_s: float) -> tuple[float, float]:
        """Свободный (ненагруженный) ``(phi, omega)`` через ``elapsed_s`` от старта броска.

        Не предсказание физики контакта — то же самое допущение, что и у
        всей ``actuator_sweep_samples``: без нагрузки. Единственное
        предназначение — низкоуровневый эталон для сравнения с ФАКТИЧЕСКИМ
        ходом привода (см. ``tray_controller._drive_active_sweep_knock``):
        пока привод отстаёт от этого графика — значит его реально что-то
        нагружает (проскальзывание/сопротивление контакта), и стоит подать
        больше момента; как только он на графике или впереди — отставания
        нет, и дальше решает штатный ``setPosition()``.

        ``elapsed_s`` меньше нуля или больше длительности броска
        зажимается к границам — за пределами хода прогноз естественно
        превращается в «уже должен быть на месте», что и требуется вызывающей
        стороне.
        """
        if not math.isfinite(elapsed_s):
            raise ValueError("elapsed_s должен быть конечным числом")
        t = float(np.clip(elapsed_s, 0.0, self.sweep_duration_s))
        times = np.array([s.t for s in self._samples])
        idx = int(np.searchsorted(times, t))
        if idx <= 0:
            sample = self._samples[0]
            return sample.phi, sample.omega
        if idx >= len(self._samples):
            sample = self._samples[-1]
            return sample.phi, sample.omega
        lo, hi = self._samples[idx - 1], self._samples[idx]
        span = hi.t - lo.t
        frac = 0.0 if span <= _EPS else (t - lo.t) / span
        phi = lo.phi + frac * (hi.phi - lo.phi)
        omega = lo.omega + frac * (hi.omega - lo.omega)
        return float(phi), float(omega)

    def plan(
        self,
        product: tp.ProductState,
    ) -> SweepPlan | None:
        """Рассчитать момент старта для текущей живой позы товара."""
        product_world = (
            tp.product_polygon(product)
        )

        source_velocity = np.asarray(
            self.node.source_velocity,
            dtype=float,
        )

        if (
            np.linalg.norm(source_velocity)
            <= _EPS
        ):
            raise ValueError(
                "source_velocity не может быть нулевым"
            )

        best: SweepPlan | None = None
        best_key = None

        for sample, blades in zip(
            self._samples[1:],
            self._blades[1:],
        ):
            if abs(sample.omega) <= _EPS:
                continue

            axis_world = (
                _rotation(sample.phi)
                @ self._axis0
            )

            # Направление мгновенной скорости
            # точки радиальной лопатки.
            target_projection = float(
                self._target_dir
                @ (
                    sample.omega
                    * (
                        _J
                        @ axis_world
                    )
                )
            )

            # В этой фазе лопатка движется
            # не в сторону нужной ветви.
            if target_projection <= 0.0:
                continue

            for blade in blades:
                interval = (
                    translating_overlap_interval(
                        product_world,
                        source_velocity,
                        blade,
                    )
                )

                if interval is None:
                    continue

                enter, exit = interval

                # Если sweep стартует через d секунд,
                # положение sample будет достигнуто в
                # d + sample.t.
                #
                # Требуем:
                #
                # enter <= d + sample.t <= exit

                delay_lo = max(
                    0.0,
                    enter - sample.t,
                )

                delay_hi = (
                    exit - sample.t
                )

                if (
                    delay_hi
                    < delay_lo - _EPS
                ):
                    continue

                # Середина допустимого окна даёт
                # максимальную робастность по времени.
                start_delay = 0.5 * (
                    delay_lo + delay_hi
                )

                contact_time = (
                    start_delay
                    + sample.t
                )

                time_margin = 0.5 * max(
                    0.0,
                    delay_hi - delay_lo,
                )

                candidate = SweepPlan(
                    start_delay_s=float(
                        start_delay
                    ),
                    contact_time_s=float(
                        contact_time
                    ),
                    contact_angle_rad=float(
                        sample.phi
                    ),
                    contact_omega_rad_s=float(
                        sample.omega
                    ),
                    contact_window_s=(
                        float(enter),
                        float(exit),
                    ),
                    target_speed_projection=float(
                        target_projection
                    ),
                    deploy_angle_rad=float(
                        self.node.angle_limits[1]
                    ),
                )

                # Лексикографически:
                #
                # 1. максимальное движение лопатки
                #    в сторону target;
                # 2. максимальный временной запас;
                # 3. более ранний контакт.
                key = (
                    target_projection,
                    time_margin,
                    -contact_time,
                )

                if (
                    best_key is None
                    or key > best_key
                ):
                    best_key = key
                    best = candidate

        return best

    # Критерий «весь footprint внутри target safe» намеренно НЕ дублируется
    # здесь: он уже есть как ``tray_planner.max_outside_distance`` +
    # ``tray_controller._footprint_inside_target_safe``/
    # ``_check_geometric_events``, и используется и legacy-MPC, и
    # active-sweep режимом одинаково. Второй независимый источник этого же
    # критерия — ровно тот класс ошибок (два места для одной величины),
    # который в этом проекте уже стоил рассинхронизации geometry/controllerArgs.

def release_angle(
    node: tp.SortingNode,
    product: tp.ProductState,
    *,
    cock_angle: float,
    omega: float,
    t_start: float = 0.0,
    approach_time_s: float = 0.0,
    n_samples: int = 48,
) -> float | None:
    """Минимальный угол броска, при котором товар УЖЕ забран ветвью.

    ``deploy_angle`` (полный полукруг) — это предел хода механизма, а не
    требование задачи: товар покидает главную ленту раньше, и всё, что
    крутится после, — чистая потеря такта. Здесь ищется наименьший
    ``phi_end``, для которого прогон всё ещё даёт ``on_target``.

    Критерий не изобретается заново: используется тот же ``tp.rollout``,
    что и в основном планировщике, а он завершает кандидата ровно по
    событию «весь контур товара побывал внутри safe-зоны ветви». Поэтому
    найденный угол — это угол ПО ТОМУ ЖЕ определению успеха, которым
    меряется весь остальной контур, а не отдельная эвристика.

    ``None`` — товар не забирается ни при каком угле в пределах хода: это
    диагноз геометрии, и уменьшать нечего.
    """
    lo, hi = float(cock_angle), float(node.angle_limits[1])
    if hi <= lo:
        return None
    candidates = np.linspace(lo, hi, max(2, int(n_samples)))
    # Горизонт прогона задаём явно, ТОЙ ЖЕ формулой, что plan(): дефолтный
    # MAX_ROLLOUT_STEPS рассчитан на типовой подход и обрывает кандидата
    # раньше, чем лента донесёт товар внутрь safe-зоны — тогда on_target
    # ложно пуст для ВСЕХ углов, и минимум «не находится».
    sweep_s = tp.actuator_motion_time(node, current_angle=lo, target_angle=hi)
    steps = int(np.ceil(
        (float(approach_time_s) + float(t_start) + sweep_s + tp.TRAVEL_BUFFER_S)
        / tp.ROLLOUT_DT
    ))
    _, _, on_target, _, _ = tp.rollout(
        node, product,
        t_start=np.full(candidates.shape, float(t_start)),
        omega=np.full(candidates.shape, float(omega)),
        phi_end=candidates,
        phi0=lo,
        max_steps=max(steps, 2), dt=tp.ROLLOUT_DT,
    )
    hits = np.flatnonzero(np.asarray(on_target, dtype=bool))
    if hits.size == 0:
        return None
    return float(candidates[hits[0]])


def ready_angle(node: tp.SortingNode) -> float:
    """Угол готовности к следующему товару.

    Это ``first_favorable_hinge_angle``, а НЕ «первый угол, свободный от
    коридора ленты». Разница принципиальная и стоила отдельной проверки:
    свободных от коридора углов у этой геометрии два диапазона (примерно
    0–35° и 85–165°), и верхний из них лежит УЖЕ ЗА лентой. Лопатка,
    оставленная там, коридор действительно не загораживает — и ровно
    поэтому следующий товар проезжает мимо неё нетронутым. Готовность
    означает «отсюда бросок ещё доставляет товар», а это и есть
    благоприятный угол.

    Возврат в ``rest`` при этом не нужен: ``rest -> deploy -> rest`` стоит
    1.97 с против 0.54 с у ``cock -> phi_release -> cock`` на той же
    механике — почти весь резерв такта лежит здесь, а не в приводе.
    """
    return float(first_favorable_hinge_angle(node))


def cycle_deadline_s(
    node: tp.SortingNode,
    *,
    gap_edge_to_edge_m: float,
    belt_speed_m_s: float,
    phi_ready: float,
    phi_release: float,
) -> float:
    """Геометрический запас на ПОЛНЫЙ такт ``phi_ready -> phi_release -> phi_ready``.

    Отличие от ``geometric_cycle_deadline_s`` только в том, какие углы
    подставлены: там исторически меряли участок ``cock -> deploy``, то есть
    половину цикла и по завышенному верхнему углу. Готовность к следующему
    товару определяется полным кругом, поэтому и заметаемый след надо
    считать на ``[phi_ready, phi_release]``.
    """
    return geometric_cycle_deadline_s(
        node,
        gap_edge_to_edge_m=gap_edge_to_edge_m,
        belt_speed_m_s=belt_speed_m_s,
        angle_lo=min(phi_ready, phi_release),
        angle_hi=max(phi_ready, phi_release),
    )


def cycle_actuator_time_s(
    node: tp.SortingNode, *, phi_ready: float, phi_release: float,
) -> float:
    """Время привода на ``phi_ready -> phi_release -> phi_ready``.

    Именно эта величина, а не ``cock -> deploy``, сравнивается с
    ``cycle_deadline_s``: такт закрыт только когда лопатка вернулась в
    положение готовности.
    """
    out = tp.actuator_motion_time(
        node, current_angle=float(phi_ready), target_angle=float(phi_release),
    )
    back = tp.actuator_motion_time(
        node, current_angle=float(phi_release), target_angle=float(phi_ready),
    )
    return float(out) + float(back)
