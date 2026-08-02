"""Геометрический MPC поворотных лотков-отсекателей.

Каждый управляющий такт модуль строит монотонную траекторию ковша по живому
состоянию ``z=(x, y, psi, phi, phi_dot)``. Управление задаётся тремя числами:
задержкой старта, пределом скорости и конечным углом. Кандидаты перебираются
детерминированной сеткой, а движение привода внутри rollout ограничено и по
скорости, и по ускорению с торможением перед конечным углом.

Модуль не знает про Webots или категории C/D. Он получает всю геометрию через
``SortingNode``, а контур товара — в явно заданной собственной системе через
``ProductState``. Текущая модель контакта ``MTV+k_rot`` остаётся runtime-
baseline только до прохождения одношаговой A/B/C/D-валидации моделью
``simcv.projected_kinematics``. Новые коэффициенты в baseline не подбираются.

``PlanResult.feasible=False`` означает, что ни один кандидат не перенёс весь
footprint в целевую область. Контроллер в этом случае удерживает фактический
угол; полный взмах не является fallback геометрического MPC.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry, poly2d

# Реэкспорт: и ковш лотка (ниже), и контур товара (simcv.estimate) сводятся
# к одному и тому же упрощённому выпуклому полигону — единая реализация в
# simcv.geometry, чтобы у estimate.py не появлялась зависимость от
# tray-специфичного модуля.
convex_hull_2d = geometry.convex_hull_2d


# Тайминги управляющего цикла (используются и tray_controller.py, и
# офлайн-бенчмарками/тестами — вынесены сюда, а не в контроллер, чтобы
# подбор констант можно было проверять без Webots, см.
# scripts/benchmarks/tray_planner_products.py).
CONTROL_PERIOD_S = 0.1          # такт пересчёта плана MPC
# Верхняя граница шага прогона. Фактический шаг выводится из геометрии товара
# (см. plan()), эта константа — только потолок для «толстых» товаров, которым
# условие непропуска контакта разрешило бы шаг сколь угодно крупный.
#
# 0.02 -> 0.015 после того, как плоская лопатка (один выпуклый прямоугольник
# вместо 16 частей серпа) и blitting в tray_viz освободили бюджет такта.
# Замерено на коробке 400x400 при полном такте управления в 100 мс:
#
#   потолок   шаг     шагов   plan()   + отрисовка
#   0.0200   0.0200    149     56 мс      62 мс
#   0.0150   0.0150    199     75 мс      80 мс   <- принято
#   0.0125   0.0125    238     92 мс      98 мс   <- предел, запаса не остаётся
#   0.0100   0.0100    298    114 мс     120 мс   <- выход за такт
#
# До этих правок тот же случай стоил 212 мс на plan() и 50 мс на отрисовку.
ROLLOUT_DT = 0.015
ROLLOUT_DT_MIN = 0.005          # нижняя граница — защита бюджета такта для очень тонких товаров
# Доля характерного размера товара, которую кромке ковша позволено пройти за
# один шаг прогона (условие непропуска контакта, аналог CCD). 0.2 подобрано
# по замеру: при более крупном шаге окно допустимости для коробки исчезает.
CCD_SAFETY_FRACTION = 0.2
# Мягкий предел прогона для АВТОНОМНЫХ вызовов rollout() (тесты,
# tray_viz.py — не через plan()) — не критерий качества, просто защита от
# бесконечного цикла. ``plan()`` НЕ использует эту константу напрямую —
# см. TRAVEL_BUFFER_S и docstring plan(): число шагов там выводится из
# t_max, а не берётся отсюда независимо. Раньше (в этой же сессии) было
# наоборот — фиксированная константа, никак не связанная с t_max — и это
# был реальный баг: t_max (окно параметризации узлов, ~2×честного времени
# взмаха) оказывался ДЛИННЕЕ, чем константа могла просимулировать, из-за
# чего кандидаты, реально контактирующие ПОЗДНО в своём расписании, обрубались
# на середине взмаха — модель тогда даже с честной (не раздутой оболочкой)
# геометрией ковша массово не находила контакт вообще, хотя он физически
# достижим (найдено сравнением сегментированной и оболочечной геометрии на
# каталожных товарах — см. docs/tray_activation_algorithm.md).
MAX_ROLLOUT_STEPS = 110

# Запас (с) поверх честного времени взмаха на то, чтобы товар успел физически
# доехать от точки контакта до safe-зоны принимающей дорожки уже ПОСЛЕ того,
# как ковш долетел до нужного угла — используется в plan() при выводе числа
# шагов rollout из t_max (см. TRAVEL_BUFFER_S в docstring plan()).
TRAVEL_BUFFER_S = 0.6

# Окно, в котором онлайн-контроллер начинает пересчитывать манёвр. Это не
# геометрия конкретного мира, а политика горизонта MPC, поэтому она живёт
# рядом с остальными параметрами rollout и используется всеми потребителями
# через ``engage_lead_time``.
ENGAGE_SWEEP_MULTIPLIER = 1.3
ENGAGE_WINDOW_FRACTION = 0.9


@dataclass(frozen=True)
class SortingNode:
    """Геометрия одной точки сортировки: одна ось, один ковш, одна ветка.

    Все координаты — в общей плоской системе конвейера (в проекте это
    система ``CONVEYOR_SYSTEM``, куда уже приводится ``trigger_x`` в
    ``tray_controller.py``).
    """

    target_centerline_x: float
    target_y_range: tuple[float, float]        # (near, far) вдоль хода принимающей ветки
    source_centerline_y: float                 # Y исходной (главной) ленты
    source_x_range: tuple[float, float]         # полный физический диапазон исходной ленты вдоль X
    belt_width_m: float                        # ширина исходной ленты
    safe_margin_m: float
    tray_pivot: tuple[float, float]
    # Точное выпуклое разбиение XY-силуэта физического STL ковша при угле 0.
    # Части вместе покрывают исходный невыпуклый силуэт без веерных секторов
    # и без раздутой выпуклой оболочки. Каждый элемент имеет форму (Ni, 2).
    tray_polygon_local: list[np.ndarray]
    angle_limits: tuple[float, float]           # (rest_angle, deploy_angle), рад
    target_velocity: tuple[float, float]        # м/с, вектор принимающей ветки
    source_velocity: tuple[float, float]        # м/с, вектор исходной ленты
    target_belt_width_m: float | None = None     # ширина ветки; None = как у source
    angular_rate_max: float = 4.0                # рад/с — maxVelocity мотора
    angular_acceleration: float = 10.0           # рад/с² — hingeAcceleration мотора (для честного t_max в plan())
    # Эмпирический коэффициент поворота сохранён только внутри legacy-
    # baseline. Он не является параметром будущей Projected-модели и больше
    # не должен тюниться по итогам длинных прогонов.
    k_rot: float = 0.4
    # ПРИМЕЧАНИЕ: прежнее поле ``response_gain`` (онлайн-множитель
    # эффективности контакта, оценивавшийся по позе товара через ``B_hat``)
    # убрано. Оценка ловила снос лентой вместо эффекта контакта и была
    # эвристикой поверх эвристики. Адаптация к реальной нагрузке теперь
    # берётся из прямого измерения — отставания фактического угла шарнира
    # от поданной уставки (датчик привода), и входит в план как достижимая
    # скорость хода ``omega_max`` (см. ``plan``).

    @property
    def target_width_m(self) -> float:
        """Фактическая ширина принимающей ветки."""
        return float(
            self.belt_width_m
            if self.target_belt_width_m is None else self.target_belt_width_m
        )

    @property
    def safe_polygon(self) -> np.ndarray:
        """Прямоугольник безопасной зоны (с запасом от края) в мировых XY."""
        half_w = 0.5 * self.target_width_m - self.safe_margin_m
        near, far = self.target_y_range
        near = near + self.safe_margin_m
        far = far - self.safe_margin_m
        x0, x1 = self.target_centerline_x - half_w, self.target_centerline_x + half_w
        return np.array(
            [[x0, near], [x1, near], [x1, far], [x0, far]], dtype=float
        )

    @property
    def target_full_polygon(self) -> np.ndarray:
        """Полная ширина принимающей дорожки, без запаса — для события
        «доехал» (rollout), не для качества центрирования (для этого —
        ``safe_polygon``)."""
        half_w = 0.5 * self.target_width_m
        near, far = self.target_y_range
        x0, x1 = self.target_centerline_x - half_w, self.target_centerline_x + half_w
        return np.array(
            [[x0, near], [x1, near], [x1, far], [x0, far]], dtype=float
        )

    @property
    def source_polygon(self) -> np.ndarray:
        """Полный footprint исходной ленты для расчёта опоры товара."""
        half_w = 0.5 * self.belt_width_m
        x0, x1 = self.source_x_range
        y0, y1 = self.source_centerline_y - half_w, self.source_centerline_y + half_w
        return np.array(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float
        )



@dataclass(frozen=True)
class ProductState:
    """Наблюдаемое состояние товара в плоскости конвейера.

    ``contour`` — измеренный полигон в собственной системе товара
    ``product_local`` с центром в начале координат. ``center`` и ``yaw``
    задают его живую позу в системе конвейера. Контур нельзя повторно
    поворачивать при получении сообщения: преобразование sensor → world →
    product_local уже выполнено на границе протокола.
    """

    center: tuple[float, float]
    yaw: float
    contour: np.ndarray   # (M,2)

    @staticmethod
    def from_box(center: tuple[float, float], yaw: float, length: float, width: float) -> "ProductState":
        """Прямоугольный контур из пары габаритов — для синтетических тестов
        и офлайн-бенчмарка на каталоге (там нет полного контура, только
        ``collision.size_m``)."""
        hl, hw = 0.5 * length, 0.5 * width
        contour = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]], dtype=float)
        return ProductState(center=center, yaw=yaw, contour=contour)


@dataclass(frozen=True)
class TrajectoryParams:
    """Монотонный взмах ковша — три числа вместо расписания узлов.

    .. math::
        |\\dot\\varphi| \\le \\omega, \\qquad
        |\\ddot\\varphi| \\le a_{max}.

    Физически лоток-отсекатель выполняет ОДИН ход: подождал — взмахнул —
    затормозил у ``phi_end`` — остался. Он не ходит вперёд-назад в процессе
    штатного манёвра. Начальные ``phi0`` и ``omega0`` берутся из датчика,
    поэтому прогноз не создаёт скорость скачком. Прежняя
    параметризация (6 свободных узлов угла с кусочно-линейной интерполяцией)
    разрешала немонотонные расписания, которых механизм не делает, и это
    было источником сразу нескольких дефектов: команда скакала от такта к
    такту (живой прогон: 85°→11°→24°→58°→36°→14°, вплоть до сброса в 0° и
    обратно), появлялись выбросы под 150°, а стохастический поиск в
    6-мерном пространстве требовал прогрева, который потом залипал.

    Монотонность теперь встроена в саму параметризацию, а не навязывается
    штрафом: невозможных расписаний в пространстве поиска просто нет.
    Три параметра ищутся детерминированным перебором — нет ни случайных
    семян, ни разброса между тактами (см. ``plan``).

    ``phi0`` — ФАКТИЧЕСКИЙ угол шарнира в момент составления прогноза, а не
    угол покоя. Прежняя редакция начинала каждого кандидата из
    ``angle_limits[0]``: если ковш физически стоял на 65°, модель всё равно
    прогнозировала систему с нуля, то есть оптимизатор выбирал план на
    состоянии, не соответствующем реальности, а рассогласование потом
    пытался скрыть ограничитель скорости уставки — уже ПОСЛЕ решения задачи
    оптимизации. Угол ковша обязан входить в состояние MPC наравне с позой
    товара: ``z = (x, y, psi, phi, omega)``.
    """

    t_start: float      # с, задержка до начала хода
    omega: float        # рад/с, предел модуля скорости хода
    phi_end: float      # рад, конечный угол
    phi0: float         # рад, ФАКТИЧЕСКИЙ угол ковша в начале прогноза
    omega0: float = 0.0 # рад/с, ФАКТИЧЕСКАЯ знаковая скорость в начале прогноза
    # Фаза возврата. Лоток-заслонка не только встаёт стенкой, но и
    # ОТКРЫВАЕТСЯ: пойманный товар уносит ветвь, а не сама лопатка. Пока
    # траектория была строго монотонной, такого движения в пространстве
    # поиска не существовало и планировщик не находил решения там, где
    # механизм справляется. ``None`` — прежнее монотонное поведение.
    t_return: float | None = None    # с, момент начала открытия
    phi_return: float | None = None  # рад, угол, в который открываемся


@dataclass(frozen=True)
class PlanResult:
    params: TrajectoryParams
    cost: float
    outside_distance_m: float   # максимальный выступ за safe-зону, м (см. max_outside_distance)
    feasible: bool         # True, только если состоялся полный перенос в target
    diagnostics: dict


# --- Геометрические примитивы (векторизованы по батчу B кандидатов) --------
# Сами примитивы вынесены в simcv.poly2d — общая реализация с
# simcv.projected_kinematics (одиночный случай = батч размера 1).

_product_polygon = poly2d.product_polygon_batch
_rotate_polygon = poly2d.rotate_polygon_batch
_edge_normals = poly2d.edge_normals_batch


def _sat_mtv(poly_a: np.ndarray, poly_b: np.ndarray):
    """SAT для пары выпуклых полигонов на батч B.

    poly_a, poly_b: (B,Na,2), (B,Nb,2).
    Возвращает (overlap (B,), axis (B,2), proj_a_selected (B,Na)):
    overlap<=0 — нет пересечения; иначе величина минимального перекрытия,
    единичная ось, вдоль которой оно достигается, и проекции вершин poly_a
    на эту ось (нужны вызывающей стороне, чтобы найти точку контакта —
    см. ``_contact_correction``).
    """
    axes = np.concatenate([_edge_normals(poly_a), _edge_normals(poly_b)], axis=1)  # (B,A,2)
    proj_a = np.matmul(axes, poly_a.transpose(0, 2, 1))  # (B,A,Na)
    proj_b = np.matmul(axes, poly_b.transpose(0, 2, 1))  # (B,A,Nb)
    a_min, a_max = proj_a.min(axis=2), proj_a.max(axis=2)
    b_min, b_max = proj_b.min(axis=2), proj_b.max(axis=2)
    separated_axes = (a_max <= b_min) | (b_max <= a_min)
    separated = separated_axes.any(axis=1)  # (B,)

    # Для частичного перекрытия это совпадает с длиной пересечения интервалов.
    # При вложении — нет: если A=[-1,1] находится внутри B=[-5,5], длина
    # пересечения равна 2, но для разделения A надо сдвинуть на 6. Именно
    # минимальный разделяющий сдвиг нужен MTV-коррекции контакта.
    move_negative = a_max - b_min
    move_positive = b_max - a_min
    penetration = np.minimum(move_negative, move_positive)
    # Оси, на которых полигоны разделены, не должны выигрывать argmin у
    # пересекающихся осей конкретного кандидата.
    penetration_for_min = np.where(separated_axes, np.inf, penetration)
    best_idx = np.argmin(penetration_for_min, axis=1)  # (B,)
    best_overlap = np.take_along_axis(
        penetration, best_idx[:, None], axis=1,
    )[:, 0]
    best_axis = np.take_along_axis(axes, best_idx[:, None, None], axis=1)[:, 0, :]
    proj_a_selected = np.take_along_axis(
        proj_a, best_idx[:, None, None], axis=1
    )[:, 0, :]  # (B,Na)
    return np.where(separated, -1.0, best_overlap), best_axis, proj_a_selected


def _sat_mtv_multi(poly_a: np.ndarray, tray_segments: list[np.ndarray], masks: list[np.ndarray]):
    """``_sat_mtv`` против НЕВЫПУКЛОГО ковша, представленного списком
    выпуклых сегментов (``SortingNode.tray_polygon_local``, после поворота
    на текущий угол каждого — все сегменты жёстко связаны и поворачиваются
    одинаково).

    ``tray_segments[i]`` — полигон сегмента ``i``, УЖЕ повёрнутый и УЖЕ
    отфильтрованный по кандидатам (форма ``(len(idx_i), Ni, 2)``, не
    ``(B, Ni, 2)``); ``masks[i]`` — булев (B,) отбор тех же кандидатов
    (дистанционный фильтр по pivot из ``rollout()`` — необходимое условие,
    посчитанное ПОКАНДИДАТНО, а не по батчу целиком: при широком разбросе
    кандидатов сетки агрегированный по батчу диапазон дистанций почти всегда
    широк и почти ничего не отсеивает). Поворот считается только для
    отобранного подмножества (не для всего батча) — экономия пропорциональна
    тому, сколько кандидатов реально может задеть сегмент, см.
    docs/tray_activation_algorithm.md.

    Для каждого кандидата берётся сегмент с максимальным перекрытием (самый
    «утопленный» контакт) — упрощение (не честная обработка одновременного
    контакта с несколькими сегментами сразу), но контакт почти всегда
    происходит с одним конкретным участком лезвия, не с двумя сразу.
    Возвращает те же (overlap, axis, proj_a_selected), что и ``_sat_mtv``,
    формы (B,)/(B,2)/(B,Na).
    """
    batch, na = poly_a.shape[0], poly_a.shape[1]
    best_overlap = np.full(batch, -1.0)
    best_axis = np.zeros((batch, 2))
    best_proj = np.zeros((batch, na))
    for seg_masked, mask in zip(tray_segments, masks):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        overlap_sub, axis_sub, proj_sub = _sat_mtv(poly_a[idx], seg_masked)
        better_sub = overlap_sub > best_overlap[idx]
        upd = idx[better_sub]
        best_overlap[upd] = overlap_sub[better_sub]
        best_axis[upd] = axis_sub[better_sub]
        best_proj[upd] = proj_sub[better_sub]
    return best_overlap, best_axis, best_proj


def _contact_correction(
    center: np.ndarray, yaw: np.ndarray, rect: np.ndarray,
    overlap: np.ndarray, axis: np.ndarray, proj_a_selected: np.ndarray,
    pivot: np.ndarray, colliding: np.ndarray, k_rot: float,
):
    """Кинематическая (не физическая) коррекция позы при контакте.

    Перемещение — прежний MTV-сдвиг вдоль оси минимального перекрытия.
    Поворот — эксцентричный контакт (плечо от центра товара до точки
    контакта не совпадает с направлением сдвига) обязан довернуть товар;
    центральный контакт — почти не должен. Не решение точной задачи
    ``argmin |Δc|²+λΔψ²`` при ограничении (это была бы QP на каждый шаг
    каждого кандидата — неприемлемо по бюджету такта), а её дешёвая
    замкнутая аппроксимация с той же качественной сутью (см.
    docs/tray_activation_algorithm.md, раздел про v2).
    """
    batch = center.shape[0]
    to_center = center - pivot
    sign = np.sign(np.einsum("bd,bd->b", to_center, axis))
    sign = np.where(sign == 0, 1.0, sign)
    push = axis * (overlap * sign)[:, None]

    contact_idx = np.argmin(sign[:, None] * proj_a_selected, axis=1)  # (B,)
    p_contact = rect[np.arange(batch), contact_idx]  # (B,2)
    r = p_contact - center
    denom = r[:, 0] ** 2 + r[:, 1] ** 2 + 1e-9
    delta_psi = k_rot * (r[:, 0] * push[:, 1] - r[:, 1] * push[:, 0]) / denom

    new_center = np.where(colliding[:, None], center + push, center)
    new_yaw = np.where(colliding, yaw + delta_psi, yaw)
    return new_center, new_yaw


def _brake_actuator(
    phi: np.ndarray, angular_velocity: np.ndarray,
    acceleration: float, dt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Затормозить привод к нулевой скорости за интервалы ``dt``.

    Интегрирование аналитическое: если скорость успела обнулиться внутри
    шага, оставшаяся часть шага не добавляет перемещения. Поэтому ожидание
    ``t_start`` не обнуляет измеренную скорость мгновенно.
    """
    if acceleration <= 0.0:
        return phi.copy(), np.where(dt > 0.0, 0.0, angular_velocity)
    stop_time = np.abs(angular_velocity) / acceleration
    moving_time = np.minimum(dt, stop_time)
    direction = np.sign(angular_velocity)
    phi_new = (
        phi + angular_velocity * moving_time
        - 0.5 * direction * acceleration * moving_time ** 2
    )
    velocity_new = angular_velocity - direction * acceleration * moving_time
    velocity_new = np.where(dt >= stop_time, 0.0, velocity_new)
    return phi_new, velocity_new


def _advance_actuator(
    phi: np.ndarray, angular_velocity: np.ndarray,
    speed_limit: np.ndarray, phi_end: np.ndarray, direction: np.ndarray,
    acceleration: float, dt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Один шаг ограниченной по скорости и ускорению кинематики привода.

    ``direction`` фиксирует направление монотонного манёвра. Скорость
    торможения :math:`sqrt(2 a s)` гарантирует, что профиль начинает
    замедляться до конечного угла, а не ударяется в него после движения с
    постоянной скоростью. ``angular_velocity`` имеет физический знак.
    """
    hold = direction == 0.0
    if hold.any():
        held_phi, held_velocity = _brake_actuator(
            phi, angular_velocity, acceleration, dt,
        )
    else:
        held_phi, held_velocity = phi, angular_velocity

    remaining = np.maximum(direction * (phi_end - phi), 0.0)
    if acceleration <= 0.0:
        target_velocity = direction * speed_limit
        phi_new = phi + target_velocity * dt
        velocity_new = np.where(dt > 0.0, target_velocity, angular_velocity)
    else:
        # Дискретная безопасная скорость учитывает перемещение ВНУТРИ
        # текущего шага. Простая sqrt(2*a*remaining) начинает торможение на
        # один dt поздно: после шага оставшейся дистанции уже не хватает.
        progress_velocity = direction * angular_velocity
        a_dt = acceleration * dt
        discriminant = (
            a_dt ** 2
            - 4.0 * (a_dt * progress_velocity - 2.0 * acceleration * remaining)
        )
        stopping_speed = 0.5 * (
            -a_dt + np.sqrt(np.maximum(discriminant, 0.0))
        )
        stopping_speed = np.maximum(stopping_speed, 0.0)
        target_velocity = direction * np.minimum(speed_limit, stopping_speed)
        max_delta = acceleration * dt
        delta_velocity = np.clip(
            target_velocity - angular_velocity, -max_delta, max_delta,
        )
        velocity_new = angular_velocity + delta_velocity
        phi_new = phi + 0.5 * (angular_velocity + velocity_new) * dt

    # Из-за конечного шага последние доли миллирадиана могут пересечь
    # позиционную уставку. Мотор Webots также ограничивает движение заданной
    # позицией; фиксируем достигнутую уставку и нулевую скорость.
    crossed = (
        (direction != 0.0)
        & (direction * (phi_end - phi_new) <= 0.0)
    )
    phi_new = np.where(crossed, phi_end, phi_new)
    velocity_new = np.where(crossed, 0.0, velocity_new)
    phi_new = np.where(hold, held_phi, phi_new)
    velocity_new = np.where(hold, held_velocity, velocity_new)
    return phi_new, velocity_new


def _actuator_trajectory(
    times: np.ndarray, t_start: np.ndarray, speed_limit: np.ndarray,
    phi_end: np.ndarray, phi0: float, omega0: float,
    acceleration: float,
    t_return: np.ndarray | None = None,
    phi_return: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Состояния ``(phi, omega)`` привода в ``times``.

    До ``t_start`` измеренная начальная скорость плавно гасится. После старта
    привод разгоняется не быстрее ``acceleration``, соблюдает ``speed_limit``
    и заранее тормозит к ``phi_end``. Направление выводится из
    ``phi_end - phi0``, поэтому одинаково поддерживаются ``deploy > rest`` и
    ``deploy < rest``.

    ``t_return``/``phi_return`` добавляют ФАЗУ ВОЗВРАТА: с момента
    ``t_return`` целью становится ``phi_return``, направление пересчитывается
    от текущего угла. Без них поведение прежнее, монотонное.

    Фаза возврата нужна не для удобства, а по существу задачи: лоток-заслонка
    ловит товар стенкой и отпускает его, открывшись, — а ветвь уносит его
    сама. Пока траектория была только монотонной, такого движения в
    пространстве поиска не существовало, и планировщик не находил решения
    там, где механизм физически справляется.
    """
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if times.ndim != 1 or np.any(np.diff(times) < 0.0):
        raise ValueError("times должны быть одномерными и неубывающими")
    t_start = np.atleast_1d(np.asarray(t_start, dtype=float))
    speed_limit = np.atleast_1d(np.asarray(speed_limit, dtype=float))
    phi_end = np.atleast_1d(np.asarray(phi_end, dtype=float))
    if not (t_start.shape == speed_limit.shape == phi_end.shape):
        raise ValueError("t_start, speed_limit и phi_end должны иметь одинаковую форму")
    if (t_return is None) != (phi_return is None):
        raise ValueError("t_return и phi_return задаются только вместе")
    if t_return is not None:
        t_return = np.atleast_1d(np.asarray(t_return, dtype=float))
        phi_return = np.atleast_1d(np.asarray(phi_return, dtype=float))
        if t_return.shape != phi_end.shape or phi_return.shape != phi_end.shape:
            raise ValueError("t_return/phi_return должны совпадать по форме с phi_end")

    batch = len(t_start)
    phi = np.full(batch, float(phi0), dtype=float)
    angular_velocity = np.full(batch, float(omega0), dtype=float)
    direction = np.sign(phi_end - float(phi0))
    speed_limit = np.maximum(np.abs(speed_limit), 0.0)
    phi_history = np.empty((batch, len(times)), dtype=float)
    velocity_history = np.empty_like(phi_history)

    previous_time = 0.0
    for column, requested_time in enumerate(times):
        target_time = max(float(requested_time), 0.0)
        remaining_interval = max(target_time - previous_time, 0.0)
        interval_start = previous_time
        # Ограничиваем внутренний шаг тем же максимумом, что и rollout:
        # angle_at(t) не должен снова превращаться в один большой скачок.
        while remaining_interval > 1e-12:
            step = min(ROLLOUT_DT, remaining_interval)
            wait_dt = np.clip(t_start - interval_start, 0.0, step)
            if np.any(wait_dt > 0.0):
                phi, angular_velocity = _brake_actuator(
                    phi, angular_velocity, acceleration, wait_dt,
                )
            segment_end = interval_start + step
            if t_return is None:
                active_dt = step - wait_dt
                if np.any(active_dt > 0.0):
                    phi, angular_velocity = _advance_actuator(
                        phi, angular_velocity, speed_limit, phi_end, direction,
                        acceleration, active_dt,
                    )
            else:
                # Шаг делится на три части: ожидание старта, ход к phi_end и
                # возврат к phi_return. Границы поэлементные, поэтому один
                # общий шаг корректен и для кандидатов с разными t_return.
                outward_dt = np.clip(
                    np.minimum(t_return, segment_end)
                    - np.maximum(t_start, interval_start),
                    0.0, step,
                )
                if np.any(outward_dt > 0.0):
                    phi, angular_velocity = _advance_actuator(
                        phi, angular_velocity, speed_limit, phi_end, direction,
                        acceleration, outward_dt,
                    )
                return_dt = np.clip(
                    segment_end - np.maximum(t_return, interval_start),
                    0.0, step,
                )
                if np.any(return_dt > 0.0):
                    phi, angular_velocity = _advance_actuator(
                        phi, angular_velocity, speed_limit, phi_return,
                        np.sign(phi_return - phi), acceleration, return_dt,
                    )
            interval_start += step
            remaining_interval -= step
        phi_history[:, column] = phi
        velocity_history[:, column] = angular_velocity
        previous_time = target_time
    return phi_history, velocity_history


def _phi_from_sweep(
    times: np.ndarray, t_start: np.ndarray, omega: np.ndarray,
    phi_end: np.ndarray, phi0: float, omega0: float = 0.0,
    acceleration: float = 0.0,
    t_return: np.ndarray | None = None,
    phi_return: np.ndarray | None = None,
) -> np.ndarray:
    """Совместимая обёртка: вернуть только угол траектории привода."""
    return _actuator_trajectory(
        times, t_start, omega, phi_end, phi0, omega0, acceleration,
        t_return=t_return, phi_return=phi_return,
    )[0]


def motion_time(distance: float, max_velocity: float, acceleration: float) -> float:
    """Честное время прохода мотором угла ``distance`` (рад).

    Без ограничения ускорения (Webots по умолчанию — мгновенный скачок
    скорости) реальный ковш ещё не дошёл бы до целевого угла к моменту,
    когда расписание уже считает движение завершённым, — то есть товар мог
    бы удариться о ещё движущийся ковш вместо уже неподвижного. Формулы:
    полный трапецеидальный профиль (успевает выйти на ``max_velocity``)
    ``t = distance/v + v/a``; если разгон не успевает завершиться до
    половины пути (треугольный профиль), ``t = 2*sqrt(distance/a)``.
    ``acceleration <= 0`` воспроизводит мгновенное приближение
    ``distance/max_velocity``.
    """
    velocity = max(float(max_velocity), 1e-6)
    acceleration = float(acceleration)
    if acceleration <= 0.0:
        return distance / velocity
    distance_to_reach_max = velocity * velocity / acceleration
    if distance >= distance_to_reach_max:
        return distance / velocity + velocity / acceleration
    return 2.0 * (distance / acceleration) ** 0.5


def clamp_actuator_angle(
    node: SortingNode,
    angle: float | None,
) -> float:
    """Проверить и ограничить измеренный угол физическим диапазоном шарнира."""
    value = float(node.angle_limits[0] if angle is None else angle)
    if not np.isfinite(value):
        raise ValueError("current_angle должен быть конечным числом")
    lo, hi = sorted(map(float, node.angle_limits))
    return float(np.clip(value, lo, hi))


def actuator_motion_time(
    node: SortingNode,
    *,
    current_angle: float | None = None,
    current_omega: float = 0.0,
    target_angle: float | None = None,
    speed_limit: float | None = None,
) -> float:
    """Консервативное время движения между состояниями шарнира.

    Если измеренная скорость направлена против целевого хода, учитываются
    время её гашения и дополнительный обратный путь. Эта функция является
    единым источником горизонта для online- и плотного офлайн-поиска.
    """
    rest, deploy = map(float, node.angle_limits)
    phi0 = clamp_actuator_angle(node, current_angle)
    target = clamp_actuator_angle(
        node, deploy if target_angle is None else target_angle,
    )
    omega0 = float(current_omega)
    if not np.isfinite(omega0):
        raise ValueError("current_omega должен быть конечным числом")
    limit = float(node.angular_rate_max if speed_limit is None else speed_limit)
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("speed_limit должен быть положительным конечным числом")

    direction = float(np.sign(target - phi0))
    remaining = abs(target - phi0)
    acceleration = float(node.angular_acceleration)
    if direction == 0.0:
        return abs(omega0) / acceleration if acceleration > 0.0 else 0.0
    reverse_stop_time = 0.0
    reverse_drift = 0.0
    progress_omega0 = direction * omega0
    if acceleration > 0.0 and progress_omega0 < 0.0:
        reverse_stop_time = -progress_omega0 / acceleration
        reverse_drift = progress_omega0 ** 2 / (2.0 * acceleration)
    return reverse_stop_time + motion_time(
        remaining + reverse_drift,
        limit,
        acceleration,
    )


def engage_lead_time(node: SortingNode) -> float:
    """За сколько секунд до оси лотка начинать receding-horizon расчёт.

    Кроме времени хода привода горизонт включает время, за которое товар
    ПРОЕЗЖАЕТ вылет ковша по ленте. Для лотка-весла это было не нужно: взмах
    сам переносил товар, и всё укладывалось в длительность хода. Для
    лотка-заслонки взаимодействие длится ровно столько, сколько товар едет
    вдоль вставшей стенки, — и без этого слагаемого горизонт оказывается
    короче окна допустимости, то есть контроллер начинает считать уже на его
    излёте и не успевает довернуть.

    Замер на нынешней конфигурации: без слагаемого горизонт 1.196 м при окне
    допустимости 1.5-2.0 м — план находился, но кандидатов оставалось 2-4 из
    сотен, и ковш доходил лишь до -12° вместо -90°.

    Вылет берётся из фактической геометрии ковша, скорость — из ленты,
    поэтому число не подбирается и следует за конфигурацией само.
    """
    sweep_time = actuator_motion_time(node)
    reach = max(
        float(np.linalg.norm(np.asarray(part, dtype=float), axis=1).max())
        for part in node.tray_polygon_local
    )
    belt_speed = float(np.linalg.norm(np.asarray(node.source_velocity, dtype=float)))
    traverse_time = reach / max(belt_speed, 1e-9)
    return ENGAGE_WINDOW_FRACTION * (
        ENGAGE_SWEEP_MULTIPLIER * sweep_time + traverse_time + TRAVEL_BUFFER_S
    )


def tray_polygon_at(node: SortingNode, angle: float) -> list[np.ndarray]:
    """Полигоны ковша (список выпуклых сегментов) в мировых XY при заданном
    угле — для диагностики/визуализации (``simcv.tray_viz``)."""
    return [
        _rotate_polygon(seg, node.tray_pivot, np.array([angle]))[0]
        for seg in node.tray_polygon_local
    ]


def product_polygon(product: ProductState) -> np.ndarray:
    """Полигон товара в мировых XY при его текущей позе — для диагностики/визуализации."""
    center = np.array([product.center], dtype=float)
    yaw = np.array([product.yaw], dtype=float)
    return _product_polygon(center, yaw, product.contour)[0]


def angle_at(node: SortingNode, params: TrajectoryParams, t: float) -> float:
    """Угол ковша по найденной траектории в момент ``t`` от начала прогона.

    Используется управляющим кодом, чтобы получить конкретную уставку
    мотора "прямо сейчас" (или на небольшой лукахед) из найденного плана —
    исполняется только небольшой префикс траектории (receding horizon),
    остальное будет пересчитано на следующем такте по новой позе.
    """
    has_return = params.t_return is not None and params.phi_return is not None
    phi = _phi_from_sweep(
        np.array([t]), np.array([params.t_start]), np.array([params.omega]),
        np.array([params.phi_end]), params.phi0, params.omega0,
        node.angular_acceleration,
        # Фазу возврата обязан отдавать и этот путь: контроллер берёт уставку
        # мотора именно отсюда, и без неё он исполнил бы только закрытие
        # заслонки, никогда её не открывая.
        t_return=np.array([params.t_return]) if has_return else None,
        phi_return=np.array([params.phi_return]) if has_return else None,
    )
    rest, deploy = node.angle_limits
    lo, hi = min(rest, deploy), max(rest, deploy)
    return float(np.clip(phi[0, 0], lo, hi))


def _point_in_axis_rect(points: np.ndarray, rect: np.ndarray) -> np.ndarray:
    """Лежит ли точка внутри оси-выровненного прямоугольника. points: (B,2)."""
    x0, x1 = rect[:, 0].min(), rect[:, 0].max()
    y0, y1 = rect[:, 1].min(), rect[:, 1].max()
    return (
        (points[:, 0] >= x0) & (points[:, 0] <= x1)
        & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    )


def contour_quadrature(contour: np.ndarray, target_samples: int = 24) -> np.ndarray:
    """Точки квадратуры равной площади внутри контура (локальная система).

    Детерминированная сетка, а не случайные точки: стохастика в модели
    динамики недопустима — она сделала бы прогноз невоспроизводимым между
    тактами при неизменном состоянии.

    Используется для площадного взвешивания скоростей полотен (см.
    ``belt_twist_batch``). Возвращает не менее одной точки: для вырожденных
    контуров это центр масс.
    """
    from matplotlib.path import Path as _Path

    contour = np.asarray(contour, dtype=float)
    lo, hi = contour.min(axis=0), contour.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    # Шаг сетки подбирается так, чтобы внутрь попало ~target_samples точек.
    step = float(np.sqrt(span[0] * span[1] / max(target_samples, 1)))
    nx = max(int(np.ceil(span[0] / step)), 1)
    ny = max(int(np.ceil(span[1] / step)), 1)
    gx = lo[0] + (np.arange(nx) + 0.5) * span[0] / nx
    gy = lo[1] + (np.arange(ny) + 0.5) * span[1] / ny
    grid = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)
    inside = _Path(contour).contains_points(grid)
    pts = grid[inside]
    if len(pts) == 0:
        return contour.mean(axis=0, keepdims=True)
    return pts


def belt_twist_batch(
    center: np.ndarray, yaw: np.ndarray, samples_local: np.ndarray,
    belt_rects: list[np.ndarray], belt_velocities: list[np.ndarray],
    return_support: bool = False,
):
    r"""Твист товара, наилучшим образом согласованный со скоростями полотен.

    .. math::
        \xi=\arg\min_\xi\sum_j\int_{P\cap B_j}\|A(p)\xi-v_j\|^2\,dA,\qquad
        A(p)=\begin{bmatrix}1&0&-r_y\\0&1&r_x\end{bmatrix},\ r=p-c

    Интеграл берётся квадратурой по точкам равной площади
    (``contour_quadrature``), поэтому вклад каждого полотна пропорционален
    РЕАЛЬНОЙ площади опоры на нём.

    Это заменяет прежнее переключение скорости по попаданию ЦЕНТРОИДА в
    прямоугольник принимающей дорожки. То переключение было разрывным:
    смещение центроида на 4 мм мгновенно переводило весь товар со скорости
    исходной ленты на скорость принимающей, хотя половина контура ещё висела
    над стыком. В сочетании с выталкиванием при контакте это давало ложный
    прогноз «товар уехал на дорожку» от одного касательного задевания ковшом
    — ровно то, что наблюдалось в живом прогоне.

    Точки, не лежащие ни на одном полотне (зазор в стыке), опоры не дают и в
    сумму не входят. Если опоры нет вовсе, товар сохраняет нулевую скорость
    — падение в стык моделью не описывается и решается геометрией стенда.

    center: (B,2), yaw: (B,), samples_local: (S,2) -> твист (B,3).
    """
    batch = center.shape[0]

    cos, sin = np.cos(yaw), np.sin(yaw)
    rot = np.stack([
        np.stack([cos, -sin], axis=-1),
        np.stack([sin, cos], axis=-1),
    ], axis=1)                                      # (B,2,2)
    # Плечи r = p - c уже в мировой ориентации (поворот без переноса).
    r = np.matmul(samples_local, rot.transpose(0, 2, 1))      # (B,S,2)
    world = r + center[:, None, :]

    rx, ry = r[..., 0], r[..., 1]                   # (B,S)
    w_total = np.zeros((batch, samples_local.shape[0]))
    vx = np.zeros_like(w_total)
    vy = np.zeros_like(w_total)
    # Точка опирается РОВНО на одно полотно. Если прямоугольники полотен
    # перекрываются (в реальном стенде между ними зазор, но геометрия узла
    # это не гарантирует), суммирование вкладов давало бы точке двойной вес
    # и сумму двух скоростей — физически невозможное «полотно», едущее
    # быстрее обоих. Первое совпадение выигрывает, поэтому вызывающая
    # сторона передаёт полотна в порядке приоритета. Для развилки приоритет
    # у ПРИНИМАЮЩЕЙ дорожки: у стыка она конструктивно сверху и подхватывает
    # товар. На реальной геометрии стенда перекрытия нет (зазор 52 мм), так
    # что порядок там ни на что не влияет.
    claimed = np.zeros_like(w_total, dtype=bool)
    for rect, vel in zip(belt_rects, belt_velocities):
        x0, x1 = rect[:, 0].min(), rect[:, 0].max()
        y0, y1 = rect[:, 1].min(), rect[:, 1].max()
        on = (
            (world[..., 0] >= x0) & (world[..., 0] <= x1)
            & (world[..., 1] >= y0) & (world[..., 1] <= y1)
        ) & ~claimed
        claimed |= on
        w_total += on
        vx += on * vel[0]
        vy += on * vel[1]

    # Сборка H и b (см. формулу выше). Все суммы — по точкам квадратуры.
    W = w_total.sum(axis=1)
    s_rx = (w_total * rx).sum(axis=1)
    s_ry = (w_total * ry).sum(axis=1)
    s_r2 = (w_total * (rx * rx + ry * ry)).sum(axis=1)
    H = np.zeros((batch, 3, 3))
    H[:, 0, 0] = H[:, 1, 1] = W
    H[:, 0, 2] = H[:, 2, 0] = -s_ry
    H[:, 1, 2] = H[:, 2, 1] = s_rx
    H[:, 2, 2] = s_r2
    rhs = np.stack([
        vx.sum(axis=1),
        vy.sum(axis=1),
        (-ry * vx + rx * vy).sum(axis=1),
    ], axis=1)

    # Точечная/линейная опора вырождает H (нет момента) — регуляризуем,
    # иначе solve падает. Величина берётся от масштаба самой матрицы, а не
    # константой, чтобы не зависеть от единиц и размера товара.
    scale = np.maximum(np.abs(H).max(axis=(1, 2)), 1e-12)
    H = H + np.eye(3)[None] * (1e-9 * scale)[:, None, None]
    # rhs подаётся как (B,3,1): батчевый solve трактует (B,3) как ОДНУ
    # систему с тремя правыми частями, а не как B систем.
    twist = np.linalg.solve(H, rhs[:, :, None])[:, :, 0]
    # Без опоры вовсе — нулевая скорость, а не деление на почти-ноль.
    twist = np.where((W > 0)[:, None], twist, 0.0)
    if return_support:
        # Доля площади товара, реально лежащая на полотнах. У стыка часть
        # товара повисает над зазором, и это прямо показывает, насколько
        # модель квазистатической опоры вообще применима к данной позе.
        return twist, W / samples_local.shape[0]
    return twist


def max_outside_distance(poly: np.ndarray, region: np.ndarray) -> np.ndarray:
    r"""Максимальное нарушение границ ``region`` вершинами ``poly``, В МЕТРАХ.

    .. math::
        d_{out}(p) = \max(x_{min}-x,\ x-x_{max},\ y_{min}-y,\ y-y_{max},\ 0)

    .. math::
        D_{out}(P) = \max_{p \in P} d_{out}(p)

    То есть максимальное нарушение ОДНОГО из граничных ограничений — прямая
    интерпретация: ``D_out = 0.02`` значит «ни одна точка товара не выступает
    за safe-зону больше чем на 20 мм», и ``feasibility_tol_m`` сравнивается
    именно с этим.

    Прежняя функция называлась ``_outside_area`` и возвращала
    ``max_i(dx_i + dy_i)`` — L1-сумму нарушений по обеим осям в вершине.
    Это не площадь (вопреки имени) и не расстояние: в углу зоны величина
    завышалась вдвое против истинного выступа. Имя вводило в заблуждение, а
    размерность в логах печаталась как линейная.

    ``region`` — оси-выровненный прямоугольник. Обобщается на произвольный
    выпуклый полигон заменой на half-space форму :math:`\{p: Ap \le b\}`:
    :math:`D_{out} = \max_{i,j}(A_j p_i - b_j)_+`.
    """
    return np.clip(-axis_rect_clearance(poly, region), 0.0, None)


def axis_rect_clearance(poly: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Знаковый минимальный запас полигона до границ прямоугольника.

    Положительное значение означает, что весь полигон внутри и показывает
    расстояние до ближайшей из четырёх границ. Отрицательное по модулю равно
    максимальному выступу. Возвращается один запас на каждый полигон батча.
    """
    polygons = np.asarray(poly, dtype=float)
    if polygons.ndim == 2:
        polygons = polygons[None, ...]
    if polygons.ndim != 3 or polygons.shape[-1] != 2:
        raise ValueError("poly должен иметь форму (B,N,2) или (N,2)")
    xs, ys = polygons[..., 0], polygons[..., 1]
    x0, x1 = region[:, 0].min(), region[:, 0].max()
    y0, y1 = region[:, 1].min(), region[:, 1].max()
    margins = np.stack((xs - x0, x1 - xs, ys - y0, y1 - ys), axis=-1)
    return margins.min(axis=(1, 2))


def _minimum_caliper_width(contour: np.ndarray) -> float:
    """Минимальная толщина выпуклой оболочки двумерного контура.

    Для выпуклого полигона минимум достигается на нормали одного из рёбер.
    Эта величина, в отличие от диагонали bounding circle, действительно
    ограничивает шаг CCD для длинных тонких товаров.
    """
    points = np.asarray(contour, dtype=float).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all():
        return 0.0
    try:
        hull = convex_hull_2d(points, max_vertices=None)
    except Exception:
        return 0.0
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    valid = lengths > 1e-12
    if not valid.any():
        return 0.0
    normals = np.stack([-edges[valid, 1], edges[valid, 0]], axis=1)
    normals /= lengths[valid, None]
    projections = hull @ normals.T
    widths = np.ptp(projections, axis=0)
    return float(widths.min(initial=np.inf))


# --- Прогон -----------------------------------------------------------------


def rollout(
    node: SortingNode, product: ProductState,
    t_start: np.ndarray, omega: np.ndarray, phi_end: np.ndarray,
    phi0: float | None = None, omega0: float = 0.0,
    max_steps: int = MAX_ROLLOUT_STEPS, dt: float = ROLLOUT_DT, return_path: bool = False,
    return_support: bool = False,
    t_return: np.ndarray | None = None, phi_return: np.ndarray | None = None,
):
    """Векторизованный по батчу кандидатов SE(2)-прогон.

    ``t_start``/``omega``/``phi_end``: (B,) — параметры монотонного взмаха,
    ``phi0``/``omega0`` — измеренное начальное состояние привода (см.
    ``TrajectoryParams``). Завершается для каждого кандидата
    ИНДИВИДУАЛЬНО по геометрическому событию «весь контур товара побывал
    внутри безопасной области целевой дорожки», а не по первому касанию или
    первому входу в полную дорожку. Для каждого кандидата запоминается поза
    с максимальным знаковым запасом до safe-зоны на всём горизонте. Это
    важно при ненулевом ``safe_margin``: после входа в полную дорожку её
    полотно ещё должно донести товар на несколько сантиметров внутрь.

    Возвращает (center (B,2), yaw (B,), on_target (B,) bool, stuck_junction
    (B,) bool, elapsed_steps (B,) int) — и путь ``(x,y,yaw)`` формы
    ``(n_steps,B,3)``, если ``return_path=True``.
    """
    t_start = np.atleast_1d(np.asarray(t_start, dtype=float))
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    phi_end = np.atleast_1d(np.asarray(phi_end, dtype=float))
    batch = t_start.shape[0]
    if phi0 is None:
        phi0 = node.angle_limits[0]
    times = np.arange(max_steps) * dt
    phi_t, _omega_t = _actuator_trajectory(
        times, t_start, omega, phi_end, float(phi0), float(omega0),
        node.angular_acceleration, t_return=t_return, phi_return=phi_return,
    )  # (B,T)

    center = np.tile(np.asarray(product.center, dtype=float), (batch, 1))
    yaw = np.full(batch, float(product.yaw))
    contour = np.asarray(product.contour, dtype=float)
    source_v = np.asarray(node.source_velocity, dtype=float)
    target_v = np.asarray(node.target_velocity, dtype=float)
    tray_segments_local = [np.asarray(seg, dtype=float) for seg in node.tray_polygon_local]
    pivot = np.asarray(node.tray_pivot, dtype=float)
    target_full = node.target_full_polygon
    k_rot = node.k_rot

    # Дистанция от pivot инвариантна к повороту сегмента вокруг той же точки
    # — необходимое (не достаточное) условие пересечения: если диапазоны
    # расстояний-от-pivot КОНКРЕТНОГО кандидата и конкретного сегмента не
    # пересекаются, этот сегмент физически не может коснуться этого
    # кандидата на этом шаге, независимо от текущего угла ковша. Фильтр
    # считается ПОКАНДИДАТНО (не агрегированно по всему батчу — при широком
    # разбросе кандидатов сетки агрегированный по батчу диапазон дистанций
    # почти всегда широк и почти ничего не отсеивает), см.
    # ``_sat_mtv_multi``. Без него цена шага росла бы линейно с числом
    # сегментов (~10x) — измерено, критично для бюджета такта.
    seg_r_lo = np.array([float(np.linalg.norm(seg, axis=1).min()) for seg in tray_segments_local])
    seg_r_hi = np.array([float(np.linalg.norm(seg, axis=1).max()) for seg in tray_segments_local])
    contour_half_extent = float(np.linalg.norm(contour, axis=1).max())
    # Квадратура контура и прямоугольники полотен считаются один раз на
    # прогон, а не на каждом шаге: геометрия товара и лент не меняется.
    samples_local = contour_quadrature(contour)
    belt_rects = [target_full, node.source_polygon]
    belt_velocities = [target_v, source_v]

    # Для качества нужен не первый момент входа в ПОЛНУЮ дорожку, а поза с
    # максимальным внутренним запасом на всём дальнейшем проходе через её
    # SAFE-зону. Раньше состояние фиксировалось сразу при входе в
    # target_full, а затем — при первом касании safe. Такое решение могло
    # иметь формальный нулевой выступ, но лишь несколько миллиметров запаса.
    final_center = center.copy()
    final_yaw = yaw.copy()
    initial_rect = _product_polygon(center, yaw, contour)
    best_safe_clearance = axis_rect_clearance(initial_rect, node.safe_polygon)
    on_target = np.zeros(batch, dtype=bool)
    elapsed_steps = np.zeros(batch, dtype=int)
    engaged = np.zeros(batch, dtype=bool)

    # NaN, а не np.empty: цикл может прерваться раньше max_steps (все
    # кандидаты уже на цели), и неинициализированный хвост попадал бы в
    # диагностическую отрисовку как случайные координаты.
    path = np.full((max_steps, batch, 3), np.nan) if return_path else None
    min_support = np.ones(batch)

    for i in range(max_steps):
        product_r = np.linalg.norm(center - pivot, axis=1)  # (B,)
        cand_lo = product_r - contour_half_extent
        cand_hi = product_r + contour_half_extent
        # (S,B) — для сегмента s и кандидата b: может ли вообще коснуться.
        segment_masks = (cand_hi[None, :] >= seg_r_lo[:, None]) & (cand_lo[None, :] <= seg_r_hi[:, None])
        any_active = segment_masks.any(axis=1)  # (S,) — есть ли хоть один кандидат у сегмента
        if any_active.any():
            active_idx = np.flatnonzero(any_active)
            masks = [segment_masks[s] for s in active_idx]
            tray_polys = [
                _rotate_polygon(tray_segments_local[s], node.tray_pivot, phi_t[mask, i])
                for s, mask in zip(active_idx, masks)
            ]
            rect = _product_polygon(center, yaw, contour)
            overlap, axis, proj_a_sel = _sat_mtv_multi(rect, tray_polys, masks)
            colliding = overlap > 0
            if colliding.any():
                engaged = engaged | colliding
                center, yaw = _contact_correction(
                    center, yaw, rect, overlap, axis, proj_a_sel, pivot, colliding, k_rot,
                )
        # Твист товара определяется ПЛОЩАДЬЮ его опоры на каждом полотне,
        # а не попаданием одной точки (центроида) в прямоугольник дорожки.
        # Прежнее переключение по центроиду было разрывным: 4 мм смещения
        # мгновенно переводили весь товар на скорость принимающей ленты,
        # хотя половина контура ещё висела над стыком. Вместе с
        # выталкиванием при контакте это давало ложный прогноз «уехал на
        # дорожку» от одного касательного задевания ковшом (наблюдалось в
        # живом прогоне). Здесь же вклад ленты пропорционален реальной
        # опоре, а несимметричная опора на стыке сама даёт разворот.
        if return_support:
            twist, support = belt_twist_batch(
                center, yaw, samples_local, belt_rects, belt_velocities,
                return_support=True,
            )
            min_support = np.minimum(min_support, support)
        else:
            twist = belt_twist_batch(
                center, yaw, samples_local, belt_rects, belt_velocities,
            )
        center = center + twist[:, :2] * dt
        yaw = yaw + twist[:, 2] * dt
        if return_path:
            path[i, :, :2] = center
            path[i, :, 2] = yaw

        rect_now = _product_polygon(center, yaw, contour)
        reached_full = max_outside_distance(rect_now, target_full) <= 1e-6
        on_target = on_target | reached_full

        safe_clearance = axis_rect_clearance(rect_now, node.safe_polygon)
        improved = safe_clearance > best_safe_clearance
        final_center = np.where(improved[:, None], center, final_center)
        final_yaw = np.where(improved, yaw, final_yaw)
        elapsed_steps = np.where(improved, i + 1, elapsed_steps)
        best_safe_clearance = np.maximum(best_safe_clearance, safe_clearance)

    source_poly = node.source_polygon
    final_rect = _product_polygon(final_center, final_yaw, contour)
    off_source = max_outside_distance(final_rect, source_poly) > 1e-6
    stuck_junction = (~on_target) & off_source

    result = (final_center, final_yaw, on_target, stuck_junction, elapsed_steps)
    if return_path:
        result = result + (path,)
    if return_support:
        result = result + (min_support,)
    return result


def cost(
    node: SortingNode, center: np.ndarray, yaw: np.ndarray, contour: np.ndarray,
    stuck_junction: np.ndarray, elapsed_steps: np.ndarray, dt: float,
    weights: tuple[float, float, float, float] = (1.0, 50.0, 500.0, 0.05),
    t_start: np.ndarray | None = None, w_start: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """J = w_c·d(center,centerline)² + w_o·D_out + w_j·[застрял] + w_t·время
    + w_start·t_start.

    Лексикографический по духу порядок весов: `w_j ≫ w_o ≫ w_c` — попадание
    всего контура в безопасную зону важнее, чем не зависнуть в стыке между
    лентами важнее, чем точное центрирование (см. план v2, §2.3).

    ``w_start`` штрафует ОТКЛАДЫВАНИЕ старта. Без него планы «начать сейчас»
    и «подождать и начать позже» равноценны, пока оба допустимы, — а в
    receding horizon это не так: исполняется только префикс длиной в один
    такт, и у отложенного плана этот префикс означает «стоять на месте». На
    следующем такте выбирается снова отложенный план, и ковш не трогается
    вовсе. Замер на живом прогоне: планировщик стабильно отдавал
    t_start=0.47 с при feasible=True, а фактический угол так и оставался
    0°, пока товар не уходил из окна.
    """
    w_c, w_o, w_j, w_t = weights
    batch = center.shape[0]
    rect = _product_polygon(center, yaw, contour)
    out_area = max_outside_distance(rect, node.safe_polygon)
    d = center[:, 0] - node.target_centerline_x
    j = (
        w_c * d ** 2 + w_o * out_area + w_j * stuck_junction.astype(float)
        + w_t * elapsed_steps.astype(float) * dt
    )
    if t_start is not None:
        j = j + w_start * np.asarray(t_start, dtype=float)
    return j, out_area


# --- Планировщик (v3: детерминированный перебор монотонных взмахов) --------


def plan(
    node: SortingNode, product: ProductState,
    max_steps: int | None = None, dt: float | None = None,
    weights: tuple[float, float, float, float] = (1.0, 50.0, 500.0, 0.05),
    feasibility_tol_m: float = 0.02,
    n_start: int = 9, n_omega: int = 8, n_end: int = 3,
    n_hold: int = 3,
    omega_min_fraction: float = 0.125,
    omega_max: float | None = None,
    approach_time_s: float | None = None,
    current_angle: float | None = None,
    current_omega: float | None = None,
) -> PlanResult:
    """Найти лучший монотонный взмах ковша полным перебором сетки.

    Параметризация — три числа (``TrajectoryParams``: когда начать, с какой
    скоростью, до какого угла), поэтому пространство поиска мало и его
    можно перебрать ДЕТЕРМИНИРОВАННО. Это принципиально: прежний
    стохастический CEM в 6-мерном пространстве узлов давал разный ответ на
    каждом такте при почти той же позе товара, отчего исполняемая команда
    скакала (85°→11°→24°→58°…). Здесь при одинаковом входе ответ
    одинаковый — ни случайных семян, ни прогрева, ни залипания.

    ``feasible`` — ОГРАНИЧЕНИЕ, а не диагностический флаг: возвращается
    лучший ДОПУСТИМЫЙ кандидат, если он есть, и только при полном их
    отсутствии — лучший по стоимости с ``feasible=False``. Вызывающая
    сторона обязана эти случаи различать (исполнение «лучшего найденного»
    при отсутствии допустимого заклинивало товар о развёрнутый ковш).

    Границы сетки выводятся из привода и живой геометрии, а не задаются
    числами: ``omega`` — до ``omega_max`` (по умолчанию ``angular_rate_max``
    привода; контроллер передаёт сюда фактически достижимую скорость по
    датчику шарнира, см. адаптацию по энкодеру), ``t_start`` — до времени
    подхода товара ``approach_time_s``, ``phi_end`` — внутри
    ``node.angle_limits``.

    ``current_angle`` и знаковая ``current_omega`` задают полное начальное
    состояние привода. Rollout применяет тот же предел ускорения, который
    задан в ``SortingNode.angular_acceleration``.
    """
    rest, deploy = node.angle_limits
    # Прогноз стартует из ФАКТИЧЕСКОГО угла ковша, а не из угла покоя:
    # угол шарнира — часть состояния MPC (см. ``TrajectoryParams.phi0``).
    phi0 = clamp_actuator_angle(node, current_angle)
    omega0 = float(0.0 if current_omega is None else current_omega)
    if not np.isfinite(omega0):
        raise ValueError("current_omega должен быть конечным числом")
    if omega_max is None:
        omega_max = node.angular_rate_max
    omega_max = max(float(omega_max), 1e-3)

    # Шаг прогона выводится из геометрии, а не задаётся числом: за один шаг
    # кромка ковша не должна проходить больше доли характерного размера
    # товара, иначе тонкий товар «протыкается» — контакт не регистрируется
    # вовсе. Замерено: при dt=0.03 с (кромка проходит 0.085 м за шаг) окно
    # допустимости для коробки исчезает целиком, при dt=0.02 сохраняется.
    reach = max(
        (float(np.linalg.norm(seg, axis=1).max()) for seg in node.tray_polygon_local if len(seg)),
        default=0.0,
    )
    v_rel = reach * omega_max + float(np.linalg.norm(node.source_velocity))
    d_geom = _minimum_caliper_width(product.contour)
    dt_geom = CCD_SAFETY_FRACTION * max(d_geom, 1e-4) / max(v_rel, 1e-6)
    dt_required = dt_geom
    if dt is None:
        # Снизу ограничиваем ROLLOUT_DT_MIN: иначе для очень тонких товаров
        # (cylinder, 43 мм) требуемый шаг уводит число шагов на порядок за
        # бюджет такта. Это осознанный компромисс, а не недосмотр — факт
        # нехватки виден в диагностике (``dt_undersampled``).
        dt = float(np.clip(dt_geom, ROLLOUT_DT_MIN, ROLLOUT_DT))

    # Полный ход + запас на проезд товара до safe-зоны — столько модель
    # обязана уметь просимулировать, иначе поздно контактирующие кандидаты
    # обрубятся на середине взмаха. Обратная начальная скорость учитывается
    # общей моделью времени привода.
    sweep_time = actuator_motion_time(
        node,
        current_angle=phi0,
        current_omega=omega0,
        target_angle=deploy,
        speed_limit=omega_max,
    )
    if approach_time_s is None:
        approach_time_s = sweep_time
    if max_steps is None:
        max_steps = int(np.ceil((approach_time_s + sweep_time + TRAVEL_BUFFER_S) / dt))

    # Сетка: ждать от «прямо сейчас» до момента подхода; скорость от малой
    # доли максимума привода до самого максимума; конечный угол — от
    # текущего (не трогать ковш вовсе) до упора. Прежняя редакция начинала
    # сетку phi_end с половины полного хода, то есть АЛГОРИТМИЧЕСКИ
    # запрещала малые доводки — это не следовало ни из геометрии, ни из
    # привода.
    #
    # Нижняя граница omega — доля от omega_max, а НЕ omega_max/n_omega, как
    # было раньше. В той редакции число узлов задавало и разрешение, и
    # ДИАПАЗОН: при n_omega=4 сетка начиналась с omega_max/4 = 1.0 рад/с, и
    # всё, что медленнее, было недостижимо в принципе. Лоток B (ковш 960 мм
    # против 788 мм у C/D) требует именно медленного взмаха ~0.5–0.7 рад/с:
    # длинный ковш при 1.0 рад/с даёт слишком большую скорость на конце и
    # выбрасывает товар за дальний край ветки. Живой прогон показывал
    # «вынос 371 мм» ровно из-за этого — воспроизводится один в один при
    # n_omega=4 и исчезает (вынос 0 мм), как только в сетку попадает
    # 0.5 рад/с. Разрешение теперь меняется независимо от диапазона.
    t_start_grid = np.linspace(0.0, max(approach_time_s, 0.0), n_start)
    omega_grid = np.linspace(omega_max * omega_min_fraction, omega_max, n_omega)
    phi_end_grid = np.linspace(phi0, deploy, n_end)

    # Четвёртая ось сетки — сколько ДЕРЖАТЬ стенку закрытой после прихода в
    # phi_end, прежде чем открыться обратно в дом. hold=+inf воспроизводит
    # прежнее монотонное поведение (не открываться вовсе), поэтому старые
    # решения из пространства поиска не пропадают, а к ним добавляются
    # решения вида «поймал и отпустил».
    hold_grid = np.concatenate((
        np.linspace(0.0, max(approach_time_s, dt), max(1, n_hold - 1)),
        [np.inf],
    ))
    T, W, E, H = np.meshgrid(
        t_start_grid, omega_grid, phi_end_grid, hold_grid, indexing="ij",
    )
    t_start = T.ravel()
    omega = W.ravel()
    phi_end = E.ravel()
    hold = H.ravel()
    sweep_s = np.abs(phi_end - phi0) / np.maximum(np.abs(omega), 1e-9)
    t_return = t_start + sweep_s + hold
    phi_return = np.full_like(phi_end, float(rest))
    finite = np.isfinite(t_return)

    center, yaw, on_target, stuck, elapsed, path = rollout(
        node, product, t_start, omega, phi_end, phi0=phi0, omega0=omega0,
        max_steps=max_steps, dt=dt, return_path=True,
        t_return=np.where(finite, t_return, np.inf), phi_return=phi_return,
    )
    j, out_area = cost(
        node, center, yaw, product.contour, stuck, elapsed, dt, weights=weights,
        t_start=t_start,
    )

    # Допустимость = физически состоявшийся перенос, а не только близость
    # финального полигона к safe-зоне. Прежняя редакция смотрела лишь на
    # вынос, игнорируя уже вычисленные rollout'ом on_target/stuck — кандидат
    # мог «пройти» по выносу, застряв при этом в стыке между лентами.
    is_feasible = on_target & (~stuck) & (out_area <= feasibility_tol_m)
    diagnostics = {
        "n_evaluated": int(t_start.size),
        "n_feasible_samples": int(is_feasible.sum()),
        "max_steps": int(max_steps),
        "dt": float(dt),
        # Шаг прогона крупнее, чем требует геометрия товара: контакт может
        # быть пропущен (тонкий товар «протыкается» кромкой). Не подавляем
        # этот факт — вызывающая сторона должна знать, что оценка
        # достижимости для такого товара занижена.
        "dt_undersampled": bool(dt > dt_required * 1.001),
    }

    def _params(i: int) -> TrajectoryParams:
        return TrajectoryParams(
            t_start=float(t_start[i]), omega=float(omega[i]),
            phi_end=float(phi_end[i]), phi0=phi0, omega0=omega0,
            t_return=float(t_return[i]) if finite[i] else None,
            phi_return=float(phi_return[i]) if finite[i] else None,
        )

    def _result(best: int, feasible: bool) -> PlanResult:
        # Траектория победителя вырезается из уже посчитанного батча.
        # Раньше её пересчитывала визуализация отдельным rollout'ом — прогон
        # батча из одного кандидата стоил 28 мс (шаги в Python, а не ширина
        # батча), то есть четверть такта управления уходила на повторение
        # уже сделанной работы. Копия нужна, чтобы наружу не утекал вид на
        # весь батч.
        return PlanResult(
            params=_params(best), cost=float(j[best]),
            outside_distance_m=float(out_area[best]), feasible=feasible,
            diagnostics={**diagnostics, "path": np.array(path[:, best, :])},
        )

    # Допустимость доминирует над стоимостью.
    if is_feasible.any():
        idx = np.flatnonzero(is_feasible)
        return _result(int(idx[np.argmin(j[idx])]), True)
    return _result(int(np.argmin(j)), False)
