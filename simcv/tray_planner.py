"""Геометрический MPC для поворотных лотков-отсекателей (v2, SE(2)).

Заменяет расчёт единственного жёсткого взмаха ``0 → deploy_angle → 0`` по
времени лазерного скана на параметризованную траекторию угла ковша, которая
каждый управляющий такт пересчитывается по реально наблюдаемой позе товара
(``docs/tray_activation_algorithm.md`` описывает и v1, и это, v2).

Модуль ничего не знает про Webots, про конкретный товар и про конкретный
лоток (C или D) — только про геометрию, переданную в ``SortingNode``, и
реальный измеренный контур товара (``ProductState.contour``). Один и тот же
``plan()`` обслуживает любую развилку конвейера, если её геометрия известна.

Отличия v2 от v1 (см. docs/tray_activation_algorithm.md за обоснованием
каждого пункта):

1. Состояние прогона — SE(2) ``(x,y,ψ)``, не только центр: контакт ковша с
   эксцентричным плечом товара поворачивает его, не только сдвигает
   (кинематическая, не физическая, коррекция — без массы/момента инерции).
2. Контур товара — реальный измеренный полигон (``ProductState.contour``),
   а не пара ``length×width``.
3. Rollout завершается по геометрическому событию (весь контур на целевой
   ленте, либо истёк мягкий предел шагов) — не по фиксированному горизонту
   времени. Это убирает чувствительность к подбору отдельной константы
   горизонта (в v1 — ``HORIZON_S``).
4. Оптимизатор — Cross-Entropy Method по узлам траектории угла, не перебор
   фиксированной сетки трёх параметров.
5. ``plan()`` всегда возвращает исполнимую траекторию (среди кандидатов
   каждой итерации CEM всегда есть «полный взмах» — гарантированный пол);
   отдельного отдельного отката на недостижимость для этого пути больше нет
   — вызывающая сторона просто исполняет лучшее найденное, а
   ``PlanResult.feasible`` используется только для диагностики/лога.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry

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
ROLLOUT_DT = 0.02               # верхняя граница шага прогона (см. plan(): фактический выводится из геометрии)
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
    source_x_range: tuple[float, float]         # (near, far) вдоль хода исходной ленты — окно вокруг лотка
    belt_width_m: float
    safe_margin_m: float
    tray_pivot: tuple[float, float]
    # Список выпуклых сегментов ковша при угле=0 (``geometry.
    # convex_angular_segments_2d`` — веер узких секторов по полярному углу
    # от ``tray_pivot``, а не одна выпуклая оболочка всей формы). Ковш —
    # тонкий изогнутый серп: одна оболочка на всю форму раздувает площадь на
    # порядок (замерено — ~10x на ``covsh_less_m.stl``), потому что обязана
    # замостить вогнутый внутренний край прямой. Каждый элемент — (Ni,2).
    tray_polygon_local: list[np.ndarray]
    angle_limits: tuple[float, float]           # (rest_angle, deploy_angle), рад
    target_velocity: tuple[float, float]        # м/с, вектор принимающей ветки
    source_velocity: tuple[float, float]        # м/с, вектор исходной ленты
    angular_rate_max: float = 4.0                # рад/с — maxVelocity мотора
    angular_acceleration: float = 10.0           # рад/с² — hingeAcceleration мотора (для честного t_max в plan())
    # Гейн кинематической поправки поворота при контакте (см. §2.1 плана v2).
    # Подобран офлайн-бенчмарком (scripts/benchmarks/tray_planner_products.py)
    # на всех 11 каталожных товарах на обоих реальных лотках C/D: k_rot=1.0
    # даёт 18/22 допустимых планов, k_rot=0.4 — 20/22 (единственный
    # оставшийся отказ — `pouf`, 489×489 мм физически шире safe-зоны дорожки
    # ~460 мм ни при каком повороте — это не отказ модели, а честная
    # геометрическая невозможность). `cylinder` (435×43 мм, ~10:1, тот самый
    # товар, для которого v1 без поворота не находил план ни на одном
    # лотке) — допустим на обоих лотках при этом значении.
    k_rot: float = 0.4
    # ПРИМЕЧАНИЕ: прежнее поле ``response_gain`` (онлайн-множитель
    # эффективности контакта, оценивавшийся по позе товара через ``B_hat``)
    # убрано. Оценка ловила снос лентой вместо эффекта контакта и была
    # эвристикой поверх эвристики. Адаптация к реальной нагрузке теперь
    # берётся из прямого измерения — отставания фактического угла шарнира
    # от поданной уставки (датчик привода), и входит в план как достижимая
    # скорость хода ``omega_max`` (см. ``plan``).

    @property
    def safe_polygon(self) -> np.ndarray:
        """Прямоугольник безопасной зоны (с запасом от края) в мировых XY."""
        half_w = 0.5 * self.belt_width_m - self.safe_margin_m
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
        half_w = 0.5 * self.belt_width_m
        near, far = self.target_y_range
        x0, x1 = self.target_centerline_x - half_w, self.target_centerline_x + half_w
        return np.array(
            [[x0, near], [x1, near], [x1, far], [x0, far]], dtype=float
        )

    @property
    def source_polygon(self) -> np.ndarray:
        """Окно исходной ленты у лотка — для события «покинул исходную
        ленту» (диагностика застревания в стыке, не критерий качества)."""
        half_w = 0.5 * self.belt_width_m
        x0, x1 = self.source_x_range
        y0, y1 = self.source_centerline_y - half_w, self.source_centerline_y + half_w
        return np.array(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float
        )


@dataclass(frozen=True)
class ProductState:
    """Наблюдаемое состояние товара в плоскости конвейера.

    ``contour`` — реальный измеренный контур (выпуклый полигон, центроид в
    начале координат, ориентация «как заспавнен» — см.
    docs/tray_activation_algorithm.md за обоснованием, почему это можно не
    де-ротировать), а не пара ``length×width``.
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
        \\varphi(t) = \\mathrm{clip}\\big(
            \\varphi_{rest} + \\omega\\cdot\\max(0, t - t_{start}),\\
            \\varphi_{rest},\\ \\varphi_{end}\\big)

    Физически лоток-отсекатель выполняет ОДИН ход: подождал — взмахнул —
    остался. Он не ходит вперёд-назад в процессе манёвра. Прежняя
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
    товара: ``z = (x, y, psi, phi)``.
    """

    t_start: float      # с, задержка до начала хода
    omega: float        # рад/с, скорость хода
    phi_end: float      # рад, конечный угол
    phi0: float         # рад, ФАКТИЧЕСКИЙ угол ковша в начале прогноза


@dataclass(frozen=True)
class PlanResult:
    params: TrajectoryParams
    cost: float
    outside_distance_m: float   # максимальный выступ за safe-зону, м (см. max_outside_distance)
    feasible: bool         # диагностика/лог, не ветвление — plan() всегда возвращает исполнимый params
    diagnostics: dict


# --- Геометрические примитивы (векторизованы по батчу B кандидатов) --------


def _product_polygon(center: np.ndarray, yaw: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Полигон товара в мировых XY. center: (B,2), yaw: (B,), contour: (M,2) — общий локальный контур на весь батч."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.stack([
        np.stack([c, -s], axis=-1),
        np.stack([s, c], axis=-1),
    ], axis=1)  # (B,2,2)
    return np.matmul(contour, rot.transpose(0, 2, 1)) + center[:, None, :]


def _rotate_polygon(poly_local: np.ndarray, pivot, angle: np.ndarray) -> np.ndarray:
    """poly_local: (N,2) вокруг pivot на угол angle: (B,) -> (B,N,2)."""
    c, s = np.cos(angle), np.sin(angle)
    rot = np.stack([
        np.stack([c, -s], axis=-1),
        np.stack([s, c], axis=-1),
    ], axis=1)  # (B,2,2)
    pivot = np.asarray(pivot, dtype=float)
    return np.matmul(poly_local, rot.transpose(0, 2, 1)) + pivot


def _edge_normals(poly: np.ndarray) -> np.ndarray:
    """Единичные нормали рёбер выпуклого полигона. poly: (B,N,2) -> (B,N,2)."""
    nxt = np.roll(poly, -1, axis=1)
    edge = nxt - poly
    normal = np.stack([-edge[..., 1], edge[..., 0]], axis=-1)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    return normal / norm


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
    overlap = (
        np.minimum(proj_a.max(axis=2), proj_b.max(axis=2))
        - np.maximum(proj_a.min(axis=2), proj_b.min(axis=2))
    )  # (B,A)
    separated = (overlap <= 0).any(axis=1)  # (B,)
    best_idx = np.argmin(overlap, axis=1)  # (B,)
    best_overlap = np.take_along_axis(overlap, best_idx[:, None], axis=1)[:, 0]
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
    кандидатов CEM агрегированный по батчу диапазон дистанций почти всегда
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


def _phi_from_sweep(
    times: np.ndarray, t_start: np.ndarray, omega: np.ndarray,
    phi_end: np.ndarray, phi0: float,
) -> np.ndarray:
    """Угол монотонного взмаха в моменты ``times``.

    times: (T,), остальное: (B,) -> (B,T). Прогноз стартует из ФАКТИЧЕСКОГО
    угла ``phi0`` (см. ``TrajectoryParams``): ждём ``t_start``, затем идём со
    скоростью ``omega`` до ``phi_end`` и держим. Монотонно по построению.
    """
    ramp = np.maximum(0.0, times[None, :] - t_start[:, None])
    phi = phi0 + omega[:, None] * ramp
    lo = np.minimum(phi0, phi_end)[:, None]
    hi = np.maximum(phi0, phi_end)[:, None]
    return np.clip(phi, lo, hi)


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
    phi = _phi_from_sweep(
        np.array([t]), np.array([params.t_start]), np.array([params.omega]),
        np.array([params.phi_end]), params.phi0,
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
    xs, ys = poly[..., 0], poly[..., 1]
    x0, x1 = region[:, 0].min(), region[:, 0].max()
    y0, y1 = region[:, 1].min(), region[:, 1].max()
    violation = np.maximum.reduce([x0 - xs, xs - x1, y0 - ys, ys - y1])
    return np.clip(violation, 0.0, None).max(axis=1)


# --- Прогон -----------------------------------------------------------------


def rollout(
    node: SortingNode, product: ProductState,
    t_start: np.ndarray, omega: np.ndarray, phi_end: np.ndarray,
    phi0: float | None = None,
    max_steps: int = MAX_ROLLOUT_STEPS, dt: float = ROLLOUT_DT, return_path: bool = False,
):
    """Векторизованный по батчу кандидатов SE(2)-прогон.

    ``t_start``/``omega``/``phi_end``: (B,) — параметры монотонного взмаха
    (см. ``TrajectoryParams``). Завершается для каждого кандидата
    ИНДИВИДУАЛЬНО по геометрическому событию «весь контур товара внутри
    целевой дорожки», а не по общему фиксированному горизонту (см.
    докстринг модуля, п.3) — состояние кандидата, уже достигшего цели,
    дальше не переоценивается (запоминается момент достижения), но
    продолжает физически сноситься лентой (для диагностики/визуализации
    пути это реалистичнее, чем «замереть»).

    Возвращает (center (B,2), yaw (B,), on_target (B,) bool, stuck_junction
    (B,) bool, elapsed_steps (B,) int) — и путь (n_steps,B,2), если
    ``return_path=True``.
    """
    t_start = np.atleast_1d(np.asarray(t_start, dtype=float))
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    phi_end = np.atleast_1d(np.asarray(phi_end, dtype=float))
    batch = t_start.shape[0]
    if phi0 is None:
        phi0 = node.angle_limits[0]
    times = np.arange(max_steps) * dt
    phi_t = _phi_from_sweep(times, t_start, omega, phi_end, float(phi0))  # (B,T)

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
    # разбросе кандидатов CEM агрегированный по батчу диапазон дистанций
    # почти всегда широк и почти ничего не отсеивает), см.
    # ``_sat_mtv_multi``. Без него цена шага росла бы линейно с числом
    # сегментов (~10x) — измерено, критично для бюджета такта.
    seg_r_lo = np.array([float(np.linalg.norm(seg, axis=1).min()) for seg in tray_segments_local])
    seg_r_hi = np.array([float(np.linalg.norm(seg, axis=1).max()) for seg in tray_segments_local])
    contour_half_extent = float(np.linalg.norm(contour, axis=1).max())

    final_center = center.copy()
    final_yaw = yaw.copy()
    on_target = np.zeros(batch, dtype=bool)
    elapsed_steps = np.full(batch, max_steps, dtype=int)
    engaged = np.zeros(batch, dtype=bool)

    # NaN, а не np.empty: цикл может прерваться раньше max_steps (все
    # кандидаты уже на цели), и неинициализированный хвост попадал бы в
    # диагностическую отрисовку как случайные координаты.
    path = np.full((max_steps, batch, 2), np.nan) if return_path else None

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
        # Товар несёт та лента, на которой он ФИЗИЧЕСКИ находится, а не та,
        # которую он «уже задел». Прежняя редакция брала target_v по липкому
        # флагу engaged (первое касание за весь прогон) — модель считала, что
        # достаточно чиркнуть по товару, и он сам поедет по принимающей
        # дорожке со скоростью 1 м/с. Из-за этого КАЖДЫЙ план выглядел
        # допустимым (вынос 10–18 мм) при углах ковша всего 28–56°, а живой
        # прогон показывал, что коробка вообще не сворачивает: её реальный y
        # уходил −5.030 → −5.112, то есть ПРОЧЬ от дорожки. Переход между
        # лентами обязан быть геометрическим (см. docs/tray_activation_algorithm.md).
        centroid_on_target = _point_in_axis_rect(center, target_full)
        velocity = np.where(centroid_on_target[:, None], target_v, source_v)
        center = center + velocity * dt
        if return_path:
            path[i] = center

        rect_now = _product_polygon(center, yaw, contour)
        reached = max_outside_distance(rect_now, target_full) <= 1e-6
        newly_done = reached & ~on_target
        final_center = np.where(newly_done[:, None], center, final_center)
        final_yaw = np.where(newly_done, yaw, final_yaw)
        elapsed_steps = np.where(newly_done, i, elapsed_steps)
        on_target = on_target | reached
        # Кандидаты, уже достигшие цели, больше не влияют на остановку
        # прогона — но остальные ещё могут дойти позже, продолжаем цикл.
        if on_target.all():
            break

    # Для тех, кто цели не достиг за max_steps — состояние на конец прогона.
    final_center = np.where(on_target[:, None], final_center, center)
    final_yaw = np.where(on_target, final_yaw, yaw)

    source_poly = node.source_polygon
    final_rect = _product_polygon(final_center, final_yaw, contour)
    off_source = max_outside_distance(final_rect, source_poly) > 1e-6
    stuck_junction = (~on_target) & off_source

    if return_path:
        return final_center, final_yaw, on_target, stuck_junction, elapsed_steps, path
    return final_center, final_yaw, on_target, stuck_junction, elapsed_steps


def cost(
    node: SortingNode, center: np.ndarray, yaw: np.ndarray, contour: np.ndarray,
    stuck_junction: np.ndarray, elapsed_steps: np.ndarray, dt: float,
    weights: tuple[float, float, float, float] = (1.0, 50.0, 500.0, 0.05),
) -> tuple[np.ndarray, np.ndarray]:
    """J = w_c·d(center,centerline)² + w_o·D_out + w_j·[застрял в стыке] + w_t·время.

    Лексикографический по духу порядок весов: `w_j ≫ w_o ≫ w_c` — попадание
    всего контура в безопасную зону важнее, чем не зависнуть в стыке между
    лентами важнее, чем точное центрирование (см. план v2, §2.3).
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
    return j, out_area


# --- Планировщик (v3: детерминированный перебор монотонных взмахов) --------


def plan(
    node: SortingNode, product: ProductState,
    max_steps: int | None = None, dt: float | None = None,
    weights: tuple[float, float, float, float] = (1.0, 50.0, 500.0, 0.05),
    feasibility_tol_m: float = 0.02,
    n_start: int = 9, n_omega: int = 4, n_end: int = 3,
    omega_max: float | None = None,
    approach_time_s: float | None = None,
    current_angle: float | None = None,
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
    """
    rest, deploy = node.angle_limits
    # Прогноз стартует из ФАКТИЧЕСКОГО угла ковша, а не из угла покоя:
    # угол шарнира — часть состояния MPC (см. ``TrajectoryParams.phi0``).
    phi0 = float(rest if current_angle is None else current_angle)
    lo_lim, hi_lim = min(rest, deploy), max(rest, deploy)
    phi0 = float(np.clip(phi0, lo_lim, hi_lim))
    span = abs(deploy - rest)
    sign = 1.0 if deploy >= rest else -1.0
    # Остаточный ход от текущего положения — именно его и осталось пройти.
    remaining = abs(deploy - phi0)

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
    d_geom = float(np.linalg.norm(product.contour, axis=1).min()) * 2.0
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
    # обрубятся на середине взмаха.
    sweep_time = motion_time(remaining, omega_max, node.angular_acceleration)
    if approach_time_s is None:
        approach_time_s = sweep_time
    if max_steps is None:
        max_steps = int(np.ceil((approach_time_s + sweep_time + TRAVEL_BUFFER_S) / dt))

    # Сетка: ждать от «прямо сейчас» до момента подхода; скорость от той,
    # что едва успевает пройти остаток хода за время подхода, до максимума
    # привода; конечный угол — от текущего (не трогать ковш вовсе) до упора.
    # Прежняя редакция начинала сетку phi_end с половины полного хода, то
    # есть АЛГОРИТМИЧЕСКИ запрещала малые доводки — это не следовало ни из
    # геометрии, ни из привода.
    t_start_grid = np.linspace(0.0, max(approach_time_s, 0.0), n_start)
    omega_grid = np.linspace(omega_max / n_omega, omega_max, n_omega)
    phi_end_grid = np.linspace(phi0, deploy, n_end)

    T, W, E = np.meshgrid(t_start_grid, omega_grid, phi_end_grid, indexing="ij")
    t_start = T.ravel()
    omega = W.ravel()
    phi_end = E.ravel()

    center, yaw, on_target, stuck, elapsed = rollout(
        node, product, t_start, omega, phi_end, phi0=phi0,
        max_steps=max_steps, dt=dt,
    )
    j, out_area = cost(
        node, center, yaw, product.contour, stuck, elapsed, dt, weights=weights,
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
            phi_end=float(phi_end[i]), phi0=phi0,
        )

    # Допустимость доминирует над стоимостью.
    if is_feasible.any():
        idx = np.flatnonzero(is_feasible)
        best = int(idx[np.argmin(j[idx])])
        return PlanResult(
            params=_params(best), cost=float(j[best]),
            outside_distance_m=float(out_area[best]), feasible=True,
            diagnostics=diagnostics,
        )
    best = int(np.argmin(j))
    return PlanResult(
        params=_params(best), cost=float(j[best]),
        outside_distance_m=float(out_area[best]), feasible=False,
        diagnostics=diagnostics,
    )
