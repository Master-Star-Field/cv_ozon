r"""Projected-Kinematic модель движения товара: одна выпуклая задача на шаг.

Заменяет набор эвристик (``centroid switch`` + ``MTV`` + ``k_rot``) одной
строго определённой вариационной задачей на скорость твёрдого тела:

.. math::
    \min_{\xi\in\mathbb R^3}\ \frac12\sum_j\int_{P(q)\cap B_j}
        \bigl\|A(p)\xi-v_j\bigr\|^2\,dA

при односторонних ограничениях непроникновения ковша

.. math::
    g_i+\Delta t\,n_i^{T}\bigl(A(p_i)\xi-v_{tray}(p_i)\bigr)\ \ge\ 0,

где :math:`\xi=(v_x,v_y,\dot\psi)` — planar twist товара, а

.. math::
    A(p)=\begin{bmatrix}1&0&-(p_y-c_y)\\0&1&p_x-c_x\end{bmatrix}.

Почему одна задача, а не две операции
-------------------------------------
Соблазн посчитать сначала «свободный твист от лент», а потом «спроецировать
его на контактные ограничения» — это два эвристических шага. Математически
это ОДНА задача: после раскрытия интеграла получается
:math:`\min \frac12\xi^{T}H\xi-b^{T}\xi` при :math:`C\xi\ge d`, и контактные
ограничения меняют решение сами. Один механизм отвечает сразу за: исходную
ленту, принимающую ленту, нахождение на обеих одновременно, естественный
разворот на стыке, контакт с ковшом, разворот от эксцентричного контакта и
несколько одновременных контактов.

Чего здесь принципиально НЕТ: масс, коэффициентов трения, ``k_rot``,
``response_gain``, переключения скорости по флагу, подобранных гейнов.
Единственное неявное допущение — равномерное распределение опорной реакции
по площади контакта с полотном (интеграл берётся по площади с единичным
весом). Это квазистатический surrogate, а не точная механика; его
пригодность проверяется одношаговым sysid против Webots, а НЕ подгонкой
коэффициентов. Если модель не проходит проверку — она отвергается целиком,
а не дополняется множителями.

Когда footprint на короткое время целиком оказывается в геометрическом
зазоре между полотнами, квазистатическая цель от лент исчезает. В этом
режиме состояние обязано содержать предыдущий planar twist: свободная
динамика продолжает именно его, а контакт с ковшом проецирует его на те же
односторонние ограничения. Без скорости в состоянии движение в зазоре
математически не определено.

Интегралы берутся аналитически по многоугольнику пересечения (формулы
моментов площади), поэтому сэмплирование footprint не нужно и стохастики в
модели нет вовсе.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from . import poly2d
from .geometry import wrap_angle

_EPS = float(np.finfo(float).eps)


# --- Базовая 2D-геометрия ---------------------------------------------------


def cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def ensure_ccw(poly: np.ndarray) -> np.ndarray:
    """Вернуть полигон с обходом против часовой стрелки."""
    poly = np.asarray(poly, dtype=float)
    x, y = poly[:, 0], poly[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return poly[::-1].copy() if area2 < 0.0 else poly.copy()


rotate_polygon = poly2d.rotate_polygon


def product_polygon(contour_local: np.ndarray, pose: "Pose2D") -> np.ndarray:
    return poly2d.product_polygon(contour_local, (pose.x, pose.y), pose.yaw)


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class KinematicState:
    """Полное состояние локальной кинематической модели.

    ``twist`` хранит ``(vx, vy, yaw_rate)`` в мировой системе. Он нужен не
    как память внутри модели, а как явная часть входа: если товар на шаг
    потерял площадь опоры на всех полотнах, единственное непротиворечивое
    продолжение первого порядка — сохранить входную скорость.
    """

    pose: Pose2D
    twist: tuple[float, float, float]

    def twist_array(self) -> np.ndarray:
        twist = np.asarray(self.twist, dtype=float)
        if twist.shape != (3,) or not np.all(np.isfinite(twist)):
            raise ValueError("twist должен содержать три конечных числа")
        return twist


@dataclass(frozen=True)
class BeltRegion:
    """Полотно конвейера: произвольный выпуклый полигон + скорость поверхности.

    ``centerline`` используется только терминальным качеством (насколько
    товар отцентрован), в динамику не входит.
    """

    polygon: np.ndarray          # (N,2) выпуклый, мировые координаты
    velocity: np.ndarray         # (2,) м/с, мировые
    centerline: np.ndarray       # (K,2) полилиния, мировые


# --- Пересечение выпуклых полигонов (Сазерленд–Ходжман) ---------------------


def _line_intersection(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r, s = p2 - p1, b - a
    denom = cross2(r, s)
    if abs(denom) <= _EPS:
        return p2.copy()
    t = cross2(a - p1, s) / denom
    return p1 + t * r


def convex_intersection(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Пересечение двух ВЫПУКЛЫХ полигонов. Пустое -> массив (0,2)."""
    output = list(ensure_ccw(subject))
    clipper = ensure_ccw(clipper)
    for i in range(len(clipper)):
        if not output:
            break
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        edge = b - a
        prev = output[-1]
        prev_inside = cross2(edge, prev - a) >= 0.0
        new_out: list[np.ndarray] = []
        for cur in output:
            cur_inside = cross2(edge, cur - a) >= 0.0
            if cur_inside:
                if not prev_inside:
                    new_out.append(_line_intersection(prev, cur, a, b))
                new_out.append(cur)
            elif prev_inside:
                new_out.append(_line_intersection(prev, cur, a, b))
            prev, prev_inside = cur, cur_inside
        output = new_out
    if len(output) < 3:
        return np.empty((0, 2), dtype=float)
    return ensure_ccw(np.asarray(output, dtype=float))


# --- Моменты площади (аналитически, без сэмплирования) ----------------------


@dataclass(frozen=True)
class AreaMoments:
    area: float     # ∫dA
    mx: float       # ∫(x-cx)dA
    my: float       # ∫(y-cy)dA
    polar: float    # ∫[(x-cx)²+(y-cy)²]dA


def polygon_area_moments(poly_world: np.ndarray, origin: np.ndarray) -> AreaMoments:
    """Моменты площади многоугольника относительно ``origin``."""
    if len(poly_world) < 3:
        return AreaMoments(0.0, 0.0, 0.0, 0.0)
    poly = ensure_ccw(poly_world) - np.asarray(origin, dtype=float)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    cross = x0 * y1 - x1 * y0
    area = 0.5 * float(np.sum(cross))
    if area <= 0.0:
        return AreaMoments(0.0, 0.0, 0.0, 0.0)
    mx = float(np.sum((x0 + x1) * cross)) / 6.0
    my = float(np.sum((y0 + y1) * cross)) / 6.0
    int_x2 = float(np.sum((x0 * x0 + x0 * x1 + x1 * x1) * cross)) / 12.0
    int_y2 = float(np.sum((y0 * y0 + y0 * y1 + y1 * y1) * cross)) / 12.0
    return AreaMoments(area=area, mx=mx, my=my, polar=int_x2 + int_y2)


def belt_quadratic(
    product_world: np.ndarray, center: np.ndarray, belts,
    unsupported_twist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Квадратичная форма :math:`\frac12\xi^{T}H\xi-b^{T}\xi` от всех полотен.

    Вывод: :math:`A(p)\xi=(v_x-\omega r_y,\ v_y+\omega r_x)`, где
    :math:`r=p-c`. Раскрывая :math:`\int\|A\xi-v_j\|^2`, квадратичная часть
    даёт

    .. math::
        H_S=\begin{bmatrix}A&0&-m_y\\0&A&m_x\\-m_y&m_x&I\end{bmatrix},

    а линейная — :math:`b_S=(A v_x,\ A v_y,\ -m_y v_x+m_x v_y)`.
    """
    H = np.zeros((3, 3), dtype=float)
    b = np.zeros(3, dtype=float)
    total_area = 0.0
    for belt in belts:
        overlap = convex_intersection(product_world, belt.polygon)
        if len(overlap) < 3:
            continue
        m = polygon_area_moments(overlap, center)
        if m.area <= 0.0:
            continue
        vx, vy = np.asarray(belt.velocity, dtype=float)
        H += np.array([
            [m.area, 0.0, -m.my],
            [0.0, m.area, m.mx],
            [-m.my, m.mx, m.polar],
        ])
        b += np.array([m.area * vx, m.area * vy, -m.my * vx + m.mx * vy])
        total_area += m.area
    if total_area <= 0.0:
        if unsupported_twist is None:
            raise ValueError(
                "товар не опирается ни на одно полотно; "
                "для шага в зазоре требуется входной twist"
            )
        # В зазоре сохраняем входной twist в естественной метрике твёрдого
        # footprint. Эта квадратичная форма — интеграл ||A(p)(xi-xi0)||² по
        # площади товара; она не вводит ни массу, ни подбираемый коэффициент.
        m = polygon_area_moments(product_world, center)
        if m.area <= 0.0:
            raise ValueError("контур товара имеет нулевую площадь")
        H = np.array([
            [m.area, 0.0, -m.my],
            [0.0, m.area, m.mx],
            [-m.my, m.mx, m.polar],
        ])
        twist = np.asarray(unsupported_twist, dtype=float)
        if twist.shape != (3,) or not np.all(np.isfinite(twist)):
            raise ValueError("unsupported_twist должен содержать три конечных числа")
        b = H @ twist
    return H, b


# --- Зазор между выпуклыми полигонами ---------------------------------------


def _segment_distance(p1, p2, q1, q2) -> tuple[float, np.ndarray, np.ndarray]:
    """Минимальное расстояние между отрезками + ближайшие точки."""
    d1, d2 = p2 - p1, q2 - q1
    r = p1 - q1
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    if a <= _EPS and e <= _EPS:
        return float(np.linalg.norm(r)), p1, q1
    if a <= _EPS:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= _EPS:
            t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
        else:
            bb = float(d1 @ d2)
            denom = a * e - bb * bb
            s = float(np.clip((bb * f - c * e) / denom, 0.0, 1.0)) if denom > _EPS else 0.0
            t = (bb * s + f) / e
            if t < 0.0:
                t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t, s = 1.0, float(np.clip((bb - c) / a, 0.0, 1.0))
    cp1, cp2 = p1 + s * d1, q1 + t * d2
    return float(np.linalg.norm(cp1 - cp2)), cp1, cp2


_edge_normals = poly2d.edge_normals


def signed_polygon_gap(product: np.ndarray, tray: np.ndarray):
    """Знаковый зазор между выпуклыми полигонами.

    Возвращает ``(gap, normal, p_product, p_tray)``:
    ``gap>0`` — разделены (обычное евклидово расстояние),
    ``gap<0`` — проникновение (глубина по SAT),
    ``normal`` направлена ОТ ковша К товару.
    """
    product = ensure_ccw(product)
    tray = ensure_ccw(tray)

    axes = np.vstack([_edge_normals(product), _edge_normals(tray)])
    axes = axes[np.linalg.norm(axes, axis=1) > 0.5]
    if not len(axes):
        raise ValueError("полигон контакта не содержит рёбер ненулевой длины")
    proj_p = product @ axes.T          # (Np, A)
    proj_t = tray @ axes.T             # (Nt, A)
    p_min, p_max = proj_p.min(axis=0), proj_p.max(axis=0)
    t_min, t_max = proj_t.min(axis=0), proj_t.max(axis=0)

    # Для каждой оси есть два способа разнести интервалы: сдвинуть товар в
    # +axis на (t_max-p_min) либо в -axis на (p_max-t_min). Минимум этих
    # величин и есть SAT translation depth. Длина пересечения интервалов
    # совпадает с ним только при частичном перекрытии и неверна при полном
    # вложении одного полигона в другой.
    move_positive = t_max - p_min
    move_negative = p_max - t_min
    projection_scale = 1.0 + float(max(
        np.max(np.abs(proj_p)), np.max(np.abs(proj_t)),
    ))
    sat_tol = 64.0 * _EPS * projection_scale
    separated = (move_positive < -sat_tol) | (move_negative < -sat_tol)

    if not np.any(separated):
        choices = np.stack([move_positive, move_negative], axis=1)
        flat = int(np.argmin(choices))
        k, direction = np.unravel_index(flat, choices.shape)
        axis = axes[k].copy() if direction == 0 else -axes[k].copy()
        depth = max(0.0, float(choices[k, direction]))

        # При симметричном вложении обе стороны равноценны. Фиксируем знак
        # детерминированно, чтобы он не зависел от порядка вершин.
        if abs(float(move_positive[k] - move_negative[k])) <= sat_tol:
            delta_center = product.mean(axis=0) - tray.mean(axis=0)
            projection = float(delta_center @ axis)
            if projection < -sat_tol:
                axis = -axis
            elif abs(projection) <= sat_tol:
                nz = np.flatnonzero(np.abs(axis) > sat_tol)
                if len(nz) and axis[nz[0]] < 0.0:
                    axis = -axis

        p_prod = product[int(np.argmin(product @ axis))]
        p_tray = tray[int(np.argmax(tray @ axis))]
        # depth == 0 — настоящее касание. Нормаль при этом уже получена из
        # SAT, поэтому не требуется произвольный fallback [1, 0].
        return -depth, axis, p_prod, p_tray

    # Разделены: истинное расстояние между рёбрами.
    best = (math.inf, None, None)
    for i in range(len(product)):
        a1, a2 = product[i], product[(i + 1) % len(product)]
        for j in range(len(tray)):
            b1, b2 = tray[j], tray[(j + 1) % len(tray)]
            dist, cp_p, cp_t = _segment_distance(a1, a2, b1, b2)
            if dist < best[0]:
                best = (dist, cp_p, cp_t)
    gap, p_prod, p_tray = best
    delta = p_prod - p_tray
    n = float(np.linalg.norm(delta))
    if n > 1e-12:
        normal = delta / n
    else:
        # Численно вырожденное касание должно было попасть в SAT-ветку.
        # Этот fallback сохраняет правильную ориентацию по центрам и нужен
        # только для погрешности ближайших точек порядка machine epsilon.
        delta_center = product.mean(axis=0) - tray.mean(axis=0)
        center_norm = float(np.linalg.norm(delta_center))
        normal = (
            delta_center / center_norm if center_norm > 1e-12
            else np.array([1.0, 0.0])
        )
    return float(gap), normal, p_prod, p_tray


# --- Контактные ограничения --------------------------------------------------


def point_twist_jacobian(p: np.ndarray, center: np.ndarray) -> np.ndarray:
    rx, ry = np.asarray(p, dtype=float) - np.asarray(center, dtype=float)
    return np.array([[1.0, 0.0, -ry], [0.0, 1.0, rx]])


def tray_point_velocity(p: np.ndarray, pivot: np.ndarray, tray_omega: float) -> np.ndarray:
    r = np.asarray(p, dtype=float) - np.asarray(pivot, dtype=float)
    return float(tray_omega) * np.array([-r[1], r[0]])


def contact_constraint(
    *, gap: float, normal: np.ndarray, p_product: np.ndarray, p_tray: np.ndarray,
    center: np.ndarray, pivot: np.ndarray, tray_omega: float, dt: float,
) -> tuple[np.ndarray, float]:
    r"""Линейное ограничение непроникновения :math:`a^{T}\xi\ge rhs`.

    Из :math:`g+\Delta t\,n^{T}(A\xi-v_{tray})\ge0` следует
    :math:`n^{T}A\xi\ge n^{T}v_{tray}-g/\Delta t`.
    """
    jac = point_twist_jacobian(p_product, center)
    v_tray = tray_point_velocity(p_tray, pivot, tray_omega)
    a = jac.T @ np.asarray(normal, dtype=float)
    rhs = float(np.asarray(normal, dtype=float) @ v_tray) - gap / dt
    return a, rhs


# --- Решение QP (3 переменные, активные множества) --------------------------


def solve_velocity_qp(
    H: np.ndarray, b: np.ndarray, C: np.ndarray, d: np.ndarray,
) -> np.ndarray:
    r"""Решить :math:`\min\frac12\xi^{T}H\xi-b^{T}\xi` при :math:`C\xi\ge d`.

    Размерность 3, поэтому оптимум определяется не более чем тремя линейно
    независимыми активными ограничениями — их можно перебрать точно. Это не
    эвристический поиск, а полное перечисление активных множеств выпуклой QP.
    """
    H = np.asarray(H, dtype=float)
    b = np.asarray(b, dtype=float)
    xi_free = np.linalg.solve(H, b)
    if C is None or len(C) == 0:
        return xi_free

    C = np.atleast_2d(np.asarray(C, dtype=float))
    d = np.atleast_1d(np.asarray(d, dtype=float))

    scale = 1.0 + float(
        np.linalg.norm(H) + np.linalg.norm(b) + np.linalg.norm(C) + np.linalg.norm(d)
    )
    tol = math.sqrt(_EPS) * scale

    if np.all(C @ xi_free >= d - tol):
        return xi_free

    best_x, best_obj = None, math.inf
    m = C.shape[0]
    for k in range(1, min(3, m) + 1):
        for ids in combinations(range(m), k):
            idx = np.asarray(ids, dtype=int)
            Ca, da = C[idx], d[idx]
            kkt = np.block([[H, -Ca.T], [Ca, np.zeros((k, k))]])
            rhs = np.concatenate([b, da])
            try:
                sol = np.linalg.solve(kkt, rhs)
            except np.linalg.LinAlgError:
                continue
            xi, lam = sol[:3], sol[3:]
            if np.any(lam < -tol):          # множители Лагранжа >= 0
                continue
            if np.any(C @ xi < d - tol):    # допустимость
                continue
            obj = 0.5 * float(xi @ H @ xi) - float(b @ xi)
            if obj < best_obj:
                best_obj, best_x = obj, xi
    if best_x is None:
        raise ValueError("QP на скорость товара неразрешима")
    return best_x


# --- Модель ------------------------------------------------------------------


@dataclass(frozen=True)
class KinematicNode:
    """Геометрия узла сортировки без осевых допущений.

    Полотна — произвольные выпуклые полигоны со своими векторами скорости,
    ковш — точное выпуклое разбиение реального силуэта. Повернув всю
    установку на произвольный угол, менять в модели нечего.
    """

    belts: tuple[BeltRegion, ...]
    source_index: int
    target_index: int
    tray_pivot: np.ndarray
    tray_parts_local: tuple[np.ndarray, ...]
    angle_limits: tuple[float, float]

    @property
    def source(self) -> BeltRegion:
        return self.belts[self.source_index]

    @property
    def target(self) -> BeltRegion:
        return self.belts[self.target_index]


class ProjectedKinematicModel:
    """Одна выпуклая задача на шаг: полотна задают цель, ковш — ограничения."""

    name = "projected_kinematic"

    def step_state(
        self, node: KinematicNode, contour: np.ndarray, state: KinematicState,
        tray_angle: float, tray_omega: float, dt: float,
    ) -> KinematicState:
        """Выполнить шаг с явным входным и выходным planar twist.

        Этот метод является полным контрактом модели. Совместимый ``step``
        ниже возвращает только позу и пригоден для старых потребителей, пока
        товар имеет опору на полотно.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt должен быть положительным конечным числом")

        pose = state.pose
        center = np.array([pose.x, pose.y], dtype=float)
        prod_world = product_polygon(contour, pose)

        H, b = belt_quadratic(
            prod_world, center, node.belts,
            unsupported_twist=state.twist_array(),
        )

        rows: list[np.ndarray] = []
        rhs: list[float] = []
        for part_local in node.tray_parts_local:
            tray_world = rotate_polygon(part_local, node.tray_pivot, tray_angle)
            gap, normal, p_prod, p_tray = signed_polygon_gap(prod_world, tray_world)
            # Ограничение неактивно, если зазор физически нельзя закрыть за
            # шаг: это точная оценка (относительная скорость ограничена),
            # а не подобранный порог.
            reach = (abs(tray_omega) * _max_radius(tray_world, node.tray_pivot)
                     + _max_speed(node.belts)) * dt
            if gap > reach:
                continue
            a, r = contact_constraint(
                gap=gap, normal=normal, p_product=p_prod, p_tray=p_tray,
                center=center, pivot=np.asarray(node.tray_pivot, dtype=float),
                tray_omega=tray_omega, dt=dt,
            )
            rows.append(a)
            rhs.append(r)

        C = np.asarray(rows, dtype=float) if rows else np.empty((0, 3))
        d = np.asarray(rhs, dtype=float) if rhs else np.empty((0,))
        xi = solve_velocity_qp(H, b, C, d)

        next_pose = Pose2D(
            x=pose.x + dt * float(xi[0]),
            y=pose.y + dt * float(xi[1]),
            yaw=wrap_angle(pose.yaw + dt * float(xi[2])),
        )
        return KinematicState(
            pose=next_pose,
            twist=(float(xi[0]), float(xi[1]), float(xi[2])),
        )

    def step(
        self, node: KinematicNode, contour: np.ndarray, pose: Pose2D,
        tray_angle: float, tray_omega: float, dt: float,
        initial_twist: np.ndarray | None = None,
    ) -> Pose2D:
        """Совместимый одношаговый API, возвращающий только позу.

        Для последовательного rollout следует передавать ``initial_twist``
        из предыдущего шага либо пользоваться ``step_state``. Если старый
        потребитель его не передал, первым приближением считается скорость
        исходного полотна; на шагах с площадью опоры это значение не влияет
        на решение QP.
        """
        if initial_twist is None:
            source_v = np.asarray(node.source.velocity, dtype=float)
            initial_twist = np.array([source_v[0], source_v[1], 0.0])
        state = KinematicState(
            pose=pose,
            twist=tuple(float(v) for v in np.asarray(initial_twist, dtype=float)),
        )
        return self.step_state(
            node, contour, state, tray_angle, tray_omega, dt,
        ).pose


def _max_radius(poly: np.ndarray, pivot) -> float:
    return float(np.linalg.norm(np.asarray(poly) - np.asarray(pivot), axis=1).max())


def _max_speed(belts) -> float:
    return float(max(np.linalg.norm(np.asarray(b.velocity)) for b in belts))
