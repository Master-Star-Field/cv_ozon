# Математическая модель реконструкции

Документ фиксирует три sensor pipeline. Основной тракт получает RGB-кадры,
empty-belt references, калибровки и laser height map, сам строит soft masks и
передаёт их в visual hull. Идеальные STL-силуэты сохранены только как baseline.
Экспериментальный mask-free тракт получает RGB без masks/depth. STL используется
только рендером виртуального физического объекта и ground-truth веткой.

## 1. Обозначения и координаты

- мировая точка: $X=(x,y,z)^T$, мм;
- $x$ — вдоль конвейера, $y$ — поперёк, $z$ — вверх;
- плоскость ленты: $z=0$;
- число камер: $M=5$;
- RGB-кадр основной ветки: $I_m(u,v)\in[0,255]^3$;
- бинарный силуэт baseline-ветки: $B_m(u,v)\in\{0,1\}$;
- вероятность foreground baseline-ветки: $P_m^{fg}(u,v)\in(0,1)$;
- карта лазера: $H(x,y)$, `NaN` вне измеренного footprint;
- coarse-шаг: $h=3$ мм; $6$ мм при предварительном AABB size gate;
- fine-шаг: $h_f=1$ мм;
- поверхность задаётся нулевым уровнем неявного поля $F(X)=0$.

Текущие камеры: две боковые горизонтальные, две передние диагональные на 45° и
одна верхняя. Штатная маска имеет размер `1224×1024`, HQ — `2448×2048`.
Лазерная сетка — `0.5×0.5 мм`, HQ — `0.5×0.2 мм`.

## 2. Модель камеры

Используется pinhole-модель без дисторсии. Для камеры $m$:

$$
X_{c,m}=R_mX+t_m,
\qquad
K_m=
\begin{bmatrix}
f_{x,m}&0&c_{x,m}\\
0&f_{y,m}&c_{y,m}\\
0&0&1
\end{bmatrix}.
$$

Проекция:

$$
\lambda
\begin{bmatrix}u\\v\\1\end{bmatrix}
=K_m[R_m\mid t_m]
\begin{bmatrix}X\\1\end{bmatrix},
\quad
u=f_x\frac{X_c}{Z_c}+c_x,
\quad
v=f_y\frac{Y_c}{Z_c}+c_y.
$$

В коде $R_m$ строится из `position`, `look_at`, `up`; ось $+Z_c$ направлена
вперёд. Физические параметры: `2448×2048`, пиксель `3.45 мкм`, фокус `8 мм`.
При уменьшении изображения все $f_x,f_y,c_x,c_y$ масштабируются одинаково.

Источник модели: [OpenCV — Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html).

### 2.1. Что измеряет камера

Физическая камера передаёт только $I_m$. Основной адаптер сравнивает его с
эталоном пустой ленты и оценивает $B_m$ и $P_m^{fg}$; идеальная STL-маска в
этом пути отсутствует. После сегментации обратная проекция пикселя внутри
силуэта задаёт луч допустимых точек, а не одну 3D-точку. Поэтому

$$
B_m(\pi_m(X))=1
$$

означает «точка не исключена камерой», а не «точка занята».

В основном симуляционном пути STL участвует только в RGB-рендере. Сегментатор
получает RGB/background/laser readings. Аналитическое объединение проекций
треугольников применяется лишь в `--camera-input masks` как контрольный
идеальный baseline.

## 3. Модель лазер-профилометра

Линейный профилометр при движении ленты формирует 2.5D-карту верхней поверхности:

$$
H(x,y)=\max\{z:(x,y,z)\in\partial O\}.
$$

Для скорости $v=1000$ мм/с и частоты профилей $f_p=2000$ Гц шаг вдоль
движения:

$$
\Delta x=\frac{v}{f_p}=0.5\text{ мм}.
$$

Непосредственно измеренное облако:

$$
P_L=\{(x_i,y_j,H_{ji})\mid H_{ji}\text{ определено}\}.
$$

В симуляторе $H$ считается ортографическим z-buffer: для каждой ячейки
барицентрически интерполируется $z$ всех обращённых вверх треугольников и
берётся максимум. В реальном тракте эту матрицу заменяет последовательность
профилей с encoder position.

Ограничение принципиальное: одна карта $H$ не наблюдает бок, низ, подрезы и
несколько поверхностей с одинаковыми $(x,y)$.

## 4. Синхронизация

Сейчас все виртуальные датчики читают один `WorldState(t=0)`: синхронизация
идеальная. Для реального конвейера каждое измерение с timestamp $t_s$ должно
быть приведено к $t_{ref}$:

$$
x(t_{ref})=x(t_s)+\int_{t_s}^{t_{ref}}v(\tau)d\tau.
$$

При энкодере используется измеренное перемещение

$$
\Delta x_s=e(t_{ref})-e(t_s),
$$

а не $v\Delta t$. Для профилометра преобразование применяется к каждой строке.
Это требование целевой системы; deskew в текущем симуляторе не реализован.

## 5. Soft silhouette field и Jacobian-нормализация

Для binary fallback строятся два евклидовых distance transform:

$$
D_m^{in}(p)=\operatorname{dist}(p,\{B_m=0\}),
\qquad
D_m^{out}(p)=\operatorname{dist}(p,\{B_m=1\}),
$$

$$
d_m^{px}(p)=D_m^{in}(p)-D_m^{out}(p).
$$

Для soft mask используется logit-поле:

$$
d_m^{px}(p)=\sigma_{px}\log
\frac{P_m^{fg}(p)+\varepsilon}{1-P_m^{fg}(p)+\varepsilon}.
$$

Знак положителен внутри силуэта. В binary fallback используется
`DIST_L2 + DIST_MASK_PRECISE`; выборка в дробном $(u,v)$ билинейная.

Пусть $g_m(X)=d_m^{px}(\pi_m(X))$. Локальная метрическая нормализация
вычисляется по полному Jacobian проекции:

$$
\nabla_Xg_m(X)=J_{\pi_m}(X)^T\nabla_pd_m^{px}(\pi_m(X)),
$$

$$
F_m(X)=\frac{g_m(X)}{\|\nabla_Xg_m(X)\|+\varepsilon}.
$$

Для pinhole-проекции в координатах камеры:

$$
J_\pi=
\begin{bmatrix}
f_x/Z_c&0&-f_xX_c/Z_c^2\\
0&f_y/Z_c&-f_yY_c/Z_c^2
\end{bmatrix}.
$$

Так учитываются $f_x$, $f_y$, глубина и направление границы. Это всё ещё
локальная аппроксимация, а не точное евклидово расстояние до 3D-конуса.
Вне FOV камера ничего не утверждает: $F_m(X)=+\infty$.

Источник distance transform: [OpenCV `distanceTransform`](https://docs.opencv.org/4.x/d7/d1b/group__imgproc__misc.html),
[Felzenszwalb, Huttenlocher, 2012](https://doi.org/10.4086/toc.2012.v008a019).

## 6. Поле лазера и fusion

Поле верхней поверхности:

$$
F_L(x,y,z)=H(x,y)-z.
$$

Оно положительно ниже измеренной поверхности и отрицательно выше неё. Вне
laser footprint значение считается отрицательным: пространство исключено.

Штатный `strict` fusion записывается минимумом:

$$
F(X)=\min\left(F_L(X),F_1(X),\ldots,F_M(X)\right).
$$

Тогда консервативный объём:

$$
V=\{X:F(X)\ge 0\},
\qquad
\partial V\approx\{X:F(X)=0\}.
$$

Это shape-from-silhouette/visual hull, дополнительно обрезанный сверху лазером.
Пересечение силуэтных конусов — стандартная идея visual hull; конкретный минимум
camera SDF и height field — инженерная композиция проекта, не TSDF-интеграция.

Источник visual hull: A. Laurentini, *The Visual Hull Concept for
Silhouette-Based Image Understanding*, PAMI 1994,
[DOI:10.1109/34.273735](https://doi.org/10.1109/34.273735).

Для сравнения с классическим volumetric range fusion: Curless, Levoy,
*A Volumetric Method for Building Complex Models from Range Images*, 1996,
[DOI:10.1145/237170.237269](https://doi.org/10.1145/237170.237269). Текущий код
не реализует их взвешенное TSDF-усреднение, потому что камеры не дают range.

Экспериментальный `robust` fusion требует два camera veto для состояния FREE.
В поле одиночный отрицательный минимум заменяется вторым только если

$$
F_{(1)}<-3\sigma_{(1)},\qquad F_{(2)}\ge0,
$$

где $F_{(1)}\le F_{(2)}$ — две минимальные валидные камеры. На чистом текущем
наборе этот режим ухудшил итог, поэтому default остаётся `strict`.

## 7. Coarse-сетка и evidence semantics

Границы сетки:

$$
[x_{min}-8,x_{max}+8]\times[y_{min}-8,y_{max}+8]
\times[0,\max H+8].
$$

До камер кандидаты задаются экструзией:

$$
C_{ijk}=\mathbf 1[H(x_i,y_j)\text{ определено}]
\mathbf 1[z_k\le H(x_i,y_j)+h].
$$

Камера исключает кандидат, если

$$
F_m(X)<-\tau_m(X),
\qquad
\tau_m(X)=0.75s_m(X),
$$

где $s_m=1/(\|\nabla_Xg_m\|+\varepsilon)$ — локальный масштаб мм/px.

Три состояния:

$$
state(X)=
\begin{cases}
FREE,&\exists m:F_m(X)<-\tau_m\text{ или }X\notin C,\\
OCCUPIED,&X\in C\text{ и }(|F_L|\le h\text{ или }\exists m:|F_m|\le h),\\
UNKNOWN,&\text{иначе}.
\end{cases}
$$

`occ = state != FREE`: UNKNOWN входит в консервативный visual hull, но хранится
отдельно от непосредственно поддержанной поверхности.

В `robust`-режиме первая строка требует не менее двух camera veto. Положительное
$F_L$ под поверхностью создаёт допустимый UNKNOWN-объём, но не OCCUPIED
evidence: лазер непосредственно поддерживает только полосу $|H-z|\le h$ и
free-space над ней.

Диагностическое evidence-поле:

$$
\ell(X)=\operatorname{clip}(-4n_{free}+n_{cam,boundary}+2I_{laser},-10,10).
$$

Важно: `log_odds` сейчас не участвует в вычислении $F$ или `occ`. Это metadata,
а не полноценный Bayesian occupancy filter.

## 8. Извлечение coarse-поверхности

Поле $F$ сэмплируется в центрах coarse-вокселей. Поверхность строится как
изоуровень $F=0$ алгоритмом Marching Cubes с линейной интерполяцией вдоль
рёбер ячейки. Результат:

- `surface_points` — вершины;
- `surface_faces` — треугольники;
- `surface_normals` — нормали поля;
- `points` — центры всех non-FREE вокселей, то есть объёмное, не поверхностное
  облако для совместимости.

Реализация — `skimage.measure.marching_cubes`, по умолчанию вариант Lewiner.
Источники: [Lorensen, Cline, 1987](https://doi.org/10.1145/37401.37422),
[Lewiner et al., 2003](https://doi.org/10.1080/10867651.2003.10487582),
[документация scikit-image](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes).

## 9. Sparse adaptive refinement

Fine-сетка не строится во всём объёме.

1. Для каждой coarse-ячейки $q$ вычисляются

   $$
   F_q^{min}=\min_{a\in corners(q)}F(a),\qquad
   F_q^{max}=\max_{a\in corners(q)}F(a).
   $$

2. Ячейка активна, если

   $$
   F_q^{min}\le0\le F_q^{max}.
   $$

3. Активные ячейки группируются в блоки `8×8×8` coarse-ячеек.
4. Для каждого блока плюс halo $h_f$ поле заново вычисляется из исходных
   силуэтов и $H$ с шагом $h_f=1$ мм.
5. Локальный Marching Cubes строит треугольники. Блоку принадлежат треугольники,
   центроид которых лежит в его core; это убирает дубли halo.
6. Совпадающие вершины сшиваются. Компоненты площадью меньше $4h_f^2$
   удаляются.

Число online-блоков ограничено 120, offline — 2500. Если бюджет превышен,
остается coarse mesh. Это универсальный latency guard, не shape prior.

## 10. Uncertainty, confidence и источник поверхности

Для camera boundary хранится приближённая метрическая ошибка

$$
\sigma_m(X)=\sqrt{(\sigma_{px}s_m(X))^2+\sigma_{calib}^2}.
$$

Для laser-supported точки используется $\sigma_L$. У вершины Marching Cubes
берётся uncertainty ближайшего coarse-вокселя. Это first-order оценка: полной
covariance intrinsics/extrinsics и model discrepancy в ней пока нет.

Для вершины берётся ближайший coarse voxel. Пусть $b$ — число камер, чья
граница не дальше $h$, $l\in\{0,1\}$ — попадание в laser band. Тогда

$$
c_{cam}=\operatorname{clip}(b/2,0,1),
\qquad
c_{evidence}=\operatorname{clip}(0.65c_{cam}+0.35l,0,1),
$$

$$
c=c_{evidence}\exp(-\sigma_m/h).
$$

`surface_source` кодирует envelope/camera/laser/both. Это инженерная оценка
поддержки, не статистически откалиброванная вероятность правильности.

## 11. Taubin smoothing

Опционально после Marching Cubes применяется Taubin low-pass smoothing.
По умолчанию `taubin_iterations=0`: фильтр улучшает вид сетки, но не добавляет
измерений и может менять сечения.

Источник: G. Taubin, *A Signal Processing Approach to Fair Surface Design*,
SIGGRAPH 1995, [DOI:10.1145/218380.218473](https://doi.org/10.1145/218380.218473).

## 12. Габариты

Из карты высот:

$$
d_x=x_{last}-x_{first}+\Delta x,
\quad
d_y=y_{last}-y_{first}+\Delta y,
\quad
d_z=\max H.
$$

OBB вычисляется по `surface_points` через `trimesh.bounds.oriented_bounds`.
Мировой AABB лазера сохраняется для диагностики. Категория определяется по OBB,
чтобы один товар не менял B/C при yaw/roll; C имеет приоритет, после неё
круглость не влияет на маршрут.

## 13. Online policy и сложность

`off`: coarse reconstruction и оценка. `always`: fine refinement сразу.
`auto`: fine запускается, только если объект не C, coarse-решение отрицательное и

$$
K_{max}\ge0.8-0.05=0.75.
$$

Основная coarse-стоимость:

$$
T_{coarse}=O(MN_c)+O(N_g)+O(N_{mc}),
$$

где $N_c$ — число кандидатов экструзии, $N_g$ — число узлов сетки,
$N_{mc}$ — просмотренные MC-ячейки. Память dense grid:

$$
O(n_xn_yn_z).
$$

Adaptive-стоимость:

$$
T_{fine}=O(MN_f)+O(N_{mc,f}),
$$

где $N_f$ содержит только выбранные surface blocks. Гарантии `1.5 с при любых
габаритах` нет: её заменяют габаритный short-circuit и block budget.

## 14. Что алгоритм гарантирует и чего не гарантирует

Гарантируется относительно входных масок и карты высот:

- в штатном strict-режиме точка, противоречащая валидному силуэту, становится
  FREE; в robust-режиме нужны два veto;
- поверхность не поднимается выше $H$;
- out-of-FOV не трактуется как FREE;
- UNKNOWN не маркируется как прямое измерение.

Не гарантируется:

- восстановление скрытых вогнутостей, низа и подрезов;
- истинная поверхность внутри visual hull;
- метрически точный 3D SDF от силуэтов;
- устойчивость к ошибкам extrinsics, сегментации и deskew — они пока не
  моделируются полноценно;
- статистическая калибровка `surface_confidence`.

Не реализованы два пункта полного Variant A: joint refinement extrinsics и
sparse coarse voxel hash/octree. Fine refinement уже sparse block-based, но
глобальная coarse-сетка остаётся dense. В симуляции extrinsics точны по
построению; реальный refinement требует калибровочных/edge correspondences и
не должен оптимизироваться только по неоднозначному visual hull.

## 15. Соответствие формулам и коду

| Блок | Реализация |
|---|---|
| Камеры и $P=K[R|t]$ | `simcv/sensors/camera.py` |
| Лазерная $H(x,y)$ | `simcv/sensors/laser.py` |
| SDF, fusion, evidence grid | `simcv/reconstruct.py` |
| Sparse fine field | `simcv/reconstruction/adaptive.py` |
| Online gate | `simcv/pipeline.py` |
| AABB, OBB и признаки формы | `simcv/estimate.py` |
| Позы и pose benchmark | `simcv/poses.py`, `scripts/benchmarks/poses.py` |

## 16. Статус Variant A

| Пункт | Статус |
|---|---|
| Soft foreground probability | Реализован API и fusion; симулятор пока выводит probability из идеальной binary mask |
| Jacobian-normalized camera distance | Реализован |
| Robust consensus | Реализован как A/B-режим, но не default: `46/55` против strict `48/55` |
| FREE / UNKNOWN / OCCUPIED под laser height | Реализовано; область под $H$ не считается прямым OCCUPIED evidence |
| Uncertainty в миллиметрах | Реализована first-order оценка pixel+calibration+laser |
| Joint extrinsics refinement | Не реализован; нужны реальные correspondences/calibration target |
| Sparse volume | Fine-стадия sparse; coarse grid пока dense |

## 17. Экспериментальный mask-free RGB-MVS тракт

Эта ветка не использует величины $B_m$ и $P_m^{fg}$ из разделов 5–10.
`RGBReading` содержит только $I_m$, $K_m$, $[R_m|t_m]$ и положение камеры.

### 17.1. Plane sweep

Для reference-камеры выбираются гипотезы глубины $d_k$, равномерные по
обратной глубине. Плоскость $Z_c=d_k$ переносится в source-камеру гомографией

$$
H_{s\leftarrow r}(d_k)=
K_s\left(R_{sr}+\frac{t_{sr}e_3^T}{d_k}\right)K_r^{-1}.
$$

Сравниваются локально нормализованная яркость и градиенты. Для пикселя $p$

$$
C(p,d_k)=\min_{s\in\mathcal S_r}
\operatorname{box}_{5\times5}
\left\|\phi(I_r)(p)-
\phi(I_s)\left(H_{s\leftarrow r}(d_k)p\right)\right\|_1.
$$

Гипотеза обязана давать мировую точку внутри измеримого laser envelope:

$$
0<z(X(p,d_k))\le H(x,y)+3\text{ мм}.
$$

Это геометрическое ограничение от профилометра, а не сегментация изображения.
Depth принимается по photometric cost, локальной текстуре и разнице между
лучшей и второй гипотезами. Затем 3D-точка должна согласоваться хотя бы с одной
другой depth map:

$$
|D_s(\pi_s(X))-Z_s(X)|
\le\max(8\text{ мм},0.025Z_s(X)).
$$

### 17.2. Depth-space fusion

Измерение $D_m(p)$ освобождает участок луча перед первой наблюдённой
поверхностью. Для grid point $X$:

$$
G_m(X)=Z_m(X)-D_m(\pi_m(X)).
$$

$G_m<0$ означает измеренное свободное пространство, $G_m\ge0$ — неизвестную
область за поверхностью. Невалидный depth-пиксель ничего не утверждает и
эквивалентен $+\infty$. Итоговое поле:

$$
F_{MVS}(X)=\min\left(
H(x,y)-z,\ z,\ G_1(X),\ldots,G_M(X)
\right).
$$

Здесь $z$ замыкает объём плоскостью конвейера. Состояния задаются как

$$
F_{MVS}<0\Rightarrow FREE,
\qquad
F_{MVS}\ge0\Rightarrow UNKNOWN,
$$

а узкая полоса около измеренного depth или $H$ получает `OCCUPIED` evidence.
Нулевой уровень извлекается Marching Cubes. Малые holes depth map расширяются
не более чем на 2 пикселя nearest-neighbour; глобального inpainting и
foreground segmentation нет.

### 17.3. Физическое ограничение

Пассивный MVS не восстанавливает надёжную глубину на однотонных, прозрачных,
зеркальных и повторяющихся поверхностях. Виртуальный RGB-сенсор использует
детерминированную view-invariant текстуру, чтобы тестировать геометрию
алгоритма. При зафиксированном наборе оборудования реальный тракт может
рассчитывать только на естественную текстуру товара и управляемое обычное
освещение. Проектор активного паттерна улучшил бы наблюдаемость, но в текущую
конфигурацию не входит и здесь не предполагается.

### 17.4. Измеренный статус

На natural-позе 11 текущих STL mask-free depth fusion определяет `10/11`
категорий; цилиндр с четырьмя продольными балками остаётся B вместо D. Средний
F-score поверхности@5 мм около `0.14`, поэтому итог категории пока заметно
сильнее качества полного меша. Legacy strict mask baseline нужен для контроля:
его нельзя удалять до того, как RGB-MVS обгонит его и по pose-suite, и по
surface metrics.

На пяти позах каждого товара mask-free ветка получила `38/55`, средний
F-score@5 мм `0.122`, core mean/p95/max `1.50/2.91/4.11 с`. Legacy strict на
тех же 55 сценариях: `48/55` и F-score `0.465`. Основные потери mask-free
ветки возникают при поворотах круглых объектов и от неполных/ложных passive
stereo depth maps; это не исправляется одним уменьшением voxel step.

| Mask-free блок | Реализация |
|---|---|
| Виртуальный RGB без mask/depth | `simcv/sensors/rgb.py` |
| Plane sweep и cross-view check | `simcv/reconstruction/multiview.py` |
| Depth free-space fusion | `reconstruct_from_depth_constraints()` |
| CLI-переключение | `--camera-input rgb-mvs|masks` |

## 18. Основной RGB-сегментатор без доступа к STL

Для камеры $m$ хранятся текущий кадр $I_m$ и калибровочный кадр пустой ленты
$I_m^{bg}$. Небольшой drift экспозиции оценивается по пикселям вне laser ROI:

$$
b_m=\operatorname{median}_{p\notin ROI_m}
\left(I_m(p)-I_m^{bg}(p)\right),
\qquad
\tilde I_m=I_m-b_m.
$$

В Lab-пространстве вычисляется object-agnostic change score

$$
S_c(p)=\sqrt{
0.35(\Delta L)^2+(\Delta a)^2+(\Delta b)^2
},
$$

к которому добавляется ограниченная разность градиентов яркости:

$$
S(p)=S_c(p)+\min\left(
0.1\|\nabla Y_m-\nabla Y_m^{bg}\|,18
\right).
$$

### 18.1. Laser ROI и страховка малоконтрастных товаров

Каждая измеренная laser-точка $(x_i,y_j,H_{ij})$ и её основание
$(x_i,y_j,0)$ проецируются в камеру. Их выпуклая оболочка с запасом 10 px
задаёт $ROI_m$. Проекции верхних точек являются достоверными foreground seeds.
Проекции вертикальных отрезков

$$
\{(x_i,y_j,z):0\le z\le H_{ij}\}
$$

образуют консервативный `laser_column_prior`. Он не является STL-маской: это
проекция непосредственно измеренной 2.5D-карты. Если RGB-маска занимает меньше
65% площади этого prior, prior добавляется к маске вместо разрушительного
пустого силуэта.

### 18.2. Тени и GrabCut

Пиксель считается кандидатом тени, если его яркость уменьшилась, но hue/chroma
почти не изменились. Shadow suppression не применяется внутри измеренного
laser-column prior. Далее GrabCut получает:

- `sure background` вне laser ROI;
- `sure foreground` из сильного RGB change и laser surface seeds;
- `probable foreground` при $S\ge0.6\tau$;
- `probable background` в остальной ROI.

После двух итераций выполняются opening/closing, фильтр малых компонент и soft
boundary через signed distance:

$$
P_m^{fg}(p)=\sigma\left(
\frac{D_m^{in}(p)-D_m^{out}(p)}{\sigma_{seg}}
\right),
\qquad \sigma_{seg}=5\text{ px}.
$$

Полученные `SilhouetteReading` поступают в формулы разделов 5–13 без изменений.

### 18.3. Реалистичность симулятора и статус

RGB-рендер моделирует неоднородную матовую ленту, несколько материалов товара,
локальную текстуру/этикетку, два источника света, тени, виньетирование, sensor
noise и frame-to-frame drift экспозиции. Пока не моделируются прозрачность,
motion blur, rolling shutter, загрязнение объектива и физически точный BRDF.

На 11 STL в natural-позе без sensor noise получено `11/11` категорий. На пяти
позах каждого товара: `45/55`, средний surface F-score@5 мм `0.315`; ideal-mask
baseline даёт `48/55` и `0.465`. Следовательно, RGB-сегментация уже близка к
идеальному baseline по категориям, но разрыв по поверхности остаётся.

| Блок | Реализация |
|---|---|
| RGB и empty-belt renderer | `simcv/sensors/rgb.py` |
| Background/laser segmentation | `simcv/segmentation/background.py` |
| Оркестрация | `camera_input="rgb-segmented"` |
| Mask IoU benchmark | `scripts/benchmarks/segmentation.py` |
| Pose benchmark | `scripts/benchmarks/poses.py --camera-input rgb-segmented` |
