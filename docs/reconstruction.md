# Реконструкция из текущих камер и лазера

Документ описывает фактически реализованный pipeline. Продольная камера,
RGB-D, structured light и доступ к STL после стадии виртуальных датчиков не
используются.

Полный вывод формул и границы применимости вынесены в
[reconstruction_math.md](reconstruction_math.md), алгоритмы круглых сечений —
в [section_algorithms.md](section_algorithms.md).

## 1. Координаты и данные

Все расстояния задаются в миллиметрах:

- X — вдоль движения конвейера;
- Y — поперёк ленты;
- Z — вверх;
- лента — плоскость `z=0`;
- скорость — `1000 мм/с`.

В симуляции STL сначала укладывается на ленту и центрируется. Затем он доступен
только реализациям `Sensor.capture()`:

```text
STL ─→ virtual cameras ─→ RGBReading ─→ background segmenter ─┐
  └─→ virtual laser  ─→ HeightmapReading ────────────────────┼─→ inference
  └─────────────────────────────────────────┘
                 отдельная ветка ground truth
```

Production default начинается с `RGBReading` и `HeightmapReading` и извлекает
soft masks без доступа к STL. `--camera-input masks` оставлен как идеальный
baseline, `rgb-mvs` — как неудачный эксперимент без сегментации.

## 2. Камеры

Текущая конфигурация `new`:

- две низкие горизонтальные боковые камеры;
- две передние диагональные камеры под 45°;
- одна верхняя камера на `z=1000 мм`.

Модель камеры:

$$
K =
\begin{bmatrix}
f_x & 0 & c_x\\
0 & f_y & c_y\\
0 & 0 & 1
\end{bmatrix},
\qquad
p \sim K[R|t]X.
$$

Используется Basler-like sensor `2448×2048`, пиксель `3.45 мкм`, объектив
`8 мм`. RGB-сегментатор работает на ширине `612 px` (`1224 px` в HQ),
mask-free plane sweep — `256 px` (`512 px` в HQ).

Виртуальная RGB-камера рендерит текстурированный объект и ленту, но наружу
отдаёт только RGB и калибровку. Внутренний z-buffer PyVista не доступен
реконструктору.

Основной сегментатор сравнивает кадр с empty-belt reference в Lab и по
градиентам, компенсирует drift экспозиции, подавляет тени и запускает GrabCut.
Laser height map проецируется в изображение как ROI, sure-foreground seeds и
консервативный fallback для малоконтрастных товаров. STL/идеальная mask в этот
модуль не передаются.

## 3. Лазер-профилометр

Лазер формирует верхнюю карту высот:

$$
H(x,y)=\max\{z:(x,y,z)\in\partial O\}.
$$

Штатный шаг `0.5×0.5 мм`; HQ использует `0.5×0.2 мм`. В симуляции карта
строится детерминированным треугольным z-buffer. В реальной системе вместо
этого поступают накопленные строки профиля с encoder position.

Прямое облако измерений:

$$
P_L=\{(x_i,y_j,H_{ij})\mid H_{ij}\ne NaN\}.
$$

Оно хранится отдельно в `Reconstruction.measured_points`.

## 4. Экспериментальный mask-free plane sweep и depth fusion

Для каждой reference-камеры перебираются fronto-parallel depth planes.
Гипотеза выбирается по фотометрической согласованности локально
нормализованной яркости и градиентов с другими камерами. Точка должна лежать в
измеримом диапазоне `0 < z <= H(x,y)+3 мм`, после чего depth проверяется
повторной проекцией в другой ракурс.

Depth $D_m$ задаёт free-space перед первой поверхностью:

$$
G_m(X)=Z_m(X)-D_m(\pi_m(X)).
$$

Итоговое поле без масок:

$$
F_{MVS}(X)=\min(H(x,y)-z,\ z,\ G_1(X),\ldots,G_5(X)).
$$

Невалидный MVS depth ничего не утверждает. Подробный вывод и пороги приведены
в [reconstruction_math.md](reconstruction_math.md#17-экспериментальный-mask-free-rgb-mvs-тракт).

## 5. Signed-distance fusion по полученным soft masks

Одинаковый fusion используется для RGB-derived masks и идеального A/B baseline.

Для каждой маски сохраняется soft foreground probability. Из неё строится
logit signed field (для старого binary input остаётся distance-transform
fallback):

$$
d_m^{px}(p)=\sigma_{px}\log
\frac{P_m^{fg}(p)+\varepsilon}{1-P_m^{fg}(p)+\varepsilon}.
$$

Пиксельное расстояние переводится в миллиметры полным Jacobian проекции:

$$
F_m(X)=\frac{d_m^{px}(\pi_m(X))}
{\|J_{\pi_m}(X)^T\nabla_pd_m^{px}(\pi_m(X))\|+\varepsilon}.
$$

Вне изображения камера возвращает не free, а отсутствие ограничения:

$$
F_m(X)=+\infty,\quad \pi_m(X)\notin image.
$$

Поле лазера:

$$
F_L(x,y,z)=H(x,y)-z.
$$

Итоговое пересечение ограничений:

$$
F(X)=\min(F_L(X),F_1(X),\ldots,F_5(X)).
$$

Уровень `F=0` задаёт поверхность visual hull, ограниченную лазером сверху.
Выборка camera SDF и его градиента билинейная. Экспериментальный `robust`
режим подавляет только статистически сильный одиночный camera veto; на чистом
наборе он оказался хуже, поэтому штатный режим — `strict`.

## 6. Семантика пространства

Coarse grid хранит три состояния:

- `FREE` — в strict-режиме камера исключила voxel; robust требует два veto;
- `UNKNOWN` — voxel допустим силуэтами, но поверхность не измерена;
- `OCCUPIED` — voxel находится в измеренной laser band или около касательной
  silhouette boundary.

Поле confidence не превращает UNKNOWN в измеренную геометрию. Для каждой
вершины поверхности сохраняются:

- число поддержавших camera boundaries;
- близость к laser surface;
- `surface_source`: envelope, camera, laser или camera+laser;
- `surface_confidence`.
- `surface_uncertainty_mm`, включающий pixel boundary scale и заданную ошибку
  калибровки.

## 7. Coarse reconstruction

XY-границы берутся из laser footprint с запасом `8 мм`. Z идёт от ленты до
`max(H)+8 мм`.

Штатный voxel:

- `3 мм` для объектов внутри допустимых габаритов;
- `6 мм`, если предварительный AABB вышел за габаритный диапазон; это только
  budget hint, итоговое B/C всё равно пересчитывается по OBB.

Векторизованно проецируются только кандидаты под laser height map. Сложность
приблизительно:

$$
O(MN_v),\qquad M=5,
$$

где `N_v` — число candidate voxels.

Из coarse field строится Marching Cubes mesh. Центры всех допустимых вокселей
остаются в `points` для совместимости, а `surface_points/surface_faces`
описывают границу.

## 8. Adaptive sparse surface

Fine-алгоритм вынесен в `simcv/reconstruction/adaptive.py`.

1. На coarse field ищутся ячейки, восемь углов которых охватывают `F=0`.
2. Ячейки группируются в блоки по 8 coarse-ячеек.
3. Только block+halo повторно измеряется с шагом `1 мм`.
4. В блоке запускается Marching Cubes.
5. Треугольники закрепляются за core блока по центроиду.
6. Вершины соседних блоков сшиваются.
7. Удаляются только компоненты площадью меньше четырёх fine-ячеек.

Крупнейшая компонента специально не выбирается: товар может состоять из
нескольких реальных частей.

Статусы `refinement_status`:

- `not_requested`;
- `applied`;
- `skipped_block_budget`;
- `failed`.

## 9. Online refinement policy

Оркестрация находится в `simcv.pipeline`.

- `off` — только coarse;
- `auto` — fine только для отрицательного решения в пределах `0.05` от
  формального порога `K=0.8`;
- `always` — fine для всей поверхности.

Предварительный AABB gate выбирает только coarse budget. Итоговая категория C
считается по OBB и завершает форму раньше: круглость не меняет маршрут. Online
`auto` ограничен `120` sparse-блоками. Это latency guard, а не признак
конкретного объекта. При превышении pipeline сохраняет coarse mesh и low
confidence; полный offline-режим использует отдельный лимит `2500` блоков.

## 10. Геометрическая оценка

AABB вычисляется прямо из `HeightmapReading`. OBB — по surface points. Решение
B/C использует OBB, иначе один товар менял бы категорию при yaw=45°.

Быстрый occupancy pass использует мировые оси. Для любого отрицательного
size-valid решения mesh дополнительно режется вдоль собственных OBB axes;
это убирает world-axis gate для повернутых объектов. Для каждого значимого
сечения:

$$
K(S)=\frac{r(S)}{R(S)}.
$$

Круг принимается при `K>0.8` и полосе круглых сечений не меньше `15 мм`.
Дополнительно анализируются laser profiles: fit окружности принимается только
при достаточном угловом охвате, малой RMS-ошибке и согласованности диаметра с
шириной/высотой профиля.

Cylinder-specific completion удалён. В коде отсутствуют elongation/isotropy
пороги, которые принудительно переводили вытянутый объект в D.

## 11. Синхронизация

Симулятор пока идеализирован: все sensors получают один неподвижный
`WorldState`. Реальная система должна иметь hardware timestamps и encoder.

Точка переносится к общему времени:

$$
x(t_{ref})=x(t_s)+\int_{t_s}^{t_{ref}}v(\tau)d\tau.
$$

Для профилометра каждая строка должна использовать фактическую encoder
position, а не номинальную постоянную скорость.

## 12. Качество

Основной RGB-derived segmenter:

- natural-поза без sensor noise: `11/11` категорий;
- пять поз: `45/55`, F-score@5 мм `0.315`;
- разрыв до ideal-mask baseline: 3 категории и `0.150` F-score.

Mask-free RGB-MVS (`256 px`, 48 depth planes, voxel `3 мм`):

- natural-поза: `10/11` категорий, F-score@5 мм около `0.14`;
- пять поз: `38/55`, F-score@5 мм `0.122`;
- core mean/p95/max: `1.50/2.91/4.11 с`.

Следующие результаты относятся к legacy mask baseline и сохранены как верхняя
контрольная точка текущей реализации.

На 11 текущих STL:

```text
coarse/off:       10/11 категорий
online auto:      11/11 категорий
offline always:  11/11 категорий
```

Surface benchmark adaptive 1 мм:

```text
mean reconstruction→STL: 4.42 мм
mean STL→reconstruction: 7.84 мм
F-score@2 мм:             0.339
F-score@5 мм:             0.709
```

Эти STL использовались при разработке. Нужен отдельный validation set с
квадратными профилями, трубами, скруглёнными коробами, составными и
пограничными объектами.

Pose suite (`natural`, `yaw45`, `yaw90+shift`, `roll90+shift`, `oblique`) даёт
55 сценариев. На текущем наборе strict даёт `48/55`, robust — `46/55`;
surface F-score@5 мм равен соответственно `0.465` и `0.434`. Strict остаётся
default. Актуальные цифры и список ошибок генерируются командой:

```bash
python -m scripts.benchmarks.poses --modes strict --refinement auto
```

## 13. Производительность

CPU `auto` на текущем Mac:

- core от готовых readings: среднее `0.60 с`, p95 `1.67 с`, max `2.14 с`;
- полный симулятор: среднее `1.07 с`, p95 `2.35 с`, max `2.48 с`;
- core budget `≤1.5 с`: `10/11`;
- core-выброс — adaptive refinement цилиндра (`87` sparse-блоков).

Synthetic camera/laser rendering нужен только тестбенчу. План CUDA backend,
аппаратные варианты и end-to-end бюджет описаны в
[performance.md](performance.md).

## 14. Главные ограничения

1. Силуэт не сообщает depth вдоль луча.
2. Visual hull не восстанавливает скрытые вогнутости.
3. Верхний лазер не видит бока, низ и подрезы.
4. Fine grid уменьшает discretization error, но не добавляет наблюдений.
5. Full triangle mesh дороже необходимых для категории секущих полос.
6. Нет реальных timestamps, encoder deskew и calibration drift.
7. SLA должен подтверждаться p99 на независимом worst-case наборе.
8. Joint refinement extrinsics и sparse coarse voxel hash из полного Variant A
   пока не реализованы; sparse является только fine-стадия.
