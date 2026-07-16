# Производительность и целевой бюджет 1,5 секунды

## Что именно можно гарантировать

Для произвольной, ничем не ограниченной длины товара гарантия невозможна:
при скорости ленты `1000 мм/с` объект длиной более `1500 мм` физически не
успеет полностью пройти линейный профилометр за `1,5 с`.

Для рабочего диапазона проекта `450×320×320 мм` цель реалистична. Полный
лазерный проход максимальной длины занимает `450 мс`; обработка должна идти
параллельно накоплению профилей, а не начинаться после последней строки.
Если нужна только категория C, превышение длины `450 мм` можно установить
раньше завершения сканирования и не строить полную поверхность.

Предлагаемый end-to-end бюджет:

| Стадия | Бюджет |
|---|---:|
| Накопление лазерных профилей, одновременно с камерами | 450 мс |
| Передача, deskew, сегментация | 150 мс |
| Fusion и локальная поверхность | 450 мс |
| Сечения и решение | 200 мс |
| Запас на jitter | 250 мс |

## Фактические измерения текущего CPU backend

Условия: текущий Mac, без GUI и ground truth, пять камер, верхний лазер,
`refinement=auto`.

- полное время симулятора: mean `1,07 с`, p95 `2,35 с`, max `2,48 с`;
- ядро от готовых readings: mean `0,60 с`, p95 `1,67 с`, max `2,14 с`;
- core budget `≤1,5 с` выполнен на `10/11` объектах;
- core-выброс даёт adaptive refinement цилиндра: `87` sparse-блоков и около
  `1,70 с` только на fine-стадии;
- большой total у шлема/моющего средства в основном создаёт синтетический
  STL-render датчиков, которого нет в промышленной системе.

Для нового `rgb-segmented` пути на кадрах шириной 612 px:

- background/laser segmentation пяти уже полученных кадров: `0,21–0,28 с`
  на текущем CPU;
- reconstruction+decision на 55 pose-сценариях: в среднем `0,55 с`;
- полный синтетический прогон natural-набора: около `3,01 с/объект`, но сюда
  входят два off-screen RGB-render прохода пяти камер и ground truth;
- виртуальный RGB-render цилиндра занимает около `1,67 с` и не является частью
  промышленного inference.

`auto` выполняет coarse-проход для всех товаров. Fine refinement запускается
только для отрицательного решения в общей low-confidence зоне около `K=0.8`.
Online-режим ограничен `120` sparse-блоками; при превышении возвращается
coarse-решение со статусом `skipped_block_budget`. Полный `always` такого SLA
не имеет и предназначен для офлайн-диагностики.

## Подходящее железо

### Рабочая станция — основной вариант

Для CUDA-версии достаточно GeForce RTX 5090 с `21 760` CUDA cores и `32 ГБ`
GDDR7. Для промышленной станции с большим запасом памяти и ECC подходит
RTX PRO 6000 Blackwell Workstation Edition: `24 064` CUDA cores, `96 ГБ`
GDDR7, около `1,8 ТБ/с` memory bandwidth и до `126 FP32 TFLOPS`.

CPU уровня Threadripper PRO 9975WX/9995WX полезен для декодирования,
оркестрации и CPU fallback. Старший 9995WX имеет `96` cores / `192` threads и
boost до `5,4 ГГц`. Сам по себе он не ускорит последовательный Python-цикл по
sparse-блокам пропорционально числу cores.

Официальные спецификации:

- [NVIDIA RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/)
- [RTX PRO 6000 Blackwell datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/workstation-datasheet-blackwell-rtx-pro6000-x-nvidia-us-3519208-web.pdf)
- [AMD Threadripper PRO 9000 WX](https://www.amd.com/en/products/processors/workstations/ryzen-threadripper.html)

### Встраиваемый вариант

Jetson AGX Thor имеет 14-core Arm CPU, Blackwell GPU, `128 ГБ` LPDDR5X и
`273 ГБ/с`. Он интересен для установки рядом с линией, но заявленные FP4 AI
показатели не равны скорости нашего FP32 geometric fusion. SLA нужно проверять
после CUDA-порта; текущий NumPy backend на Arm использовать как основной не
следует.

- [NVIDIA Jetson AGX Thor](https://www.nvidia.com/en-au/autonomous-machines/embedded-systems/jetson-thor/)

## Что ускорять по стадиям

### 1. Камеры

- сегментировать пять кадров одним GPU batch;
- хранить маски и матрицы непосредственно на GPU;
- не копировать `1224×1024` маски между CPU и GPU;
- вычислять SDF один раз на кадр в `float32`.

CuPy/cuCIM уже содержит GPU Exact Euclidean Distance Transform:
[distance_transform_edt](https://docs.cupy.dev/en/latest/reference/generated/cupyx.scipy.ndimage.distance_transform_edt.html).

### 2. Лазер

- в реальной системе принимать готовые строки профиля вместо STL z-buffer;
- deskew выполнять онлайн по encoder position;
- сразу обновлять active XY-блоки и габариты;
- прекращать детальную реконструкцию после гарантированного решения C.

### 3. Fusion

- заменить цикл `block → пять cv2.remap` одним batched CUDA kernel;
- держать projection matrices, SDF и height map в device memory;
- использовать Structure-of-Arrays и `float32`;
- fusion вычислять только в активной полосе поверхности.

### 4. Sparse volume и поверхность

Open3D `VoxelBlockGrid` поддерживает CUDA, sparse hash blocks и извлечение
point cloud/triangle mesh. Его стандартная интеграция рассчитана на depth,
поэтому для наших silhouette SDF + laser height нужны custom attributes и
kernel, а не подмена камер RGB-D.

- [Open3D VoxelBlockGrid API](https://www.open3d.org/docs/latest/python_api/open3d.t.geometry.VoxelBlockGrid.html)
- [Open3D optimized/customized integration](https://www.open3d.org/docs/release/tutorial/t_reconstruction_system/integration.html)

Альтернатива для собственных CUDA kernels — NVIDIA Warp, который предоставляет
CUDA arrays, sparse volumes/NanoVDB и пример Marching Cubes:
[NVIDIA Warp](https://nvidia.github.io/warp/stable/index.html).

### 5. Анализ круглости

- для online-классификации извлекать только surface points/секущие полосы;
- полный triangle mesh строить только для GUI и offline quality metrics;
- OBB mesh-сечения сейчас выполняются для любого отрицательного size-valid
  результата ради pose invariance; ускорять их через батч плоскостей/section
  bands, а не возвращать world-axis gate;
- переносить 2D distance transform сечений на GPU;
- возвращать `low confidence`, если block/deadline budget исчерпан.

### 6. Исполнение

- Linux, Python 3.11/3.12 для доступных CUDA wheels;
- отдельные потоки acquisition, fusion и decision;
- double buffering двух последовательных товаров;
- CUDA Graphs после стабилизации размеров буферов;
- benchmark p50/p95/p99 на независимом наборе, а не только среднее.

## Рекомендуемая последовательность реализации

1. Зафиксировать SLA как `readings ready → category ≤1,0 с` и
   `leading edge → category ≤1,5 с`.
2. Добавить реальные timestamp/encoder readings и streaming height map.
3. Перенести SDF и batched sensor-field evaluator на CuPy/Warp.
4. Перенести active blocks и surface extraction на CUDA sparse backend.
5. Заменить полный online mesh на section-oriented surface extraction.
6. Прогнать worst-case формы внутри `450×320×320 мм` и измерить p99.

Покупка GPU до CUDA-порта не даст ожидаемого ускорения: текущий NumPy/OpenCV
backend почти полностью выполняется на CPU.
