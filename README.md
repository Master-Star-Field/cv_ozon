# CV-реконструкция товара на конвейере

Симулятор и геометрический pipeline для оценки габаритов товара, построения
поверхности из пяти камер и верхнего лазер-профилометра и классификации B/C/D.

Продольная камера, RGB-D и замена имеющихся датчиков не используются. Исходный
STL доступен только симуляторам сенсоров и независимой ground-truth ветке.

## Быстрый старт

```bash
source .venv/bin/activate
pip install -r requirements.txt

python run_simulation.py --stl "data/Stl/Цилиндр.stl"
```

Режимы уточнения:

```bash
# Штатный online-режим: fine refinement только у порога K
python run_simulation.py --stl "data/Stl/Цилиндр.stl" --refinement auto

# Только coarse surface
python run_simulation.py --stl "data/Stl/Цилиндр.stl" --refinement off

# Полное локальное уточнение поверхности до 1 мм, без latency SLA
python run_simulation.py --stl "data/Stl/Цилиндр.stl" --refinement always
```

Полезные флаги:

- `--no-noise` — детерминированный прогон;
- `--offscreen` — сохранить GIF сцены и изображения реконструкции в `out/`;
- `--no-recon-window` — не открывать окно облака;
- `--camera-config old|new` — две старые или пять текущих камер;
- `--high-quality` — плотный исследовательский режим.

## Текущий sensor pipeline

```text
5 camera masks ─→ signed distance fields ─┐
                                          ├─→ FREE / UNKNOWN / OCCUPIED
laser profiles ─→ height map H(x,y) ─────┘
                                                    │
                                      coarse field, voxel 3 мм
                                                    │
                           Marching Cubes + surface confidence
                                                    │
                         auto: fine 1 мм только у порога K
                                                    │
                             OBB-сечения + laser profiles
                                                    │
                                      B / C / D + confidence
```

Камера внутри силуэта не измеряет depth, поэтому внутренность visual hull
остаётся `UNKNOWN`. Непосредственно измеренными XYZ-точками являются точки
лазерной верхней поверхности; границы силуэтов добавляют касательные
ограничения.

Формальный критерий круга:

```text
K = r / R > 0.8
```

где `r` — радиус максимальной вписанной окружности сечения, а `R` —
минимальной покрывающей окружности. Габаритная категория C имеет приоритет.

Cylinder-specific completion и его пороги удалены из кода. В online-решении
нет проверки имени STL, числа граней или специального цилиндрического prior.

## Результаты

На текущих 11 STL, `seed=0`, без model completion:

- `refinement=off`: 10/11 категорий;
- `refinement=auto`: 11/11;
- adaptive surface F-score@5 мм: около 0.709;
- средняя ошибка reconstruction→STL: около 4.42 мм.

Набор использовался при разработке, поэтому 11/11 не является независимой
оценкой обобщения.

Свежий CPU benchmark `auto` без GUI и ground truth:

- среднее полное время симулятора: около 0.74 с;
- максимальное время core от готовых readings: около 1.04 с;
- stress-volume `450×320×320 мм`, около 1.97 млн вокселей: 0.95 с;
- два превышения 1.5 с полного симулятора вызваны генерацией виртуальных
  показаний из STL, которой нет в промышленном inference.

Полное уточнение `always` строит качественную поверхность, но SLA 1.5 с не
имеет. Подробности и варианты железа: [docs/performance.md](docs/performance.md).

## Проверки и benchmark

```bash
# Unit/integration tests
python -m pytest -q

# Категории на всех STL
python -m scripts.benchmarks.categories --refinement auto --no-noise

# Latency по стадиям и проверка бюджета
python -m scripts.benchmarks.latency --refinement auto --budget-ms 1500

# Метрики поверхности
python -m scripts.benchmarks.reconstruction_quality \
  --voxel 3 --adaptive-step 1 \
  --csv out/reconstruction_metrics_adaptive_1mm.csv

# Сравнение конфигураций камер
python -m scripts.benchmarks.camera_ab --refinement auto

# Шумовые прогоны
python -m scripts.benchmarks.noise
```

Эталонная геометрия и перебор сечений:

```bash
python -m scripts.analysis.analyze_stl "data/Stl/Цилиндр.stl"
python -m scripts.analysis.analyze_stl --all
python -m scripts.analysis.sweep_sections "data/Stl/Тарелка.stl"
```

Нейросетевой camera-only трек отделён от основного laser+camera pipeline:

```bash
python -m scripts.neural.run --method depth --stl "data/Stl/Тарелка.stl"
python -m scripts.neural.validate --method pointcloud
python -m scripts.neural.train_pointcloud
python -m scripts.neural.fetch_weights
```

## Структура

```text
run_simulation.py             основной GUI/offscreen entrypoint
simcv/
  config.py                   камеры, лазер, разрешения, latency guards
  pipeline.py                 coarse/auto/always orchestration
  reconstruct.py              evidence grid и coarse fusion
  reconstruction/adaptive.py  sparse fine surface
  estimate.py                 OBB, сечения, laser arc, K
  geometry.py                 формальная геометрия K=r/R
  classify.py                 правила B/C/D
  sensors/                    интерфейсы и симуляторы текущих датчиков
  neural/                     отдельный camera-only трек
scripts/
  analysis/                   ground truth и перебор ориентаций
  benchmarks/                 категории, latency, качество, шум, camera A/B
  neural/                     запуск, обучение и валидация нейро-трека
tests/                        unit/integration tests
docs/
  reconstruction.md           математика и ограничения реконструкции
  reconstruction_math.md      полная математическая модель sensor fusion
  section_algorithms.md       поиск сечений, K=r/R, bounds и B&B
  performance.md              бюджет 1.5 с, железо и CUDA roadmap
data/Stl, data/Step           пользовательские модели
examples/                     сохранённые примеры
out/                          генерируемые результаты, не коммитятся
```

## Ограничения

- visual hull не восстанавливает скрытые вогнутости;
- верхний лазер не видит бока, низ и подрезы;
- `UNKNOWN` нельзя выдавать за непосредственно измеренную поверхность;
- текущий NumPy/OpenCV backend CPU-only;
- для промышленного SLA нужны реальные timestamps, encoder deskew и p99
  benchmark на независимом worst-case наборе.

Технические документы:

- [краткая архитектура реконструкции](docs/reconstruction.md);
- [полная математическая модель реконструкции](docs/reconstruction_math.md);
- [алгоритмы поиска и проверки сечений](docs/section_algorithms.md);
- [производительность и бюджет 1.5 с](docs/performance.md).
