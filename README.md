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

По умолчанию маски извлекаются из RGB относительно эталона пустой ленты. STL
доступен только рендеру виртуального физического объекта; сегментатор получает
RGB, калибровку камеры и laser height map.

```bash
# Реалистичный основной режим: RGB → foreground probability
python run_simulation.py --stl "data/Stl/Цилиндр.stl" --camera-input rgb-segmented

# Идеальная STL-маска только как верхний контрольный baseline
python run_simulation.py --stl "data/Stl/Цилиндр.stl" --camera-input masks

# Неудачный эксперимент без сегментации
python run_simulation.py --stl "data/Stl/Цилиндр.stl" --camera-input rgb-mvs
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
- `--camera-fusion strict|robust` — strict штатный; robust только для A/B
  эксперимента legacy mask-тракта с camera outliers;
- `--camera-input rgb-segmented|masks|rgb-mvs` — реальная RGB-сегментация,
  идеальный baseline либо экспериментальный plane sweep;
- `--save-segmentation` — сохранить RGB, empty-belt reference, mask и overlay;
- `--pose natural|yaw45|yaw90_shift|roll90_shift|oblique` — показать объект в
  одной из поз полного benchmark;
- `--high-quality` — плотный исследовательский режим.

## Основной RGB-segmented sensor pipeline

```text
current RGB + empty-belt reference ─→ background/GrabCut evidence ┐
laser height map ─→ image ROI + measured-column fallback ─────────┤
                                                                  ↓
                                                     soft foreground masks
                                                                  ↓
                                              visual hull + laser height field
                                                                  ↓
                                                Marching Cubes + OBB + сечения
```

Сегментатор не распознаёт класс товара. Он отделяет любой объект от статичной
ленты по Lab/gradient difference, компенсирует экспозицию и подавляет тени.
Лазер задаёт консервативную ROI и страхует тёмные товары проекцией измеренных
вертикальных колонок. Рендер моделирует неоднородную ленту, разные материалы,
освещение, тени, виньетирование, sensor noise и drift экспозиции.

Формальный критерий круга:

```text
K = r / R > 0.8
```

где `r` — радиус максимальной вписанной окружности сечения, а `R` —
минимальной покрывающей окружности. Габаритная категория C имеет приоритет.

Cylinder-specific completion и его пороги удалены из кода. В online-решении
нет проверки имени STL, числа граней или специального цилиндрического prior.

## Результаты

RGB-derived segmentation без STL-масок:

- natural-поза без шума: `11/11` категорий;
- пять поз: `45/55`, F-score поверхности@5 мм `0.315`;
- ideal-mask baseline на тех же позах: `48/55`, F-score `0.465`.
- mask IoU на natural-наборе: `0.861`, precision `0.944`, recall `0.908`;
- сегментация пяти готовых RGB-кадров на CPU: примерно `0.21–0.28 с`.

Таким образом, переход от идеальной маски к RGB сейчас теряет 3 из 55 решений,
но уже сохраняет правильную категорию цилиндра и честно моделирует отдельную
ошибку сегментации.

Экспериментальный mask-free RGB-MVS оставлен только для исследований.

Mask-free RGB-MVS на 11 STL в natural-позе сейчас даёт `10/11` категорий;
ошибка остаётся на сложном цилиндре с продольными балками. При этом F-score
поверхности@5 мм пока около `0.14`: хорошая категория ещё не означает точную
полную поверхность. Это рабочий прототип, а не готовая промышленная замена
active stereo или иного источника глубины.

На пяти позах (`55` сценариев) mask-free результат — `38/55`, F-score@5 мм
`0.122`; core mean/p95/max — `1.50/2.91/4.11 с`. Он пока уступает legacy
strict (`48/55`, F-score `0.465`).

Ниже сохранены цифры прежнего mask baseline для контроля регрессий.

На текущих 11 STL, `seed=0`, без model completion:

- `refinement=off`: 10/11 категорий;
- `refinement=auto`: 11/11;
- adaptive surface F-score@5 мм: около 0.709;
- средняя ошибка reconstruction→STL: около 4.42 мм.

Набор использовался при разработке, поэтому 11/11 не является независимой
оценкой обобщения.

На пяти детерминированных позах каждого товара (`55` сценариев):

- штатный `strict`: `48/55`, F-score@5 мм `0.465`;
- экспериментальный `robust`: `46/55`, F-score@5 мм `0.434`.

Поэтому robust consensus не включён по умолчанию. Оставшиеся ошибки связаны с
неполнотой реконструкции круглых сечений цилиндра/моющего средства и одним
завышенным OBB шлема в oblique-позе.

Свежий CPU benchmark `auto` без GUI и ground truth:

- среднее полное время симулятора: `1.07 с`;
- core от готовых readings: среднее `0.60 с`, p95 `1.67 с`, максимум `2.14 с`;
- бюджет core `≤1.5 с` выполнен на `10/11` объектах;
- превышение core даёт adaptive refinement цилиндра (`87` sparse-блоков).

Synthetic camera/laser rendering из STL входит только в полное время тестбенча
и отсутствует в промышленном inference.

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

# Один набор товаров в пяти поворотах/смещениях
python -m scripts.benchmarks.poses \
  --modes strict --refinement auto \
  --csv out/pose_variant_a_final.csv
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
  poses.py                    детерминированные yaw/roll/shift сценарии
  estimate.py                 OBB, сечения, laser arc, K
  geometry.py                 формальная геометрия K=r/R
  classify.py                 правила B/C/D
  sensors/                    интерфейсы и симуляторы текущих датчиков
  neural/                     отдельный camera-only трек
scripts/
  analysis/                   ground truth и перебор ориентаций
  benchmarks/                 категории, latency, качество, шум, camera/pose A/B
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
