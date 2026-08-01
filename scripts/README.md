# Служебные команды

Все команды запускаются из корня репозитория после активации `.venv`.

## Webots

```bash
python scripts/webots/configure_python.py --preferences
python scripts/webots/prepare_assets.py
python scripts/webots/run.py --product cylinder
python scripts/webots/run.py --rig-editor
```

## Проверки алгоритма

```bash
python -m scripts.benchmarks.categories --refinement auto --no-noise
python -m scripts.benchmarks.latency --refinement auto --budget-ms 1500
python -m scripts.benchmarks.reconstruction_quality --voxel 3 --adaptive-step 1
python -m scripts.benchmarks.segmentation --csv out/segmentation.csv
python -m scripts.benchmarks.noise
python -m scripts.benchmarks.poses \
  --camera-input rgb-segmented --refinement auto
python -m scripts.benchmarks.dataset_regression
```

`dataset_regression` сверяет классификатор B/C/D с `webots/worlds/dataset/manifest.json`
(492 меша ModelNet40/Thingi10k с заранее посчитанной категорией) — расширенная
независимая проверка `simcv.classify`/`simcv.geometry` поверх одиннадцати штатных
товаров `categories.py`. `--limit N` — быстрый прогон на части набора, `--category B|C|D`
— проверить одну категорию.

```bash
python -m scripts.benchmarks.tray_planner_products --tray both
```

Прогоняет геометрический MPC лотков (`simcv.tray_planner`) на всех 11 товарах
каталога против реальной геометрии C/D из `mvp.wbt` — без Webots, повторяя тот
же тактовый цикл, что `tray_controller.py._update_engaging` (те же константы
`HORIZON_S`/`CONTROL_PERIOD_S`/`FALLBACK_LEAD_MARGIN_S`). Печатает, для каждого
товара и лотка: нашёл ли план допустимую траекторию или сработал откат на
полный взмах, и итоговое смещение от оси дорожки. Единственный практичный
способ подбирать константы/сетку планировщика — живой прогон в Webots занимает
минуты, этот скрипт — секунды (см. `docs/tray_activation_algorithm.md`).

## Анализ эталонных STL

Эти команды не входят в рабочий вычислительный тракт. Они нужны для проверки
правил классификации и качества реконструкции.

```bash
python -m scripts.analysis.analyze_stl --all
python -m scripts.analysis.sweep_sections "data/Stl/Тарелка.stl"
```

## Обновление примера

После успешного прохода товара в Webots:

```bash
python -m scripts.examples.update_webots_example
```

Скрипт берёт последний полный каталог `out/webots/` и обновляет компактные
иллюстрации и численный результат в `examples/webots_cylinder/`.
