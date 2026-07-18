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
```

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
