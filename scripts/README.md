# Служебные команды

Скрипты запускаются из корня репозитория как Python modules. Так импорты не
зависят от текущего файла и не требуют изменения `sys.path`.

## analysis

```bash
python -m scripts.analysis.analyze_stl --all
python -m scripts.analysis.sweep_sections "data/Stl/Тарелка.stl"
```

## benchmarks

```bash
python -m scripts.benchmarks.categories --refinement auto --no-noise
python -m scripts.benchmarks.latency --refinement auto --budget-ms 1500
python -m scripts.benchmarks.reconstruction_quality --voxel 3 --adaptive-step 1
python -m scripts.benchmarks.camera_ab --refinement auto
python -m scripts.benchmarks.noise
python -m scripts.benchmarks.poses --modes strict --refinement auto
python -m scripts.benchmarks.segmentation --csv out/segmentation_natural.csv
python -m scripts.benchmarks.poses --camera-input rgb-segmented --modes strict
python -m scripts.benchmarks.mask_free --poses natural yaw45 yaw90_shift roll90_shift oblique
```

## neural

Это отдельный camera-only исследовательский трек.

```bash
python -m scripts.neural.run --method depth --stl "data/Stl/Тарелка.stl"
python -m scripts.neural.validate --method pointcloud
python -m scripts.neural.train_pointcloud
python -m scripts.neural.fetch_weights
```
