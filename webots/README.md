# Webots R2025a: переносимый стенд реконструкции

Сцена собрана из штатных устройств Webots. `ConveyorBelt` отвечает за ленту,
физику полотна и непрерывное движение; `Camera` формирует пять RGB-кадров; один
слой `Lidar` образует поперечный профиль. Python не двигает товар по кадрам и
не подменяет Webots-физику. Он только переводит показания устройств в структуры
`simcv`, сегментирует RGB и асинхронно запускает реконструкцию.

## Быстрый запуск

Из корня проекта:

```bash
.venv/bin/python scripts/webots/configure_python.py --preferences
.venv/bin/python scripts/webots/prepare_assets.py
.venv/bin/python scripts/webots/run.py --product cylinder
```

После первой команды полностью перезапустите Webots. Она назначает контроллерам
Python из `.venv`, где уже установлены NumPy и OpenCV. Для терминальной Console:

```bash
.venv/bin/python scripts/webots/run.py --product cylinder --fast --stdio
```

Не применяйте `--no-rendering`: Camera и Lidar зависят от рендера. Миры лежат в
`webots/worlds/conveyor_<product>.wbt`, а `conveyor_reconstruction.wbt` — копия
мира цилиндра.

## Граница ответственности

| Часть | Единственный источник истины |
|---|---|
| Размер, скорость и физика ленты | штатный `ConveyorBelt` в `.wbt` |
| Положение, FOV, разрешение и шум датчиков | `SensorRig.proto` / поля экземпляра |
| Внешний вид и физическая коллизия товара | `Product.proto` / поля экземпляра |
| Фон, свет и стартовый ракурс | `.wbt` или шаблон `prepare_assets.py` |
| Camera/Lidar → миллиметры и OpenCV axes | `simcv/webots_adapter.py` |
| Сегментация и реконструкция | существующий пакет `simcv` |
| Периоды опроса и условие запуска | `reconstruction_controller.py` |

Контроллер читает `speed` и `size` непосредственно из `DEF CONVEYOR`, а позы
датчиков — из фактических узлов Webots. Поэтому скорость, ширину ленты и позы
камер не нужно второй раз копировать в Python.

## Редактирование сцены

Основной мир содержит три переносимых блока:

- `DEF CONVEYOR ConveyorBelt` — официальный PROTO Cyberbotics R2025a;
- `SensorRig` — локальный PROTO с пятью Camera, Lidar и двумя Display;
- `DEF PRODUCT Product` — точная визуальная STL-модель и простой `Box` для столкновений.

Постоянные правки ленты вносятся в `WORLD_TEMPLATE` файла
`scripts/webots/prepare_assets.py`, потому что генератор перезаписывает товарные
миры. В экземпляре `ConveyorBelt` доступны штатные поля `size`, `speed`,
`acceleration`, `timer`, `appearance`, `borderThickness` и `borderHeight`.

Товар использует подробный STL только для изображения и лучей датчиков. Для
ODE применяется редактируемый параллелепипед `Box` (`collisionSize`,
`collisionCenter`). Это устраняет десятки контактов сложного STL с полотном и
делает физику переносимой.

## Камеры и профилометр

Откройте калибровочный мир:

```bash
.venv/bin/python scripts/webots/run.py --rig-editor
```

У `SensorRig` можно редактировать без раскрытия PROTO:

- `cameraWidth`, `cameraHeight`, `cameraNoise`;
- `cam*Translation`, `cam*Rotation`, `cam*FieldOfView` для каждой камеры;
- `laserTranslation`, `laserRotation`, `laserHorizontalResolution`,
  `laserFieldOfView`, `laserMinRange`, `laserMaxRange`, `laserNoise`.

Для настройки мышью остановите симуляцию, выполните `Convert to Base Nodes` и
двигайте только `CAM_*_MOUNT` и `LASER_MOUNT`. Полученные translation/rotation
перенесите обратно в публичные поля `SensorRig.proto`, чтобы их получили все
миры. Не удаляйте `DEF CAM_LEFT`, `CAM_RIGHT`, `CAM_TOP`,
`CAM_FRONT_LEFT_45`, `CAM_FRONT_RIGHT_45` и `LASER_PROFILE`: по ним контроллер
читает фактические матрицы.

Полезная визуализация Webots:

1. `View → Optional Rendering → Camera Frustums`;
2. `View → Optional Rendering → Lidar Point Cloud`;
3. `Overlays → Camera Devices`;
4. overlays `laser_display` и `result_display` у SensorRig.

Камера Webots использует `+X` как оптическое направление вперёд, `+Y` как
левое направление изображения и `+Z` как его верх. Адаптер переводит это в
систему OpenCV (`x` вправо, `y` вниз, `z` вперёд). Программного отражения или
обрезки в рабочем контроллере нет: ориентация и поле зрения задаются самим
устройством Webots.

Однослойный лидар содержит 3001 луч поперёк ленты. Лента создаёт продольную
развёртку. При старте 50 пустых профилей формируют нулевую высоту каждого луча,
поэтому толщина полотна и небольшое смещение трассировки не считаются товаром. Это калибровка
пустой ленты, а не использование STL/GT.

## Непрерывный цикл

1. На пустом участке берутся медианы 10 RGB-кадров и 50 Lidar-профилей.
2. Товар физически едет на штатном полотне; Python его не телепортирует по шагам.
3. Лидар определяет начало и конец области товара, кадры камер хранятся в коротком
   кольцевом буфере.
4. Профили компенсируются по идеальному энкодеру постоянной скорости, значение которой
   прочитано из `ConveyorBelt.speed`.
5. Сегментация и реконструкция уходят в рабочий поток. Главный контроллер всё
   время вызывает `robot.step()`, поэтому ConveyorBelt не останавливается.
6. Результат появляется на `result_display`, а живой профиль — на
   `laser_display`.

Политика `auto` использует ограниченное локальное уточнение. В контроллере
Webots задан запас `0.10`: уточнение запускается при `K≥0.70`, а формальный
порог круглости остаётся `0.8`. В обычном Python-тестбенче запас равен `0.05`.

Результаты каждого запуска сохраняются отдельно:

```text
out/webots/YYYYMMDD_HHMMSS_microseconds/
├── scene_view.png
├── cam_*_rgb.png
├── cam_*_mask.png
├── cam_*_overlay.png
└── measurement_and_reconstruction.npz
```

## Добавление и перенос товаров

Список исходных STL, массы и цвета находится в `PRODUCTS` файла
`scripts/webots/prepare_assets.py`. Генератор:

1. выбирает устойчивую опорную позу и переводит миллиметры в метры;
2. экспортирует визуальную модель `visual.stl`;
3. вычисляет размер и центр параллелепипеда столкновений;
4. записывает `assets/products/catalog.json`;
5. создаёт отдельный мир на общем ConveyorBelt и SensorRig.

После изменения списка или шаблона:

```bash
.venv/bin/python scripts/webots/prepare_assets.py --clean
```

Для переноса стенда в другой Webots-проект скопируйте `SensorRig.proto`,
`Product.proto`, нужный каталог `assets/products/<slug>` и контроллер
`reconstruction_controller`. Официальный ConveyorBelt загружается по
зафиксированному URL R2025a, поэтому собственного PROTO ленты здесь нет.

## Контрольный результат

Проверенный цилиндр после калибровки осей и пустой ленты даёт примерно:

```text
AABB: 435.0 × 49.8 × 43.2 мм
OBB:  434.2 × 50.4 × 41.6 мм
K:    0.823, круг=True
категория: D
```

Это соответствует эталонным габаритам `435 × 50 × 43 мм`. Вычисление идёт
асинхронно, и Webots продолжает двигать ленту. Полная задержка на CPU составила
около `2.8 с`, из которых примерно `1.9 с` заняло локальное уточнение. Для
линии `1 м/с` это пока требует около `2.8 м` запаса после конца сканирования.
