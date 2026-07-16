"""simcv — тестбенч CV-оценки габаритов и «круга в сечении» для Трека 3 (OZON).

Пакет намеренно разбит на слабосвязанные модули, чтобы отдельные части
(в первую очередь — датчики) можно было легко заменять:

    config          — датчики, разрешения и online budgets
    pipeline        — coarse/auto/always orchestration
    reconstruct     — evidence grid и coarse visual hull
    reconstruction/ — sparse fine surface algorithms
    estimate        — OBB, сечения и K
    geometry        — критерий K = r/R
    classify        — правила B/C/D
    sensors/        — общий интерфейс текущих датчиков
    groundtruth     — независимый эталон по STL
    scene / viz     — визуализация PyVista
"""

__all__ = ["config", "geometry", "classify", "groundtruth", "meshio", "pipeline"]
