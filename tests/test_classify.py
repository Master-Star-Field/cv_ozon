"""Проверка правил B/C/D и эталонного анализатора на тестовом наборе."""
from pathlib import Path

import numpy as np
import pytest

from simcv import classify, groundtruth, meshio

DATA = Path(__file__).resolve().parents[1] / "data" / "Stl"


def test_size_fits_sorted_comparison():
    # Короб 400×400×300: 2-я ось 400 > 320 -> не проходит
    fits, _ = classify.size_fits(np.array([401.0, 400.0, 300.0]))
    assert not fits
    # Короб 300×200×200 -> проходит
    fits, _ = classify.size_fits(np.array([301.0, 200.0, 200.0]))
    assert fits


def test_regulation_size_boundaries():
    assert classify.size_fits(np.array([10.0, 10.0, 2.0]))[0]
    assert not classify.size_fits(np.array([10.0, 10.0, 1.9]))[0]
    assert classify.size_fits(np.array([450.0, 320.0, 320.0]))[0]
    assert not classify.size_fits(np.array([450.1, 320.0, 320.0]))[0]


def test_size_priority_over_shape():
    # круглый, но негабаритный -> C (габариты в приоритете)
    dec = classify.classify(np.array([500.0, 100.0, 100.0]), max_K=0.99)
    assert dec.category == "C"


def test_threshold_strict():
    # ровно 0.8 -> НЕ круглый (строгий '>')
    dec = classify.classify(np.array([100.0, 100.0, 100.0]), max_K=0.8)
    assert dec.category == "B"
    dec = classify.classify(np.array([100.0, 100.0, 100.0]), max_K=0.81)
    assert dec.category == "D"


# Ожидаемые категории по формальным правилам проекта.
EXPECTED = {
    "Бутылка": "D",
    "Короб 300х200х200": "B",
    "Короб 400х400х300": "C",
    "ЛанчБокс": "B",
    "Пуфик": "C",
    # При регламентном минимуме 10×10×2 мм габариты 148.5×13.1×9.0 проходят;
    # круглое сечение K≈0.986 переводит товар в D.
    "Ручка": "D",
    "Тарелка": "D",
    "Цилиндр": "D",
    "Шлем": "D",
    # Пограничные формы, которые формальный критерий K>0.8 относит к D.
    "Мешок": "D",
    "Моющее средство": "D",
}


def _find(stem: str) -> Path:
    for ext in (".stl", ".STL"):
        p = DATA / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(stem)


@pytest.mark.parametrize("stem,cat", list(EXPECTED.items()))
def test_groundtruth_categories(stem, cat):
    gt = groundtruth.analyze_mesh(meshio.load_mesh(_find(stem)))
    assert gt.decision.category == cat, f"{stem}: {gt.decision.category} != {cat}"
