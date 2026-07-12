"""Правила классификации B/C/D (docs/agent/classification-rules.md).

Приоритет фиксирован: сначала габариты, затем форма.
Сравнение габаритов — по отсортированным по убыванию тройкам (допущение из
classification-rules.md: ориентация товара на ленте не фиксирована).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Пороги габаритов, мм (отсортированы по убыванию).
DIM_MIN = np.array([10.0, 10.0, 10.0])
DIM_MAX = np.array([450.0, 320.0, 320.0])

# Порог критерия «круг в сечении».
K_THRESHOLD = 0.8


@dataclass
class Decision:
    category: str  # "B", "C" или "D"
    reason: str
    dims_sorted: tuple[float, float, float]
    max_K: float
    is_round: bool
    fits_size: bool
    # Запас до ближайшего порога (мм и по K) — для оценки «пограничности».
    size_margin_mm: float = field(default=0.0)
    K_margin: float = field(default=0.0)

    @property
    def zone_desc(self) -> str:
        return {
            "B": "Подходит для сортировки",
            "C": "Не подходит по габаритам",
            "D": "Требует доупаковки (круг в сечении)",
        }[self.category]


def size_fits(dims: np.ndarray) -> tuple[bool, float]:
    """Проверка габаритов по отсортированным тройкам.

    Возвращает (fits, margin_mm), где margin — знаковый минимальный запас до
    ближайшего нарушенного/ближайшего порога (положительный = внутри диапазона).
    """
    d = np.sort(np.asarray(dims, dtype=float))[::-1]  # по убыванию
    # запас до верхних порогов (положительный, если не превышает)
    upper = DIM_MAX - d
    # запас до нижних порогов (положительный, если больше минимума)
    lower = d - DIM_MIN
    margins = np.concatenate([upper, lower])
    fits = bool(np.all(d <= DIM_MAX) and np.all(d >= DIM_MIN))
    margin = float(np.min(margins))
    return fits, margin


def classify(dims: np.ndarray, max_K: float) -> Decision:
    """Основная функция классификации.

    dims  : три габарита объекта (в любом порядке), мм.
    max_K : максимальный K = r/R по всем значимым сечениям.
    """
    d_sorted = tuple(float(x) for x in np.sort(np.asarray(dims, float))[::-1])
    fits, margin = size_fits(dims)
    is_round = max_K > K_THRESHOLD
    K_margin = float(max_K - K_THRESHOLD)

    if not fits:
        cat, reason = "C", "габариты вне диапазона [10×10×10 ; 450×320×320] мм"
    elif is_round:
        cat, reason = "D", f"круг в сечении (K={max_K:.3f} > {K_THRESHOLD})"
    else:
        cat, reason = "B", "габариты в норме и нет круга в сечении"

    return Decision(
        category=cat,
        reason=reason,
        dims_sorted=d_sorted,
        max_K=float(max_K),
        is_round=is_round,
        fits_size=fits,
        size_margin_mm=margin,
        K_margin=K_margin,
    )


def confidence_flag(dec: Decision, size_tol_mm: float = 5.0, K_tol: float = 0.05) -> str:
    """Грубая метка уверенности для пограничных объектов.

    Если объект близко к порогу (по габаритам или K) — помечаем «low», чтобы
    в реальной системе такой товар можно было увести на повторную проверку.
    """
    if abs(dec.size_margin_mm) <= size_tol_mm or abs(dec.K_margin) <= K_tol:
        return "low"
    return "high"
