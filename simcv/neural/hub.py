"""Проверка доступности весов/HF-хаба, чтобы методы с предобученными сетями
быстро откатывались к офлайн-каркасу, а не висли на недоступной сети.

В песочнице huggingface.co может быть недоступен — тогда depth/normals/tripo
корректно падают в graceful fallback (силуэтный hull / геометрия) за секунды.
"""
from __future__ import annotations

import os
import socket


class WeightsUnavailable(RuntimeError):
    pass


def host_reachable(host: str, port: int = 443, timeout: float = 4.0) -> bool:
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return False
    try:
        socket.setdefaulttimeout(timeout)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_hf(timeout: float = 4.0):
    """Бросает WeightsUnavailable, если HF-хаб недоступен (нет кэша и сети)."""
    if not host_reachable("huggingface.co", 443, timeout):
        raise WeightsUnavailable(
            "huggingface.co недоступен и веса не в кэше — офлайн-режим")


def require_weights(repo_id: str, filename: str = "config.json"):
    """Гарантирует наличие весов БЕЗ зависаний.

    Если веса уже в кэше HF — ок. Иначе скачивание разрешено ТОЛЬКО при
    NEURAL_ALLOW_DOWNLOAD=1 (и доступном хабе); по умолчанию сразу бросаем
    WeightsUnavailable → метод откатывается к офлайн-каркасу за миллисекунды,
    а не висит на недоступной сети (типично для этой песочницы).
    """
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(repo_id, filename)
        if isinstance(cached, str):
            return
    except Exception:
        pass
    if os.environ.get("NEURAL_ALLOW_DOWNLOAD") != "1":
        raise WeightsUnavailable(
            f"веса {repo_id} не в кэше; загрузка выключена "
            f"(экспортируйте NEURAL_ALLOW_DOWNLOAD=1 при наличии сети)")
    ensure_hf(timeout=5.0)
    # включаем короткие таймауты, чтобы залипшая закачка падала быстро
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")
