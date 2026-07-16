#!/usr/bin/env python3
"""Загрузка весов предобученных сетей нейро-трека В КЭШ Hugging Face.

Запускать в среде С СЕТЬЮ (где доступен huggingface.co). Скачивает всё в
стандартный кэш HF (`$HF_HOME/hub`, по умолчанию ~/.cache/huggingface/hub),
после чего этот каталог целиком копируется на офлайн-машину (см. низ файла).

    python -m scripts.neural.fetch_weights                # всё
    python -m scripts.neural.fetch_weights depth normals  # выборочно

Методы и веса (только лёгкие; Marigold-normals ~1.8 ГБ ИСКЛЮЧЁН):
  depth   — depth-anything/Depth-Anything-V2-Small-hf   (transformers, ~100 МБ)
  tripo   — stabilityai/TripoSR                          (+ пакет tsr, см. ниже)

Нормали (B3): по умолчанию офлайн PCA-бэкенд (без скачивания). «Настоящий»
нейро-вариант — DSINE: его веса лёгкие и берутся со своего GitHub, НЕ с HF
(см. блок DSINE в конце вывода).
"""
from __future__ import annotations

import sys

# repo_id -> список нужных паттернов (None = весь репозиторий).
# Marigold-normals исключён из-за размера (~1.8 ГБ).
MODELS = {
    "depth":   ("depth-anything/Depth-Anything-V2-Small-hf", None),
    "tripo":   ("stabilityai/TripoSR", None),
}

# DSINE (пример пользователя): код — git clone baegwangbin/DSINE в ./DSINE,
# веса dsine.pt — с HF-зеркала camenduru/DSINE (~130 МБ). ImageNet-бэкенд
# EfficientNet-B5 качать НЕ нужно: dsine_backend.py отключает его загрузку
# (pretrained=False), т.к. dsine.pt содержит полные веса энкодера.
DSINE_REPO = "camenduru/DSINE"  # -> dsine.pt в кэш HF


def fetch(name: str):
    from huggingface_hub import snapshot_download
    repo, patterns = MODELS[name]
    print(f"[{name}] snapshot_download({repo}) ...")
    path = snapshot_download(repo_id=repo, allow_patterns=patterns)
    print(f"[{name}] -> {path}")


def main(argv=None):
    argv = argv or sys.argv[1:]
    names = argv if argv else list(MODELS)
    for n in names:
        if n not in MODELS:
            print(f"неизвестный метод: {n} (есть: {', '.join(MODELS)})")
            continue
        try:
            fetch(n)
        except Exception as e:  # noqa: BLE001
            print(f"[{n}] ОШИБКА: {type(e).__name__}: {e}")
    if DSINE_REPO:
        try:
            from huggingface_hub import snapshot_download
            print(snapshot_download(repo_id=DSINE_REPO))
        except Exception as e:  # noqa: BLE001
            print(f"[dsine] ОШИБКА: {e}")

    from huggingface_hub import constants as c
    print("\nГотово. Кэш HF:", c.HF_HUB_CACHE)
    print("Скопируйте этот каталог на офлайн-машину в тот же путь, например:")
    print(f"  rsync -a {c.HF_HUB_CACHE}/  user@offline:{c.HF_HUB_CACHE}/")
    print("Для TripoSR также установите пакет tsr на офлайн-машине заранее:")
    print("  pip install git+https://github.com/VAST-AI-Research/TripoSR.git")
    print("Нормали (B3) — DSINE (лёгкие веса, со своего GitHub, не с HF):")
    print("  git clone https://github.com/baegwangbin/DSINE && python DSINE/download.py")
    print("После переноса запускайте с NEURAL_ALLOW_DOWNLOAD=1 (или уже офлайн, "
          "т.к. веса будут в кэше):")
    print("  python -m scripts.neural.validate --method tripo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
