#!/usr/bin/env bash
# Создаёт выделенное виртуальное окружение для тестбенча и ставит зависимости.
# Использование:  bash setup_env.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"

if [ ! -d "$VENV" ]; then
    echo ">> Создаю venv: $VENV"
    python3 -m venv "$VENV"
fi

echo ">> Обновляю pip"
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools

echo ">> Устанавливаю зависимости"
"$VENV/bin/pip" install -r "$HERE/requirements.txt"

echo ">> Проверка импортов"
"$VENV/bin/python" - <<'PY'
import importlib
for m in ["numpy", "scipy", "matplotlib", "trimesh", "shapely",
          "rtree", "networkx", "pyvista", "cv2", "skimage"]:
    importlib.import_module(m)
    print("  ok:", m)
print("Окружение готово.")
PY

echo
echo "Готово. Активация:  source $VENV/bin/activate"
