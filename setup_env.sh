#!/usr/bin/env bash
# Создаёт выделенное виртуальное окружение для тестбенча и ставит зависимости.
# Использование:  bash setup_env.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"

pick_python() {
    local candidate version major minor
    for candidate in python3.13 python3.12 python3.11 python3; do
        if ! command -v "$candidate" >/dev/null 2>&1; then
            continue
        fi
        version="$("$candidate" - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"
        major="${version%%.*}"
        minor="${version#*.}"
        if [ "$major" = "3" ] && [ "$minor" -ge 11 ] && [ "$minor" -le 13 ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if [ ! -d "$VENV" ]; then
    PYTHON_BIN="$(pick_python)" || {
        echo "ERROR: нужен Python 3.11, 3.12 или 3.13." >&2
        echo "Установите один из них и повторите: bash setup_env.sh" >&2
        exit 1
    }
    echo ">> Создаю venv: $VENV"
    echo ">> Python: $("$PYTHON_BIN" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
    "$PYTHON_BIN" -m venv "$VENV"
else
    "$VENV/bin/python" - <<'PY'
import sys
if not (sys.version_info.major == 3 and 11 <= sys.version_info.minor <= 13):
    raise SystemExit(
        "ERROR: существующий .venv создан не на Python 3.11-3.13; "
        "удалите .venv и запустите bash setup_env.sh заново"
    )
PY
fi

echo ">> Обновляю pip"
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools

echo ">> Устанавливаю полный набор зависимостей"
"$VENV/bin/python" -m pip install -r "$HERE/requirements.txt"

echo ">> Проверка импортов"
"$VENV/bin/python" - <<'PY'
import importlib
for m in ["numpy", "scipy", "matplotlib", "trimesh", "shapely",
          "rtree", "networkx", "pyvista", "vtkmodules.vtkCommonCore",
          "PIL", "cv2", "skimage", "pytest"]:
    importlib.import_module(m)
    print("  ok:", m)
print("Все зависимости импортируются.")
PY

echo
echo "Готово. Активация: source $VENV/bin/activate"
echo "Проверка проекта:  python -m pytest -q"
echo "Запуск Webots:     python scripts/webots/configure_python.py --preferences"
