"""Единые пути репозитория для CLI и тестовых утилит."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Stl"
OUT = ROOT / "out"
EXAMPLES = ROOT / "examples"
