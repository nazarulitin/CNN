"""Пути, метки и соответствие каталогам из приложений Б и В."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
MAIN = ROOT / "reference_results" / "windows"
CONTROL = ROOT / "reference_results" / "linux"
BEST = ROOT / "configs" / "trial_63.json"
RUNS = ROOT / "results_v23"
CLASS_NAMES = [
    "Футболка/топ", "Брюки", "Пуловер", "Платье", "Пальто",
    "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботильон",
]


def input_path(value):
    """Сначала ищем явно указанный файл, затем проверяем путь из отчёта."""
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    if (ROOT / path).exists():
        return ROOT / path
    folders = {"data": DATA, "results": MAIN, "control": CONTROL}
    if path.parts and path.parts[0] in folders:
        return folders[path.parts[0]].joinpath(*path.parts[1:])
    return path
