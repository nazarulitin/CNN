"""Проверка результатов варианта V23 без TensorFlow и повторного обучения."""
import csv
import json
from pathlib import Path
import numpy as np
from tools.check_dataset import inspect, data
from config import MAIN, CONTROL, DATA, ROOT



def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    print("Сверяю файлы, метки и разбиение...", flush=True)
    stats = inspect(DATA, MAIN)
    reference = read_json(MAIN / "data_check.json")["files"]
    require([(r["name"], r["bytes"], r["sha256"]) for r in reference] ==
            [(r["name"], r["size_bytes"], r["sha256"]) for r in stats["files"]],
            "Расхождение размеров или SHA-256 исходных файлов.")
    for name, count in (("train", 4800), ("validation", 1200), ("test", 1000)):
        require(stats[name]["classes"] == [count] * 10, "Нарушено распределение классов.")
        require(stats[name]["empty"] == stats[name]["missing"] == 0, "Есть пустые записи.")
    require(stats["total_unique"] == 70000 and not any(stats["overlap"].values()),
            "Обнаружены дубликаты.")
    require(stats["search_distribution"] == [1200] * 10, "Ошибка подвыборки поиска.")
    with np.load(MAIN / "split_indices.npz") as a, np.load(CONTROL / "split_indices.npz") as b:
        for key in ("train_indices", "validation_indices"):
            require(np.array_equal(a[key], b[key]), "Основное и контрольное разбиения различны.")
    print("4 файла IDX совпали. Все 70 000 изображений уникальны.")
    print("Обучение 48 000, валидация 12 000, тест 10 000. Подбор на 12 000 из обучения.")
    trials = read_table(MAIN / "optuna_trials.csv")
    require([int(r["trial"]) for r in trials] == list(range(1, 71)), "Проверьте номера испытаний.")
    require(all(int(r["epochs"]) == 2 and int(r["train_count"]) == 12000 and
                int(r["train_seed"]) == 42 for r in trials), "Изменились условия поиска.")
    f1 = np.array([float(r["val_macro_f1"]) for r in trials])
    np.testing.assert_allclose(np.maximum.accumulate(f1), [float(r["best_so_far"]) for r in trials])
    best = trials[int(f1.argmax())]
    require(int(best["trial"]) == read_json(MAIN / "search_summary.json")["best_trial"] == 63,
            "Номер лучшего испытания не совпадает.")
    params = read_json(MAIN / "best_params.json")
    require(params == read_json(CONTROL / "best_params.json"), "Иные контрольные настройки.")
    for key, value in params.items():
        np.testing.assert_allclose(float(best[key]), value, rtol=1e-12)
    history = read_table(MAIN / "history.csv")
    epoch = min(history, key=lambda row: float(row["val_loss"]))
    model = read_json(MAIN / "best_model_info.json")
    require(int(epoch["epoch"]) == model["best_epoch"] == 7, "Неверная эпоха.")
    np.testing.assert_allclose(float(epoch["val_loss"]), model["val_loss"])
    print(f'Лучшее испытание № {best["trial"]}, Macro-F1 = {max(f1):.6f}.')
    print(f'Эпоха {epoch["epoch"]}, минимальные потери на валидации {float(epoch["val_loss"]):.6f}.')
    rows = read_table(MAIN / "predictions.csv")
    _, _, _, official, _ = data(DATA)
    actual = np.array([int(r["true_label"]) for r in rows])
    pred = np.array([int(r["predicted_label"]) for r in rows])
    np.testing.assert_array_equal(actual, official)
    require(np.all((pred >= 0) & (pred < 10)), "Недопустимый номер класса.")
    names = read_json(MAIN / "data_split.json")["class_names"]
    for row, y, p in zip(rows, actual, pred):
        require(row["true_class"] == names[y] and row["predicted_class"] == names[p]
                and row["correct"].lower() == str(bool(y == p)).lower(), "Проверьте метки CSV.")
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (actual, pred), 1)
    results = read_json(MAIN / "final_test_results.json")
    np.testing.assert_array_equal(matrix, results["confusion_matrix"])
    np.testing.assert_array_equal(matrix.sum(axis=1), np.full(10, 1000))
    accuracy = matrix.trace() / matrix.sum()
    macro = (2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))).mean()
    np.testing.assert_allclose([accuracy, macro], [results["test_accuracy"], results["test_macro_f1"]])
    print("Матрица совпала по всем 100 ячейкам.")
    print(f"Верно {matrix.trace()} из {matrix.sum()}. Ошибок {matrix.sum()-matrix.trace()}.")
    print(f"Основной тест Windows. Accuracy = {accuracy:.2%}, Macro-F1 = {macro:.6f}.")
    trials = read_table(CONTROL / "seeds.csv")
    require([int(r["seed"]) for r in trials] == [42, 123, 2026], "Различаются сиды.")
    for key in ("val_accuracy", "val_macro_f1"):
        values = np.array([float(r[key]) for r in trials])
        print(f"Контроль Linux. {key} = {values.mean():.6f} ± {values.std(ddof=1):.6f}.")
    verify_comparison()
    print("Все проверки пройдены. Веса модели не использовались.")


def verify_comparison():
    table = read_table(CONTROL / "measures.csv")
    keys = {(int(r["depth"]), int(r["filters"]), int(r["seed"])) for r in table}
    expected = {(d, f, s) for d in (1, 2, 3) for f in (8, 16, 24, 32)
                for s in (42, 123, 2026)}
    require(keys == expected and len(table) == len(keys), "Неполная контрольная серия.")
    ranking = sorted(read_table(MAIN / "optuna_trials.csv"),
                     key=lambda r: float(r["val_macro_f1"]), reverse=True)
    for row in ranking[:3]:
        config = read_json(ROOT / "configs" / f"trial_{row['trial']}.json")
        require(config.keys() == read_json(MAIN / "best_params.json").keys(),
                "Неверные поля в конфигурации.")
        for k, v in config.items():
            np.testing.assert_allclose(float(row[k]), v, rtol=1e-12)
    means = {(d, f): np.mean([float(r["macro_f1"]) for r in table
                              if (int(r["depth"]), int(r["filters"])) == (d, f)])
             for d, f, _ in sorted(keys)}
    best = max(means, key=means.get)
    require(best == (1, 24), "Изменилась лучшая контрольная архитектура.")
    print(f"Контроль 36 запусков. Блоков {best[0]}, фильтров {best[1]}, Macro-F1 {means[best]:.5f}.")


if __name__ == "__main__":
    verify()
