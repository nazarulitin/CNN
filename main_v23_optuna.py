# -*- coding: utf-8 -*-
"""V23. Fashion-MNIST. Одна настраиваемая CNN и 70 испытаний Optuna.

python main_v23_optuna.py                        # поиск и финальное обучение
python main_v23_optuna.py --manual               # один запуск с MANUAL_PARAMS
python main_v23_optuna.py --params configs/trial_63.json  # один запуск с заданными параметрами
python main_v23_optuna.py --help                 # все режимы
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import optuna
import pandas as pd
import psutil
import sklearn
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow import keras
from config import ROOT, DATA, RUNS, CLASS_NAMES, input_path
from src.idx import IDX_CANDIDATES, read_idx_images, read_idx_labels
from src.model import batches, filter_counts, create_cnn, fit_model, scores, baseline
from src.plots import save_class_counts, save_training_plots, save_confusion_matrix, plot_search

RESULTS = RUNS

# ========================= 1. НАСТРОЙКИ =========================
N_TRIALS = 70             # Сколько наборов параметров проверяет Optuna.
SEARCH_EPOCHS = 2         # Проходов по данным в каждом испытании.
SEARCH_FRACTION = 0.25    # 0.25 = 12 000 из 48 000. Для полного поиска поставь 1.0.
FINAL_EPOCHS = 10         # Максимум эпох итогового обучения на всех 48 000.
VALIDATION_FRACTION = 0.20

SPLIT_SEED = 42           # Деление на train и validation, выбор подмножества.
TRAIN_SEED = 42           # Начальные веса, Dropout и перемешивание train.
OPTUNA_SEED = 42          # Генератор предложений Optuna (TPE).

# Меняй границы здесь. Для списка вариантов оставь хотя бы один элемент.
DEPTH_RANGE = (1, 3)               # От 1 до 3 свёрточных блоков включительно.
FILTERS_RANGE = (8, 32, 8)         # Минимум, максимум, шаг. Возможны 8, 16, 24, 32.
DENSE_CHOICES = [64, 128]          # Нейроны скрытого полносвязного слоя.
DROPOUT_RANGE = (0.10, 0.50, 0.10) # Доля отключаемых нейронов с шагом 0.10.
LR_RANGE = (0.0001, 0.003)         # Скорость обучения Adam, логарифмическая шкала.
BATCH_CHOICES = [64, 128, 256]     # Картинок в одном мини-пакете.

# Только для --manual. В этом режиме Optuna не запускается.
MANUAL_PARAMS = dict(depth=2, first_filters=16, dense_units=128,
                     dropout=0.30, learning_rate=0.001, batch_size=128)

def suggest_params(trial):
    """Каждый вызов задаёт Optuna одно пространство поиска из шести параметров."""
    return {
        "depth": trial.suggest_int("depth", *DEPTH_RANGE),
        "first_filters": trial.suggest_int("first_filters", *FILTERS_RANGE[:2],
                                            step=FILTERS_RANGE[2]),
        "dense_units": trial.suggest_categorical("dense_units", DENSE_CHOICES),
        "dropout": trial.suggest_float("dropout", *DROPOUT_RANGE[:2], step=DROPOUT_RANGE[2]),
        "learning_rate": trial.suggest_float("learning_rate", *LR_RANGE, log=True),
        "batch_size": trial.suggest_categorical("batch_size", BATCH_CHOICES),
    }


def save_json(filename, data):
    (RESULTS / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                    encoding="utf-8")


def configure_tensorflow():
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_op_determinism()
    optuna.logging.set_verbosity(optuna.logging.WARNING)


# ========================= 2. ДАННЫЕ =========================
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"


def find_idx_files():
    """Берём все четыре файла из одного каталога. Иначе загружаем их через Keras."""
    names = {name for pair in IDX_CANDIDATES.values() for name in pair}
    for folder in (DATA, ROOT / "data", ROOT):
        if not folder.is_dir():
            continue
        filenames = [p.name for p in folder.iterdir() if p.is_file()]
        paths = {f.lower(): Path(folder) / f for f in filenames if f.lower() in names}
        if all(any(n in paths for n in pair) for pair in IDX_CANDIDATES.values()):
            return {key: next(paths[n] for n in pair if n in paths)
                    for key, pair in IDX_CANDIDATES.items()}, "local"
    print("Загружаю Fashion-MNIST через Keras или читаю из кэша.")
    return {key: Path(keras.utils.get_file(pair[1], origin=DATA_URL + pair[1],
                                           cache_subdir="datasets/fashion-mnist"))
            for key, pair in IDX_CANDIDATES.items()}, "keras"


def load_dataset():
    started = time.perf_counter()
    files, source = find_idx_files()
    records = []
    for key, path in files.items():
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append(dict(name=path.name, bytes=path.stat().st_size, sha256=checksum,
                            reference_url=DATA_URL + IDX_CANDIDATES[key][1]))
    x, y = read_idx_images(files["train_images"]), read_idx_labels(files["train_labels"])
    xt, yt = read_idx_images(files["test_images"]), read_idx_labels(files["test_labels"])
    for images, labels, size in ((x, y, 60000), (xt, yt, 10000)):
        if images.shape != (size, 28, 28) or labels.shape != (size,):
            raise ValueError(f"Нужен Fashion-MNIST. Ожидалось {size} пар, размер 28×28.")
        if not np.array_equal(np.unique(labels), np.arange(10)):
            raise ValueError("Ожидаются все десять классов от 0 до 9.")
    save_json("data_check.json", dict(checked_at=datetime.now().isoformat(timespec="seconds"),
                                      source=source, files=records,
                                      raw_array_bytes=sum(a.nbytes for a in (x, y, xt, yt))))
    return x, y.astype(np.int64), xt, yt.astype(np.int64), source, time.perf_counter()-started


def prepare_data(x_train_raw, y_train_raw, x_test_raw, y_test_raw):
    started = time.perf_counter()
    train_indices, val_indices = train_test_split(
        np.arange(len(y_train_raw)),
        test_size=VALIDATION_FRACTION,
        random_state=SPLIT_SEED,
        stratify=y_train_raw,
    )

    # Fashion-MNIST: пиксели преобразуются из [0,255] в [0,1].
    x_all = x_train_raw.astype(np.float32) / 255.0
    x_test = x_test_raw.astype(np.float32) / 255.0
    x_train = x_all[train_indices, ..., np.newaxis]
    x_val = x_all[val_indices, ..., np.newaxis]
    x_test = x_test[..., np.newaxis]
    y_train = y_train_raw[train_indices]
    y_val = y_train_raw[val_indices]
    y_test = y_test_raw

    prep_seconds = time.perf_counter() - started
    split_info = {
        "train_count": int(len(y_train)),
        "validation_count": int(len(y_val)),
        "official_test_count": int(len(y_test)),
        "validation_fraction": VALIDATION_FRACTION,
        "stratified": True,
        "split_seed": SPLIT_SEED,
        "normalization": "float32 pixel values divided by 255, range [0,1]",
        "preparation_time_seconds": prep_seconds,
        "class_names": CLASS_NAMES,
        "array_bytes": sum(a.nbytes for a in (x_train, y_train, x_val, y_val, x_test, y_test)),
    }
    (RESULTS / "data_split.json").write_text(
        json.dumps(split_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        RESULTS / "split_indices.npz",
        train_indices=train_indices,
        validation_indices=val_indices,
    )
    print("\nРазбиение:")
    print(f"  Train: {len(y_train)}; Validation: {len(y_val)}; Test: {len(y_test)}")
    print(f"  Время подготовки: {prep_seconds:.2f} сек.")
    return x_train, y_train, x_val, y_val, x_test, y_test, prep_seconds


def subset_indices(y, fraction):
    """Индексы относительно train, без доступа к validation и test."""
    indices = np.arange(len(y))
    if fraction == 1:
        return indices
    chosen, _ = train_test_split(indices, train_size=fraction, stratify=y,
                                 random_state=SPLIT_SEED)
    return chosen


# ========================= 4. OPTUNA =========================
def restore_trials(study, previous):
    """Воспроизводим предложения TPE по порядку, без повторного обучения."""
    def read(folder, name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    old = read(previous, "settings.json")
    now = read(RESULTS, "settings.json")
    ignored = {"benchmark", "validation_only", "extra_seeds", "final_epochs"}
    if any(old.get(k) != v for k, v in now.items() if k not in ignored):
        raise ValueError("Настройки поиска изменились. Запусти новый поиск без --resume.")
    if read(previous, "data_check.json")["files"] != read(RESULTS, "data_check.json")["files"]:
        raise ValueError("Данные изменились. Продолжение отменено.")
    for name in ("tensorflow", "keras", "optuna", "numpy", "scikit_learn"):
        if read(previous, "system_info.json")[name] != read(RESULTS, "system_info.json")[name]:
            raise ValueError(f"Изменилась версия {name}. Запусти новый поиск.")
    if not np.array_equal(np.load(previous / "search_indices.npy"),
                          np.load(RESULTS / "search_indices.npy")):
        raise ValueError("Изменились индексы выборки для подбора.")
    with np.load(previous / "split_indices.npz") as a, np.load(RESULTS / "split_indices.npz") as b:
        if not all(np.array_equal(a[k], b[k]) for k in b.files):
            raise ValueError("Изменилось разбиение данных.")
    path = previous / "optuna_trials.csv"
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if not 0 < len(rows) <= N_TRIALS:
        raise ValueError("Проверь число сохранённых испытаний.")
    for row in rows:
        t = study.ask()
        p = suggest_params(t)
        if int(row["trial"]) != t.number + 1 or any(float(row[k]) != v for k, v in p.items()):
            raise ValueError("Журнал расходится с последовательностью параметров Optuna.")
        study.tell(t, float(row["val_macro_f1"]))
        if study.best_value != float(row["best_so_far"]):
            raise ValueError("Метрики в журнале не согласованы.")
    (RESULTS / path.name).write_bytes(path.read_bytes())
    save_json("best_params.json", study.best_params)
    print(f"Восстановлено {len(rows)} из {N_TRIALS} испытаний.")
    return len(rows)


def search(x_train, y_train, x_val, y_val, previous=None):
    idx = subset_indices(y_train, SEARCH_FRACTION)
    np.save(RESULTS / "search_indices.npy", idx)
    x, y = x_train[idx], y_train[idx]
    print(f"Optuna: число испытаний — {N_TRIALS}, эпох на испытание — {SEARCH_EPOCHS}, "
          f"train = {len(y)}, validation = {len(y_val)}.", flush=True)
    start = time.perf_counter()

    def objective(trial):
        p = suggest_params(trial)
        model = create_cnn(p, TRAIN_SEED)
        train_ds = batches(x, y, p["batch_size"], TRAIN_SEED)
        history, cost = fit_model(model, train_ds, SEARCH_EPOCHS)
        probs = model.predict(x_val, batch_size=256, verbose=0)
        if not np.isfinite(probs).all():
            raise ValueError("Некорректные вероятности. Проверь диапазон learning_rate.")
        metrics = scores(y_val, probs)
        trial.set_user_attr("accuracy", metrics["accuracy"])
        for name, value in cost.items():
            trial.set_user_attr(name, value)
        trial.set_user_attr("last_train_loss", float(history["loss"][-1]))
        return metrics["macro_f1"]  # Максимизируем Macro-F1 только на validation.

    def log_trial(study, trial):
        row = dict(trial=trial.number + 1, **trial.params, train_seed=TRAIN_SEED,
                   train_count=len(y), epochs=SEARCH_EPOCHS, val_macro_f1=trial.value,
                   best_so_far=study.best_value, val_accuracy=trial.user_attrs["accuracy"],
                   training_sec=trial.user_attrs["training_sec"],
                   peak_ram_mb=trial.user_attrs["peak_ram_mb"],
                   gpu_peak_mb=trial.user_attrs["gpu_peak_mb"],
                   last_train_loss=trial.user_attrs["last_train_loss"])
        with (RESULTS / "optuna_trials.csv").open("a", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row)
            if trial.number == 0:
                writer.writeheader()
            writer.writerow(row)
        if study.best_trial.number == trial.number:
            save_json("best_params.json", study.best_params)
        print(f"[{trial.number + 1:02}/{N_TRIALS}] Macro-F1 = {trial.value:.4f}, "
              f"рекорд = {study.best_value:.4f}, параметры = {trial.params}", flush=True)

    sampler = optuna.samplers.TPESampler(seed=OPTUNA_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    done = restore_trials(study, previous) if previous else 0
    study.optimize(objective, n_trials=N_TRIALS - done, n_jobs=1, callbacks=[log_trial])
    total = pd.read_csv(RESULTS / "optuna_trials.csv").training_sec.sum()
    summary = dict(completed=len(study.trials), best_trial=study.best_trial.number + 1,
                   val_macro_f1=study.best_value, train_count=len(y), validation_count=len(y_val),
                   epochs_per_trial=SEARCH_EPOCHS, resumed_after=done,
                   final_segment_sec=round(time.perf_counter()-start, 3),
                   total_training_sec=round(float(total), 3))
    save_json("search_summary.json", summary)
    print("Лучшие параметры:", study.best_params)
    return study.best_params, summary


# ========================= 5. РЕЗУЛЬТАТЫ =========================
def train_final(p, seed, x, y, xv, yv, save_model):
    print(f"\nОбучение на {len(y)} изображениях, seed = {seed}, фильтры = {filter_counts(p)}")
    model = create_cnn(p, seed)
    train_ds = batches(x, y, p["batch_size"], seed)
    val_ds = batches(xv, yv, 256)
    history, cost = fit_model(model, train_ds, FINAL_EPOCHS, val_ds)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    val = scores(yv, model.predict(xv, batch_size=256, verbose=0))
    if save_model:
        model.save(RESULTS / "best_model.keras")
        lines = []
        model.summary(print_fn=lines.append)
        (RESULTS / "model_summary.txt").write_text("\n".join(lines), encoding="utf-8")
        table = pd.DataFrame(history)
        table.index += 1
        table.to_csv(RESULTS / "history.csv", index_label="epoch")
        save_training_plots(RESULTS, history, "best_cnn")
    return dict(seed=seed, epochs_completed=len(history["loss"]), best_epoch=best_epoch,
                val_loss=float(history["val_loss"][best_epoch-1]),
                val_accuracy=val["accuracy"], val_macro_f1=val["macro_f1"], **cost)


def test_best_model(x_test, y_test):
    """Один проход по официальному test после завершения всех настроек."""
    keras.backend.clear_session()
    model = keras.models.load_model(RESULTS / "best_model.keras", compile=False)
    probs = model.predict(x_test, batch_size=256, verbose=0)
    predictions = probs.argmax(axis=1)
    test_loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y_test, probs))
    metrics = scores(y_test, probs)
    test_accuracy, macro_f1 = metrics["accuracy"], metrics["macro_f1"]
    report = classification_report(
        y_test, predictions, labels=list(range(10)), target_names=CLASS_NAMES,
        digits=4, zero_division=0,
    )
    print(f"Test loss: {float(test_loss):.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Macro-F1: {macro_f1:.4f}")
    print("\nОтчет по классам:\n" + report)
    (RESULTS / "classification_report.txt").write_text(
        f"Test loss: {float(test_loss):.6f}\n"
        f"Test Accuracy: {test_accuracy:.6f}\n"
        f"Test Macro-F1: {macro_f1:.6f}\n\n{report}",
        encoding="utf-8",
    )
    pd.DataFrame({
        "true_label": y_test,
        "true_class": [CLASS_NAMES[int(v)] for v in y_test],
        "predicted_label": predictions,
        "predicted_class": [CLASS_NAMES[int(v)] for v in predictions],
        "correct": y_test == predictions,
    }).to_csv(RESULTS / "predictions.csv", index=False, encoding="utf-8-sig")
    cm = save_confusion_matrix(RESULTS, y_test, predictions)
    result = {
        "test_loss": float(test_loss),
        "test_accuracy": test_accuracy,
        "test_macro_f1": macro_f1,
        "test_count": int(len(y_test)),
        "confusion_matrix": cm.tolist(),
    }
    (RESULTS / "final_test_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def predict_image(model_path, path):
    """Для нового изображения на тёмном фоне, как в Fashion-MNIST."""
    model = keras.models.load_model(model_path, compile=False)
    image = keras.utils.load_img(path, color_mode="grayscale", target_size=(28, 28))
    x = keras.utils.img_to_array(image)[None, ...] / 255.0
    probs = model(x, training=False).numpy()[0]
    for k in np.argsort(probs)[::-1][:3]:
        print(f"{CLASS_NAMES[k]} — {probs[k]:.2%}")


def benchmark_data_sizes(x, y, p):
    """Дополнительный замер по методичке. Один и тот же вариант CNN, без выбора по test."""
    rows = []
    for fraction in (0.25, 0.50, 1.0):
        model = create_cnn(p, TRAIN_SEED)
        start = time.perf_counter()
        idx = subset_indices(y, fraction)
        train_ds = batches(x[idx], y[idx], p["batch_size"], TRAIN_SEED)
        preparation_sec = time.perf_counter() - start
        _, cost = fit_model(model, train_ds, 1)
        rows.append(dict(percent=round(100*fraction), train_count=len(idx),
                         preparation_sec=round(preparation_sec, 3), **cost))
        print(f"Замер на {len(idx)} примерах: {cost['training_sec']} с за эпоху.")
        del model, train_ds
    pd.DataFrame(rows).to_csv(RESULTS / "benchmark_data_sizes.csv", index=False,
                              encoding="utf-8-sig")


def record_settings(source, args):
    save_json("settings.json", dict(
        split_seed=SPLIT_SEED, train_seed=TRAIN_SEED, optuna_seed=OPTUNA_SEED,
        extra_seeds=args.extra_seeds, validation_fraction=VALIDATION_FRACTION,
        search_enabled=not (args.manual or args.params), n_trials=N_TRIALS,
        search_epochs=SEARCH_EPOCHS, search_fraction=SEARCH_FRACTION, final_epochs=FINAL_EPOCHS,
        depth_range=DEPTH_RANGE, first_filters_range=FILTERS_RANGE,
        dropout_range=DROPOUT_RANGE, learning_rate_range=LR_RANGE,
        dense_choices=DENSE_CHOICES, batch_choices=BATCH_CHOICES,
        validation_only=args.validation_only, benchmark=args.benchmark))
    save_json("system_info.json", dict(
        date=datetime.now().isoformat(timespec="seconds"), python=sys.version,
        platform=platform.platform(), processor=platform.processor() or platform.machine(),
        logical_cpu_count=psutil.cpu_count(), total_ram_gib=round(psutil.virtual_memory().total/2**30, 2),
        gpu=[str(device) for device in tf.config.list_physical_devices("GPU")],
        tensorflow=tf.__version__, keras=keras.__version__, optuna=optuna.__version__,
        numpy=np.__version__, scikit_learn=sklearn.__version__, pandas=pd.__version__,
        matplotlib=matplotlib.__version__, psutil=psutil.__version__, dataset_source=source))


def check_params(p):
    required = {"depth", "first_filters", "dense_units", "batch_size", "dropout", "learning_rate"}
    if not isinstance(p, dict) or set(p) != required:
        raise ValueError(f"В параметрах нужны ровно эти поля: {sorted(required)}")
    for key in ("depth", "first_filters", "dense_units", "batch_size"):
        if type(p[key]) is not int or p[key] < 1:
            raise ValueError(f"{key} должен быть положительным целым числом.")
    if p["depth"] > 4:
        raise ValueError("После четырёх MaxPooling размер 28×28 уменьшается до 1×1.")
    if not 0 <= p["dropout"] < 1 or not 0 < p["learning_rate"] < np.inf:
        raise ValueError("Нужно 0 ≤ dropout < 1 и learning_rate > 0.")


def check_settings(args):
    seeds = [SPLIT_SEED, OPTUNA_SEED, TRAIN_SEED, *args.extra_seeds]
    if not all(type(s) is int and 0 <= s < 2**32 for s in seeds):
        raise ValueError("Используй целые сиды от 0 до 4294967295.")
    if len(set(seeds[2:])) != len(seeds[2:]):
        raise ValueError("Укажи разные сиды для основного и дополнительных обучений.")
    if FINAL_EPOCHS < 1:
        raise ValueError("Нужна хотя бы одна эпоха.")
    if args.manual or args.params:
        return
    if not (N_TRIALS >= 1 and SEARCH_EPOCHS >= 1 and 0 < SEARCH_FRACTION <= 1):
        raise ValueError("Проверь N_TRIALS, SEARCH_EPOCHS и SEARCH_FRACTION.")
    if not (1 <= DEPTH_RANGE[0] <= DEPTH_RANGE[1] <= 4):
        raise ValueError("Выбери от 1 до 4 блоков для входа 28×28.")
    lo, hi, step = FILTERS_RANGE
    if not (0 < lo <= hi and step > 0 and (hi-lo) % step == 0):
        raise ValueError("Проверь границы фильтров. Разность должна делиться на шаг.")
    lo, hi, step = DROPOUT_RANGE
    if not (0 <= lo <= hi < 1 and step > 0 and np.isclose((hi-lo)/step, round((hi-lo)/step))):
        raise ValueError("Проверь диапазон Dropout и его шаг. Максимум меньше 1.")
    if not (0 < LR_RANGE[0] <= LR_RANGE[1] < np.inf):
        raise ValueError("Проверь границы скорости обучения. Обе должны быть положительными.")
    for choices in (DENSE_CHOICES, BATCH_CHOICES):
        if not choices or any(type(v) is not int or v <= 0 for v in choices):
            raise ValueError("Для dense_units и batch_size нужны списки положительных целых.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="V23. По умолчанию поиск Optuna и итоговая CNN.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manual", action="store_true", help="взять MANUAL_PARAMS без Optuna")
    mode.add_argument("--params", type=Path, help="использовать готовый best_params.json без поиска")
    mode.add_argument("--resume", type=Path, help="продолжить поиск из папки прерванного запуска")
    mode.add_argument("--predict", type=Path, nargs=2, metavar=("MODEL", "IMAGE"),
                      help="предсказание для изображения из файла без обучения")
    parser.add_argument("--seed", type=int, help="заменить TRAIN_SEED на один запуск")
    parser.add_argument("--epochs", type=int, help="изменить только число финальных эпох")
    parser.add_argument("--extra-seeds", type=int, nargs="+", default=[],
                        help="повторить итоговую конфигурацию на этих сидах для оценки разброса")
    parser.add_argument("--benchmark", action="store_true", help="замер на 25, 50, 100 процентах train")
    parser.add_argument("--validation-only", action="store_true", help="пропустить оценку на test")
    parser.add_argument("--trials", type=int, help="число испытаний Optuna в этом запуске")
    parser.add_argument("--search-only", action="store_true", help="только подбор, без полного обучения и теста")
    args = parser.parse_args(argv)
    if (args.search_only or args.trials is not None) and (args.params or args.manual or args.predict):
        parser.error("Для поиска не указывайте --params, --manual или --predict.")
    if args.search_only:
        if args.benchmark or args.extra_seeds or args.epochs is not None:
            parser.error("При --search-only итоговая сеть не обучается.")
        args.validation_only = True
    return args


def finish(p, args, x, y, xv, yv, xt, yt, summary, load_sec, prep_sec):
    """Финальную конфигурацию выбираем до этой функции. Сид по метрике не подбираем."""
    check_params(p)
    save_json("best_params.json", p)
    first = train_final(p, TRAIN_SEED, x, y, xv, yv, save_model=True)
    save_json("best_model_info.json", dict(params=p, filters=filter_counts(p), **first))
    rows = [first]
    for seed in args.extra_seeds:
        rows.append(train_final(p, seed, x, y, xv, yv, save_model=False))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "seeds.csv", index=False, encoding="utf-8-sig")
    if len(df) > 1:
        stats = df[["val_accuracy", "val_macro_f1"]].agg(["mean", "std"])
        stats.to_csv(RESULTS / "seed_stats.csv", encoding="utf-8-sig")
        print("Среднее и выборочное стандартное отклонение на validation:\n", stats)

    simple = baseline(x, y, xv, yv)
    comparison = [dict(method="Nearest centroid", **simple),
                  dict(method="CNN", accuracy=first["val_accuracy"], macro_f1=first["val_macro_f1"])]
    pd.DataFrame(comparison).to_csv(RESULTS / "validation_comparison.csv", index=False,
                                    encoding="utf-8-sig")
    save_class_counts(RESULTS, y, "train_class_distribution.png", "Классы обучающей выборки")
    save_class_counts(RESULTS, yv, "validation_class_distribution.png", "Классы валидационной выборки")
    if args.benchmark:
        benchmark_data_sizes(x, y, p)
    test = None
    if not args.validation_only:
        save_class_counts(RESULTS, yt, "test_class_distribution.png", "Классы тестовой выборки")
        test = test_best_model(xt, yt)
    save_json("final_results.json", dict(variant="V23", dataset="Fashion-MNIST",
              train_count=len(y), validation_count=len(yv), data_load_sec=load_sec,
              data_preparation_sec=prep_sec, search=summary, params=p, filters=filter_counts(p),
              main_run=first, baseline_validation=simple, test=test))
    print(f"\nCNN на validation: Accuracy = {first['val_accuracy']:.4f}, "
          f"Macro-F1 = {first['val_macro_f1']:.4f}")
    print("Результаты:", RESULTS)


def main(argv=None):
    global RESULTS, TRAIN_SEED, FINAL_EPOCHS, N_TRIALS
    args = parse_args(argv)
    if args.trials is not None:
        N_TRIALS = args.trials
    configure_tensorflow()
    if args.predict:
        predict_image(*(input_path(item) for item in args.predict))
        return
    if args.seed is not None:
        TRAIN_SEED = args.seed
    if args.epochs is not None:
        FINAL_EPOCHS = args.epochs
    check_settings(args)
    p = MANUAL_PARAMS if args.manual else None
    if args.params:
        p = json.loads(input_path(args.params).read_text(encoding="utf-8-sig"))
        check_params(p)
    elif args.manual:
        check_params(p)
    RESULTS = RUNS / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    RESULTS.mkdir(parents=True, exist_ok=False)
    print("V23. Папка запуска:", RESULTS)
    print(f"Сиды: split={SPLIT_SEED}, train={TRAIN_SEED}, Optuna={OPTUNA_SEED}")
    a, b, c, d, source, load_sec = load_dataset()
    record_settings(source, args)
    x, y, xv, yv, xt, yt, prep_sec = prepare_data(a, b, c, d)
    del a, b, c, d
    summary = None
    if p is None:
        p, summary = search(x, y, xv, yv, args.resume)
        plot_search(RESULTS)
        if args.search_only:
            print("Поиск завершён. Параметры:", RESULTS / "best_params.json")
            return
    finish(p, args, x, y, xv, yv, xt, yt, summary, load_sec, prep_sec)


if __name__ == "__main__":
    main()
