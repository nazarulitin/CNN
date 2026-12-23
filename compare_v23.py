"""Сравнение глубины CNN и числа фильтров на трёх сидах. Приложение В."""
import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path
import numpy as np
from config import MAIN, DATA
from src.idx import read_idx_images, read_idx_labels


def compare(stream):
    import main_v23_optuna as m
    m.configure_tensorflow()
    params = json.loads((MAIN / "best_params.json").read_text(encoding="utf-8-sig"))
    x = read_idx_images(DATA / "train-images-idx3-ubyte")
    y = read_idx_labels(DATA / "train-labels-idx1-ubyte").astype("int64")
    with np.load(MAIN / "split_indices.npz") as split:
        a = split["train_indices"][np.load(MAIN / "search_indices.npy")]
        v = split["validation_indices"]
    if len(a) != 12000 or len(v) != 12000 or np.intersect1d(a, v).size:
        raise ValueError("Неверное разбиение короткого эксперимента.")
    xt = x[a, ..., None].astype("float32") / 255
    xv = x[v, ..., None].astype("float32") / 255
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["depth", "filters", "seed", "accuracy", "macro_f1", "seconds", "params"])
    for depth, filters, seed in product((1, 2, 3), (8, 16, 24, 32), (42, 123, 2026)):
        cfg = dict(params, depth=depth, first_filters=filters)
        model = m.create_cnn(cfg, seed)
        ds = m.batches(xt, y[a], cfg["batch_size"], seed)
        _, cost = m.fit_model(model, ds, 2)
        prediction = model.predict(xv, batch_size=256, verbose=0)
        z = m.scores(y[v], prediction)
        writer.writerow([depth, filters, seed, z["accuracy"], z["macro_f1"],
                         cost["training_sec"], model.count_params()])
        stream.flush()
        del model, ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="новый CSV-файл, по умолчанию вывод в терминал")
    args = parser.parse_args()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            compare(stream)
    else:
        compare(sys.stdout)
