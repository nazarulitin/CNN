"""Время эпохи и пиковая память процесса на 25, 50 и 100 % исходного train."""
import json
from datetime import datetime
import numpy as np
from config import MAIN, DATA, RUNS
from src.idx import read_idx_images, read_idx_labels


def main():
    import main_v23_optuna as m
    m.configure_tensorflow()
    params = json.loads((MAIN / "best_params.json").read_text(encoding="utf-8-sig"))
    with np.load(MAIN / "split_indices.npz") as split:
        train = split["train_indices"]
    x = read_idx_images(DATA / "train-images-idx3-ubyte")[train, ..., None].astype("float32") / 255
    y = read_idx_labels(DATA / "train-labels-idx1-ubyte")[train].astype("int64")
    m.RESULTS = RUNS / datetime.now().strftime("benchmark_%Y%m%d_%H%M%S_%f")
    m.RESULTS.mkdir(exist_ok=False, parents=True)
    m.save_json("benchmark_config.json", {"params": params, "seed": m.TRAIN_SEED,
                                          "split": "reference_results/windows/split_indices.npz"})
    m.benchmark_data_sizes(x, y, params)
    print("Таблица измерений:", m.RESULTS / "benchmark_data_sizes.csv")


if __name__ == "__main__":
    main()
