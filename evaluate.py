"""Оценка готовой CNN на зафиксированной валидационной выборке без обучения."""
import argparse
import json
from pathlib import Path
import numpy as np
from config import DATA, CONTROL, input_path
from src.idx import read_idx_images, read_idx_labels


def evaluate(model_path, split_path):
    import main_v23_optuna as m
    m.configure_tensorflow()
    with np.load(split_path, allow_pickle=False) as split:
        train, val = split["train_indices"], split["validation_indices"]
    if not np.array_equal(np.sort(np.r_[train, val]), np.arange(60000)) or len(val) != 12000:
        raise ValueError("Нужно непересекающееся разбиение 48 000 / 12 000.")
    x = read_idx_images(DATA / "train-images-idx3-ubyte")[val, ..., None].astype("float32") / 255.
    y = read_idx_labels(DATA / "train-labels-idx1-ubyte")[val]
    model = m.keras.models.load_model(model_path, compile=False)
    if model.input_shape[1:] != (28, 28, 1) or model.output_shape[1:] != (10,):
        raise ValueError("Ожидается модель с одним входом 28×28×1 и десятью выходами.")
    probs = model.predict(x, batch_size=256, verbose=0)
    if not np.isfinite(probs).all():
        raise ValueError("Некорректные вероятности.")
    metrics = m.scores(y, probs)
    print(f"Валидация: {len(val)} изображений. Верно: {np.count_nonzero(probs.argmax(1) == y)}.")
    print(f"Accuracy = {metrics['accuracy']:.6f}, Macro-F1 = {metrics['macro_f1']:.6f}")
    if model_path.resolve() == (CONTROL / "best_model.keras").resolve() and split_path.resolve() == (CONTROL / "split_indices.npz").resolve():
        saved = json.loads((CONTROL / "best_model_info.json").read_text(encoding="utf-8"))
        for key in ("accuracy", "macro_f1"):
            print(f"Отклонение {key} от контрольного запуска: {metrics[key] - saved['val_' + key]:+.6f}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=CONTROL / "best_model.keras")
    parser.add_argument("--split", type=Path, help="по умолчанию split_indices.npz рядом с моделью")
    args = parser.parse_args()
    path = input_path(args.model)
    split = input_path(args.split) if args.split else path.parent / "split_indices.npz"
    evaluate(path, split)
