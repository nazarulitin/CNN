"""Сохранение графиков и матрицы ошибок без графического интерфейса."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from config import CLASS_NAMES


def save_class_counts(folder, y, filename, title):
    counts = np.bincount(y, minlength=10)
    plt.figure(figsize=(10, 5))
    plt.bar(range(10), counts, color="#3976a8")
    plt.xticks(range(10), CLASS_NAMES, rotation=35, ha="right")
    plt.ylabel("Количество изображений")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(folder / filename, dpi=160)
    plt.close()


def save_training_plots(folder, history, prefix):
    hist = history
    epochs = range(1, len(hist["loss"]) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, hist["loss"], marker="o", label="Train loss")
    if "val_loss" in hist:
        plt.plot(epochs, hist["val_loss"], marker="o", label="Validation loss")
    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.title(f"Функция потерь — {prefix}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / f"{prefix}_loss.png", dpi=160)
    plt.close()

    if "accuracy" in hist:
        plt.figure(figsize=(9, 5))
        plt.plot(epochs, hist["accuracy"], marker="o", label="Train accuracy")
        if "val_accuracy" in hist:
            plt.plot(epochs, hist["val_accuracy"], marker="o", label="Validation accuracy")
        plt.xlabel("Эпоха")
        plt.ylabel("Accuracy")
        plt.title(f"Точность — {prefix}")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(folder / f"{prefix}_accuracy.png", dpi=160)
        plt.close()


def save_confusion_matrix(folder, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    display = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(12, 10))
    display.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title("Матрица ошибок — официальная тестовая выборка")
    plt.tight_layout()
    plt.savefig(folder / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    return cm


def plot_search(folder):
    df = pd.read_csv(folder / "optuna_trials.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(df.trial, df.val_macro_f1, color="#336b9e", s=32, label="Испытание")
    ax.step(df.trial, df.best_so_far, where="post", color="#ba5019", label="Лучшее к этому шагу")
    ax.set(title="Подбор параметров CNN", xlabel="Номер испытания", ylabel="Macro-F1 на validation")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder / "optuna_history.png", dpi=160)
    plt.close(fig)
    # Группировка описывает реально проверенные сочетания, без вывода о причинности.
    comparison = df.groupby(["depth", "first_filters"], as_index=False).agg(
        trials=("trial", "count"), mean_macro_f1=("val_macro_f1", "mean"),
        best_macro_f1=("val_macro_f1", "max"), mean_time_sec=("training_sec", "mean"))
    comparison.to_csv(folder / "depth_filters.csv", index=False, encoding="utf-8-sig")
