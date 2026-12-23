"""Одна архитектура CNN, пакетная обработка и расчёт метрик."""
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, f1_score
from .resources import ProcessMemoryMonitor, reset_gpu_peak, gpu_peak_mb


def batches(x, y, batch_size, seed=None):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if seed is not None:
        ds = ds.shuffle(min(len(x), 10000), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(1)


# ========================= 3. ОДНА CNN =========================
def filter_counts(p):
    return [p["first_filters"] * 2**i for i in range(p["depth"])]


def create_cnn(p, seed):
    # Новое испытание начинает обучение с нуля, без весов предыдущего.
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)  # одновременно Python, NumPy и TensorFlow
    model = keras.Sequential(name="Fashion_MNIST_CNN")
    model.add(layers.Input(shape=(28, 28, 1)))
    for i, count in enumerate(filter_counts(p), 1):
        model.add(layers.Conv2D(count, 3, padding="same", activation="relu", name=f"conv_{i}"))
        model.add(layers.MaxPooling2D(2, name=f"pool_{i}"))
    model.add(layers.Flatten())
    model.add(layers.Dense(p["dense_units"], activation="relu"))
    model.add(layers.Dropout(p["dropout"], seed=seed))
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=p["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def scores(y, probabilities):
    predicted = probabilities.argmax(axis=1)
    return {"accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, average="macro",
                                       labels=range(10), zero_division=0))}


def fit_model(model, train_ds, epochs, val_ds=None):
    monitor = ProcessMemoryMonitor()
    reset_gpu_peak()
    monitor.start()
    start = time.perf_counter()
    callbacks = []
    if val_ds is not None:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                     restore_best_weights=True))
    try:
        history = model.fit(train_ds, epochs=epochs, shuffle=False, validation_data=val_ds,
                            callbacks=callbacks, verbose=2 if val_ds is not None else 0)
    finally:
        elapsed = time.perf_counter() - start
        peak = monitor.stop()
    return history.history, dict(training_sec=round(elapsed, 3), peak_ram_mb=peak,
                                 gpu_peak_mb=gpu_peak_mb())


def baseline(x, y, xv, yv):
    """Базовая линия без нейросети. Класс ближайшего среднего изображения."""
    centers = np.stack([x[y == k].mean(axis=0).ravel() for k in range(10)])
    # Вычитаем общий для всех классов квадрат нормы изображения.
    similarity = 2 * xv.reshape(len(xv), -1) @ centers.T - (centers**2).sum(axis=1)
    return scores(yv, similarity)
