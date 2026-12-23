"""Чтение оригинальных IDX и их gzip-копий."""
import gzip
import struct
import numpy as np

IDX_CANDIDATES = {
    "train_images": ("train-images-idx3-ubyte", "train-images-idx3-ubyte.gz"),
    "train_labels": ("train-labels-idx1-ubyte", "train-labels-idx1-ubyte.gz"),
    "test_images": ("t10k-images-idx3-ubyte", "t10k-images-idx3-ubyte.gz"),
    "test_labels": ("t10k-labels-idx1-ubyte", "t10k-labels-idx1-ubyte.gz"),
}


def open_idx(path):
    return gzip.open(path, "rb") if str(path).lower().endswith(".gz") else open(path, "rb")


def read_idx_images(path):
    with open_idx(path) as stream:
        header = stream.read(16)
        if len(header) != 16:
            raise ValueError(f"Неполный заголовок IDX изображений: {path}")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(f"Неверный IDX-код изображений {magic}: {path}")
        raw = stream.read()
    if len(raw) != count * rows * cols:
        raise ValueError(f"Размер IDX-файла не совпадает с заголовком: {path}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, rows, cols).copy()


def read_idx_labels(path):
    with open_idx(path) as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError(f"Неполный заголовок IDX меток: {path}")
        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"Неверный IDX-код меток {magic}: {path}")
        raw = stream.read()
    if len(raw) != count:
        raise ValueError(f"Количество IDX-меток не совпадает с заголовком: {path}")
    return np.frombuffer(raw, dtype=np.uint8).copy()
