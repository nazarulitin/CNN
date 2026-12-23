"""Измерение времени и потребления памяти процесса."""
import os
import threading
import time
import psutil
import tensorflow as tf


class ProcessMemoryMonitor:
    """Периодически измеряет peak RSS процесса; показывает RAM процесса, не всей ОС."""
    def __init__(self, interval=0.05):
        self.process = psutil.Process(os.getpid())
        self.interval = interval
        self.peak_mb = 0.0
        self.running = False
        self.thread = None

    def _poll(self):
        while self.running:
            try:
                self.peak_mb = max(
                    self.peak_mb,
                    self.process.memory_info().rss / (1024 ** 2),
                )
            except (psutil.Error, OSError):
                pass
            time.sleep(self.interval)

    def start(self):
        self.peak_mb = self.process.memory_info().rss / (1024 ** 2)
        self.running = True
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        try:
            self.peak_mb = max(
                self.peak_mb,
                self.process.memory_info().rss / (1024 ** 2),
            )
        except (psutil.Error, OSError):
            pass
        return round(self.peak_mb, 2)


def reset_gpu_peak():
    for index, _ in enumerate(tf.config.list_physical_devices("GPU")):
        try:
            tf.config.experimental.reset_memory_stats(f"GPU:{index}")
        except Exception:
            pass


def gpu_peak_mb():
    result = []
    for index, _ in enumerate(tf.config.list_physical_devices("GPU")):
        try:
            item = tf.config.experimental.get_memory_info(f"GPU:{index}")
            result.append(round(item.get("peak", 0) / (1024 ** 2), 2))
        except Exception:
            result.append(None)
    return result if result else None
