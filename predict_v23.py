# -*- coding: utf-8 -*-
"""Открыть этот файл в VS Code и нажать ▶ «Запустить файл Python».
Понадобятся TensorFlow и Pillow из окружения, в котором обучалась сеть.
Можно выбирать файлы в разных папках. Программа только распознаёт изображения.
"""
import os
import sys
import queue
import threading
from pathlib import Path

print("Открываю окно распознавания Fashion-MNIST…", flush=True)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:
    raise SystemExit("В этом Python отсутствует tkinter. Выбери в VS Code Python с поддержкой Tcl/Tk.")

from config import CLASS_NAMES as CLASSES, CONTROL, ROOT


def load_cnn(path):
    from tensorflow import keras
    model = keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (28, 28, 1) or tuple(model.output_shape[1:]) != (10,):
        raise ValueError("Для V23 нужна CNN с входом 28×28×1 и десятью выходами.")
    return model


def classify(model, path):
    from tensorflow import keras
    # Та же обработка, что в main_v23_optuna.py в режиме --predict.
    image = keras.utils.load_img(path, color_mode="grayscale", target_size=(28, 28))
    pixels = keras.utils.img_to_array(image)[None, ...] / 255.0
    probs = model(pixels, training=False).numpy()[0]
    top = sorted(range(10), key=lambda k: float(probs[k]), reverse=True)[:3]
    return image, [(CLASSES[k], float(probs[k])) for k in top]


class Window:
    def __init__(self, root):
        self.root, self.model, self.events = root, None, queue.Queue()
        root.title("V23   •   Распознавание одежды")
        root.configure(bg="#f0f5f6")
        root.resizable(False, False)
        panel = tk.Frame(root, bg="white", padx=24, pady=20)
        panel.pack(padx=16, pady=16)

        def label(parent, text, size=11, bold=False, color="#18374a", **kw):
            return tk.Label(parent, text=text, fg=color, background="white", anchor="w",
                            justify="left", font=("Segoe UI", size, "bold" if bold else "normal"), **kw)

        def button(text, fn):
            return tk.Button(panel, text=text, command=fn, relief="flat", fg="white",
                             bg="#08675c", activebackground="#08534b", activeforeground="white",
                             disabledforeground="#bdcfcc", font=("Segoe UI", 11, "bold"),
                             pady=6, cursor="hand2")

        label(panel, "Распознавание одежды", 18, True).pack(fill="x")
        label(panel, "Fashion-MNIST   /   10 классов   /   Без обучения", 10,
              color="#517181").pack(fill="x", pady=(2, 14))
        self.model_btn = button("1. Выбрать модель .keras", self.choose_model)
        self.model_btn.pack(fill="x")
        self.image_btn = button("2. Выбрать картинку", self.choose_image)
        self.image_btn.pack(fill="x", pady=(7, 0))
        self.image_btn.config(state="disabled")
        self.status = label(panel, "Выбери файл best_model.keras.", 11, True,
                            color="#08675c", wraplength=440)
        self.status.pack(fill="x", pady=(14, 8))
        body = tk.Frame(panel, bg="white")
        body.pack(fill="x")
        preview = tk.Frame(body, bg="#eaf1f3", width=140, height=140)
        preview.pack(side="left")
        preview.pack_propagate(False)
        self.picture = tk.Label(preview, text="Вход сети\n28 × 28", bg="#eaf1f3",
                                fg="#567383", font=("Segoe UI", 11), borderwidth=0)
        self.picture.pack(expand=True, fill="both")
        self.result = label(body, "Здесь появятся три\nнаиболее вероятных класса.", 11)
        self.result.pack(side="left", padx=(18, 0))
        label(panel, "Лучше всего подходит один светлый предмет на тёмном фоне.",
              10, color="#517181", wraplength=440).pack(fill="x", pady=(14, 0))
        root.lift()
        root.attributes("-topmost", True)
        root.after(1000, lambda: root.attributes("-topmost", False))

    def show(self, text):
        print(text, flush=True)
        self.status.config(text=text)

    def choose_model(self):
        path = filedialog.askopenfilename(initialdir=str(CONTROL), parent=self.root, title="Выбери обученную модель V23",
                                          filetypes=[("Модель Keras", "*.keras")])
        if path:
            self.model = None
            self.show("Загружаю TensorFlow и модель. Подожди…")
            self.start("model", path)

    def choose_image(self):
        path = filedialog.askopenfilename(initialdir=str(ROOT), parent=self.root, title="Выбери изображение",
                    filetypes=[("Изображения", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Все файлы", "*.*")])
        if path:
            self.show("Распознаю изображение…")
            self.start("image", path)

    def start(self, kind, path):
        self.result.config(text="")
        self.picture.config(image="", text="Вход сети\n28 × 28")
        for btn in (self.model_btn, self.image_btn):
            btn.config(state="disabled")

        def worker():
            try:
                value = load_cnn(path) if kind == "model" else classify(self.model, path)
                self.events.put((kind, path, value))
            except Exception as exc:
                self.events.put(("error", path, exc))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(80, self.poll)

    def poll(self):
        try:
            kind, path, value = self.events.get_nowait()
        except queue.Empty:
            self.root.after(80, self.poll)
            return
        self.model_btn.config(state="normal")
        try:
            if kind == "error":
                raise value
            if kind == "model":
                self.model = value
                self.show("Модель загружена. Теперь выбери картинку.")
            else:
                from PIL import Image, ImageTk
                image, results = value
                self.photo = ImageTk.PhotoImage(image.resize((140, 140), Image.Resampling.NEAREST))
                self.picture.config(image=self.photo, text="")
                self.show("Результат для " + Path(path).name)
                lines = [f"{name}   {score:.2%}".replace(".", ",") for name, score in results]
                self.result.config(text="\n\n".join(lines))
                print("\n".join(lines), flush=True)
        except Exception as exc:
            self.show("Не удалось открыть файл. Попробуй ещё раз.")
            detail = f"{type(exc).__name__} — {exc}"
            if isinstance(exc, ImportError):
                detail += ("\n\nВ VS Code выбери тот же интерпретатор Python, что при обучении."
                           "\nЕсли библиотек нет, команда для PowerShell\n"
                           f'& "{sys.executable}" -m pip install tensorflow pillow')
            print(detail, flush=True)
            messagebox.showerror("V23 — ошибка", detail, parent=self.root)
        finally:
            self.image_btn.config(state="normal" if self.model is not None else "disabled")


if __name__ == "__main__":
    window = tk.Tk()
    app = Window(window)
    window.mainloop()
