"""Проверка журналов и сводка метрик по классам. Достаточно NumPy."""
import numpy as np
from config import MAIN, CLASS_NAMES
from verify_results import read_json, verify


def main():
    verify()
    cm = np.array(read_json(MAIN / "final_test_results.json")["confusion_matrix"])
    print("\nОфициальный тест основного запуска. Строки матрицы — истинные классы.")
    print(f"{'Класс':<16}{'Верно':>8}{'Ошибок':>9}{'Precision':>12}{'Recall':>10}{'F1':>10}")
    for i, label in enumerate(CLASS_NAMES):
        actual, predicted, tp = cm[i].sum(), cm[:, i].sum(), cm[i, i]
        print(f"{label:<16}{tp:>8}{actual-tp:>9}{tp/max(predicted,1):>12.4f}"
              f"{tp/actual:>10.4f}{2*tp/(actual+predicted):>10.4f}")
    pairs = np.triu(cm + cm.T, k=1)
    i, j = np.unravel_index(pairs.argmax(), pairs.shape)
    total = cm.sum() - cm.trace()
    print(f"\nЧаще всего сеть путает классы «{CLASS_NAMES[i]}» и «{CLASS_NAMES[j]}».")
    print(f"В обе стороны: {cm[i,j]} + {cm[j,i]} = {pairs[i,j]} из {total} ошибок.")


if __name__ == "__main__":
    main()
