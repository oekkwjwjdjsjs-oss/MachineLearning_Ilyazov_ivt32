"""Пункт 1. Генерация CSV-файла с помощью pandas и linspace.

Вариант 15: y = tan(x1) * ctg(x2)

Этот файл также служит общим модулем для остальных скриптов:
в нём лежат функция f, путь к CSV и функция load_data().

Диапазоны выбраны так, чтобы не попасть в точки разрыва:
  tan(x1) разрывен при x1 = ±pi/2 ≈ ±1.571  -> берём x1 из [-1.4; 1.4]
  ctg(x2) разрывен при x2 = 0 и x2 = pi ≈ 3.142 -> берём x2 из [0.2; 2.9]
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Папка, в которой лежит этот скрипт: все файлы читаются и пишутся рядом с ним,
# независимо от того, из какой папки открыт терминал
BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "generated.csv"

N = 500  # > 400 строк


def f(x1, x2):
    """Функция варианта 15: y = tan(x1) * ctg(x2). В numpy нет ctg, поэтому 1/tan."""
    return np.tan(x1) / np.tan(x2)


def generate():
    """Создаёт generated.csv и возвращает DataFrame."""
    x1 = np.linspace(-1.4, 1.4, N)
    x2 = np.linspace(0.2, 2.9, N)
    y = f(x1, x2)

    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    df.to_csv(CSV_PATH, index=False)
    print(f"Файл {CSV_PATH} создан, строк: {len(df)}")
    return df


def load_data():
    """Читает generated.csv; если файла ещё нет — сначала создаёт его."""
    if not CSV_PATH.exists():
        print("generated.csv не найден, генерирую...")
        generate()
    return pd.read_csv(CSV_PATH)


# Этот блок выполняется только при прямом запуске файла,
# но не при импорте из других скриптов
if __name__ == "__main__":
    df = generate()
    print(df.head())
