"""Пункт 3. Среднее, минимальное и максимальное значения по столбцам."""
from p1_generate import load_data

df = load_data()

print("Средние значения:")
print(df.mean(), end="\n\n")
print("Минимальные значения:")
print(df.min(), end="\n\n")
print("Максимальные значения:")
print(df.max())
