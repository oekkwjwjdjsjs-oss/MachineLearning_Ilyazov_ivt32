"""Пункт 2 (б). График y(x2) при x1 = const."""
from matplotlib import pyplot as plt

from p1_generate import f, load_data

df = load_data()

x1_const = df["x1"].iloc[len(df) * 3 // 4]   # значение из файла: x1 ≈ 0.7
y = f(x1_const, df["x2"])

plt.figure("y(x2)")
plt.plot(df["x2"], y, linestyle="-", color="green", label="y(x2)")
plt.scatter(df["x2"], y, s=8, color="red", label="точки y")
plt.xlabel("x2")
plt.ylabel("y")
plt.title(f"График y(x2) при x1 = {x1_const:.3f}")
plt.legend()
plt.grid(True)
plt.show()
