"""Пункт 2 (а). График y(x1) при x2 = const."""
from matplotlib import pyplot as plt

from p1_generate import f, load_data

df = load_data()

x2_const = df["x2"].iloc[len(df) // 4]    # значение из файла: x2 ≈ 0.875
y = f(df["x1"], x2_const)

plt.figure("y(x1)")
plt.plot(df["x1"], y, linestyle="-", color="blue", label="y(x1)")
plt.scatter(df["x1"], y, s=8, color="red", label="точки y")
plt.xlabel("x1")
plt.ylabel("y")
plt.title(f"График y(x1) при x2 = {x2_const:.3f}")
plt.legend()
plt.grid(True)
plt.show()
