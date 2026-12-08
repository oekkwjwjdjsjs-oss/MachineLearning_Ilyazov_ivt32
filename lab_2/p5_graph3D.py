"""Пункт 5. 3D-график y(x1, x2) в отдельном окне (mplot3d)."""
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (регистрирует 3d-проекцию)

from p1_generate import f, load_data

df = load_data()

# Сетка по диапазонам из файла — для построения поверхности
X1, X2 = np.meshgrid(
    np.linspace(df["x1"].min(), df["x1"].max(), 100),
    np.linspace(df["x2"].min(), df["x2"].max(), 100),
)
Y = f(X1, X2)

fig = plt.figure("3D график y(x1, x2)")   # отдельное окно
ax = fig.add_subplot(111, projection="3d")

surf = ax.plot_surface(X1, X2, Y, cmap="viridis", alpha=0.8)
ax.scatter(df["x1"], df["x2"], df["y"], color="red", s=4, label="точки из generated.csv")

fig.colorbar(surf, ax=ax, shrink=0.6, label="y")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("y")
ax.set_title(r"$y = \tan(x_1) \cdot \mathrm{ctg}(x_2)$")
ax.legend()

plt.show()
