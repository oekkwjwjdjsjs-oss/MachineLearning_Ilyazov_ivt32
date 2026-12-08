"""
Лабораторная работа №3. Линейная регрессия.
Вариант 15: ISTANBUL STOCK EXCHANGE (UCI), файл data_akbilgic.xlsx

Запуск:
    python lab3_regression.py                      # ищет data_akbilgic.xlsx рядом со скриптом
    python lab3_regression.py путь/к/файлу.xlsx    # или .csv

Столбцы датасета:
    date, ISE (TL), ISE (USD), SP, DAX, FTSE, NIKKEI, BOVESPA, EU, EM
Целевая переменная: ISE (USD) - доходность индекса Стамбульской биржи в долларах.
Признаки: SP, DAX, FTSE, NIKKEI, BOVESPA, EU, EM - доходности мировых индексов.
(Столбец ISE (TL) в признаки не берём - он почти дублирует цель.)
"""
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", message="Could not infer format")

SEED = 42
TEST_SIZE = 0.2
MAX_DEGREE = 6          # максимальная степень полинома в пункте 4
REG_DEGREE = 3          # степень полинома, на которой исследуем регуляризацию (пункт 5)
ALPHAS = np.logspace(-4, 5, 36)

COLUMNS = ["ISE_TL", "ISE_USD", "SP", "DAX", "FTSE", "NIKKEI", "BOVESPA", "EU", "EM"]
TARGET = "ISE_USD"
FEATURES = ["SP", "DAX", "FTSE", "NIKKEI", "BOVESPA", "EU", "EM"]


# ----------------------------------------------------------------------------
# Загрузка данных
# ----------------------------------------------------------------------------
def load_data(path):
    """В исходном xlsx две строки заголовка, поэтому читаем без заголовка
    и оставляем только строки, где первый столбец - дата."""
    if path.lower().endswith(".csv"):
        raw = pd.read_csv(path, header=None)
    else:
        raw = pd.read_excel(path, header=None)

    dates = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    raw = raw[dates.notna()]
    df = raw.iloc[:, 1:10].apply(pd.to_numeric, errors="coerce")
    df.columns = COLUMNS
    return df.dropna().reset_index(drop=True)


# ----------------------------------------------------------------------------
# Пункт 1. Ручное разбиение на обучающую и тестовую выборки
# ----------------------------------------------------------------------------
def my_train_test_split(X, y, test_size=0.2, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    n_test = int(round(len(X) * test_size))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def metrics(model, X, y):
    pred = model.predict(X)
    return {
        "MSE": mean_squared_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
    }


def make_model(regressor, degree=1):
    """Масштабирование признаков -> (полином) -> регрессор.
    Целевая переменная тоже масштабируется (значения очень малы),
    метрики при этом считаются в исходных единицах."""
    steps = [StandardScaler()]
    if degree > 1:
        steps += [PolynomialFeatures(degree, include_bias=False), StandardScaler()]
    steps.append(regressor)
    return TransformedTargetRegressor(regressor=make_pipeline(*steps),
                                      transformer=StandardScaler())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data_akbilgic.xlsx"
    df = load_data(path)
    print(f"Загружено строк: {len(df)}, признаков: {len(FEATURES)}")
    print(df.describe().T[["mean", "std", "min", "max"]], "\n")

    X = df[FEATURES].to_numpy()
    y = df[TARGET].to_numpy()

    # --- 1. разбиение ---
    X_train, X_test, y_train, y_test = my_train_test_split(X, y, TEST_SIZE, SEED)
    print(f"Обучающая выборка: {len(X_train)}, тестовая: {len(X_test)}\n")

    # --- 2-3. Линейная регрессия и проверка точности ---
    lin = make_model(LinearRegression()).fit(X_train, y_train)
    m_tr, m_te = metrics(lin, X_train, y_train), metrics(lin, X_test, y_test)
    print("=== Линейная регрессия ===")
    print(pd.DataFrame({"train": m_tr, "test": m_te}).round(6), "\n")

    lr = lin.regressor_[-1]
    print("Коэффициенты (для стандартизованных признаков):")
    for name, c in zip(FEATURES, lr.coef_.ravel()):
        print(f"  {name:8s} {c: .4f}")
    print()

    pred_te = lin.predict(X_test)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test, pred_te, s=14, alpha=0.7)
    lim = [min(y_test.min(), pred_te.min()), max(y_test.max(), pred_te.max())]
    ax.plot(lim, lim, "r--", label="идеальное предсказание")
    ax.set_xlabel("Фактическое значение ISE (USD)")
    ax.set_ylabel("Предсказанное значение")
    ax.set_title(f"Линейная регрессия, тест: R² = {m_te['R2']:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig("lab3_linear.png", dpi=150)

    # --- 4. Полиномиальная регрессия ---
    degrees = list(range(1, MAX_DEGREE + 1))
    rows = []
    for d in degrees:
        mdl = make_model(LinearRegression(), d).fit(X_train, y_train)
        a, b = metrics(mdl, X_train, y_train), metrics(mdl, X_test, y_test)
        rows.append({"degree": d, "R2_train": a["R2"], "R2_test": b["R2"],
                     "MSE_train": a["MSE"], "MSE_test": b["MSE"]})
    poly = pd.DataFrame(rows)
    print("=== Полиномиальная регрессия ===")
    print(poly.round(6).to_string(index=False), "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(degrees, poly["R2_train"], "o-", label="обучающая")
    axes[0].plot(degrees, poly["R2_test"], "s-", label="тестовая")
    axes[0].set_ylim(-1, 1)   # на больших степенях R² на тесте сильно уходит вниз
    axes[0].set_ylabel("R²")
    axes[1].plot(degrees, poly["MSE_train"], "o-", label="обучающая")
    axes[1].plot(degrees, poly["MSE_test"], "s-", label="тестовая")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("MSE (лог. шкала)")
    for ax in axes:
        ax.set_xlabel("Степень полинома")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Точность от степени полинома")
    fig.tight_layout()
    fig.savefig("lab3_poly.png", dpi=150)

    # --- 5. Регуляризация (Ridge и Lasso) ---
    # Исследуем на полиномиальных признаках степени REG_DEGREE, где без
    # регуляризации возникает переобучение.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (name, cls, kw) in zip(axes, [("Ridge", Ridge, {}),
                                          ("Lasso", Lasso, {"max_iter": 100000})]):
        r2_tr, r2_te = [], []
        for a in ALPHAS:
            mdl = make_model(cls(alpha=a, **kw), REG_DEGREE).fit(X_train, y_train)
            r2_tr.append(r2_score(y_train, mdl.predict(X_train)))
            r2_te.append(r2_score(y_test, mdl.predict(X_test)))
        r2_tr, r2_te = np.array(r2_tr), np.array(r2_te)
        best = int(np.argmax(r2_te))
        print(f"=== {name} (полином степени {REG_DEGREE}) ===")
        print(f"Лучший alpha = {ALPHAS[best]:.4g}: "
              f"R2 train = {r2_tr[best]:.4f}, R2 test = {r2_te[best]:.4f}\n")

        ax.semilogx(ALPHAS, r2_tr, "o-", ms=3, label="обучающая")
        ax.semilogx(ALPHAS, r2_te, "s-", ms=3, label="тестовая")
        ax.axvline(ALPHAS[best], color="gray", ls="--", label=f"лучший α = {ALPHAS[best]:.3g}")
        ax.set_ylim(-1, 1)
        ax.set_xlabel("Коэффициент регуляризации α")
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("R²")
    fig.suptitle(f"Точность от коэффициента регуляризации (полином степени {REG_DEGREE})")
    fig.tight_layout()
    fig.savefig("lab3_regularization.png", dpi=150)

    print("Графики сохранены: lab3_linear.png, lab3_poly.png, lab3_regularization.png")
    plt.show()


if __name__ == "__main__":
    main()
