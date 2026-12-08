import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RANDOM_STATE = 42

# ---------- Шаг 2. Загрузка данных ----------
data, meta = arff.loadarff("Training Dataset.arff")
df = pd.DataFrame(data)
df = df.apply(lambda col: col.str.decode("utf-8")).astype(int)

X = df.drop(columns="Result")
y = df["Result"]

print("Размер X:", X.shape)
print("Пропуски:", X.isna().sum().sum())

# ---------- Шаг 3. Разделение на train / val / test ----------
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.20, stratify=y_temp, random_state=RANDOM_STATE
)
print("train:", X_train.shape, " val:", X_val.shape, " test:", X_test.shape)

# ---------- Шаг 4. Масштабирование признаков ----------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# ---------- Шаг 5. Базовое обучение моделей ----------
perc = Perceptron(random_state=RANDOM_STATE)
perc.fit(X_train_s, y_train)

mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300,
                    random_state=RANDOM_STATE)
mlp.fit(X_train_s, y_train)

print("\nБазовые результаты (accuracy):")
print("Perceptron  train: %.4f  val: %.4f" % (
    accuracy_score(y_train, perc.predict(X_train_s)),
    accuracy_score(y_val, perc.predict(X_val_s))))
print("MLP         train: %.4f  val: %.4f" % (
    accuracy_score(y_train, mlp.predict(X_train_s)),
    accuracy_score(y_val, mlp.predict(X_val_s))))


# ---------- Вспомогательная функция ----------
def eval_model(model):
    """Обучает модель и возвращает (accuracy на train, accuracy на val)."""
    model.fit(X_train_s, y_train)
    return (accuracy_score(y_train, model.predict(X_train_s)),
            accuracy_score(y_val, model.predict(X_val_s)))


# ---------- Шаг 6А. Perceptron: коэффициент обучения eta0 ----------
print("\n=== Perceptron: eta0 ===")
eta_values = [0.0001, 0.001, 0.01, 0.1, 1, 10]
res_none, res_l2 = [], []
for eta in eta_values:
    tr1, va1 = eval_model(Perceptron(eta0=eta, penalty=None,
                                     random_state=RANDOM_STATE))
    tr2, va2 = eval_model(Perceptron(eta0=eta, penalty="l2", alpha=0.001,
                                     random_state=RANDOM_STATE))
    res_none.append((tr1, va1))
    res_l2.append((tr2, va2))
    print("eta0=%-7g  penalty=None: train %.4f val %.4f | "
          "l2(alpha=0.001): train %.4f val %.4f" % (eta, tr1, va1, tr2, va2))

plt.figure(figsize=(7, 4.5))
plt.semilogx(eta_values, [r[1] for r in res_none], "o-", label="val, penalty=None")
plt.semilogx(eta_values, [r[1] for r in res_l2], "s-", label="val, l2 (alpha=0.001)")
plt.semilogx(eta_values, [r[0] for r in res_l2], "s--", label="train, l2 (alpha=0.001)")
plt.xlabel("eta0 (коэффициент обучения)")
plt.ylabel("accuracy")
plt.title("Perceptron: влияние eta0")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("plots/влияние коэффициента обучения(1).png", dpi=150)
plt.close()

# ---------- Шаг 6Б. Perceptron: параметр регуляризации alpha (L2) ----------
print("\n=== Perceptron: alpha (penalty=l2) ===")
alpha_values = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
tr_a, va_a = [], []
for a in alpha_values:
    tr, va = eval_model(Perceptron(penalty="l2", alpha=a, random_state=RANDOM_STATE))
    tr_a.append(tr)
    va_a.append(va)
    print("alpha=%-8g train %.4f val %.4f" % (a, tr, va))

plt.figure(figsize=(7, 4.5))
plt.semilogx(alpha_values, tr_a, "o--", label="train")
plt.semilogx(alpha_values, va_a, "o-", label="val")
plt.xlabel("alpha (параметр регуляризации)")
plt.ylabel("accuracy")
plt.title("Perceptron: влияние alpha (penalty=l2)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("plots/влияние параметра регуляризации(2).png", dpi=150)
plt.close()

# ---------- Шаг 6В. Perceptron: тип регуляризации penalty ----------
print("\n=== Perceptron: penalty ===")
penalties = [None, "l2", "l1", "elasticnet"]
tr_p, va_p = [], []
for p in penalties:
    tr, va = eval_model(Perceptron(penalty=p, alpha=0.0001, random_state=RANDOM_STATE))
    tr_p.append(tr)
    va_p.append(va)
    print("penalty=%-10s train %.4f val %.4f" % (p, tr, va))

labels = [str(p) for p in penalties]
xpos = np.arange(len(penalties))
plt.figure(figsize=(7, 4.5))
plt.bar(xpos - 0.2, tr_p, width=0.4, label="train")
plt.bar(xpos + 0.2, va_p, width=0.4, label="val")
plt.xticks(xpos, labels)
plt.ylim(0.8, 1.0)
plt.ylabel("accuracy")
plt.title("Perceptron: тип регуляризации (alpha=0.0001)")
plt.legend()
plt.tight_layout()
plt.savefig("plots/влияние типа регуляризации(3).png", dpi=150)
plt.close()

# ---------- Шаг 6Г. MLP: коэффициент обучения learning_rate_init ----------
print("\n=== MLP: learning_rate_init (solver=adam) ===")
lr_values = [0.0001, 0.001, 0.01, 0.1]
tr_l, va_l = [], []
for lr in lr_values:
    model = MLPClassifier(hidden_layer_sizes=(100,), solver="adam",
                          learning_rate_init=lr, max_iter=300,
                          random_state=RANDOM_STATE)
    tr, va = eval_model(model)
    tr_l.append(tr)
    va_l.append(va)
    print("learning_rate_init=%-7g train %.4f val %.4f (итераций: %d)" % (
        lr, tr, va, model.n_iter_))

plt.figure(figsize=(7, 4.5))
plt.semilogx(lr_values, tr_l, "o--", label="train")
plt.semilogx(lr_values, va_l, "o-", label="val")
plt.xlabel("learning_rate_init (коэффициент обучения)")
plt.ylabel("accuracy")
plt.title("MLP: влияние learning_rate_init (adam)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("plots/млп влияние коэффициента обучения(4).png", dpi=150)
plt.close()

# ---------- Шаг 6Д. MLP: параметр регуляризации alpha ----------
print("\n=== MLP: alpha (L2, solver=adam) ===")
mlp_alpha_values = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
tr_ma, va_ma = [], []
for a in mlp_alpha_values:
    model = MLPClassifier(hidden_layer_sizes=(100,), solver="adam",
                          alpha=a, max_iter=300, random_state=RANDOM_STATE)
    tr, va = eval_model(model)
    tr_ma.append(tr)
    va_ma.append(va)
    print("alpha=%-8g train %.4f val %.4f (итераций: %d)" % (
        a, tr, va, model.n_iter_))

plt.figure(figsize=(7, 4.5))
plt.semilogx(mlp_alpha_values, tr_ma, "o--", label="train")
plt.semilogx(mlp_alpha_values, va_ma, "o-", label="val")
plt.xlabel("alpha (параметр регуляризации)")
plt.ylabel("accuracy")
plt.title("MLP: влияние alpha (adam)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("plots/млп влияние параметра регуляризации(5).png", dpi=150)
plt.close()

# ---------- Шаг 6Е. MLP: функция оптимизации solver ----------
print("\n=== MLP: solver ===")
solvers = ["lbfgs", "sgd", "adam"]
tr_s, va_s, time_s = [], [], []
for s in solvers:
    model = MLPClassifier(hidden_layer_sizes=(100,), solver=s,
                          max_iter=300, random_state=RANDOM_STATE)
    t = time.time()
    tr, va = eval_model(model)
    dt = time.time() - t
    tr_s.append(tr)
    va_s.append(va)
    time_s.append(dt)
    print("solver=%-6s train %.4f val %.4f время %.1f c (итераций: %d)" % (
        s, tr, va, dt, model.n_iter_))

xpos = np.arange(len(solvers))
plt.figure(figsize=(7, 4.5))
plt.bar(xpos - 0.2, tr_s, width=0.4, label="train")
plt.bar(xpos + 0.2, va_s, width=0.4, label="val")
plt.xticks(xpos, solvers)
plt.ylim(0.8, 1.0)
plt.ylabel("accuracy")
plt.title("MLP: функция оптимизации (solver)")
plt.legend()
plt.tight_layout()
plt.savefig("plots/влияние функции оптимизации(6).png", dpi=150)
plt.close()

print("\nГрафики сохранены в папку plots")

# ---------- Шаг 7. Выбор лучших параметров по validation ----------
from itertools import product

# ----- Perceptron -----
print("\n=== Шаг 7: поиск лучших параметров Perceptron ===")
perc_results = []

# penalty=None: eta0 и alpha не влияют, достаточно одной конфигурации
params = {"penalty": None, "eta0": 1.0, "alpha": 0.0001}
tr, va = eval_model(Perceptron(random_state=RANDOM_STATE, **params))
perc_results.append((va, tr, params))

for pen, eta, a in product(["l2", "l1"],
                           [0.0001, 0.001, 0.01, 0.1, 1],
                           [1e-5, 1e-4, 1e-3, 1e-2]):
    params = {"penalty": pen, "eta0": eta, "alpha": a}
    tr, va = eval_model(Perceptron(random_state=RANDOM_STATE, **params))
    perc_results.append((va, tr, params))

perc_results.sort(key=lambda r: r[0], reverse=True)
print("Топ-5 конфигураций Perceptron (по val):")
for va, tr, params in perc_results[:5]:
    print("val %.4f  train %.4f  %s" % (va, tr, params))
best_perc_params = perc_results[0][2]
print("Лучшие параметры Perceptron:", best_perc_params)

# тепловая карта eta0 x alpha для penalty=l2
l2_res = {(r[2]["eta0"], r[2]["alpha"]): r[0]
          for r in perc_results if r[2]["penalty"] == "l2"}
etas = [0.0001, 0.001, 0.01, 0.1, 1]
alphas = [1e-5, 1e-4, 1e-3, 1e-2]
grid = np.array([[l2_res[(e, a)] for a in alphas] for e in etas])

plt.figure(figsize=(7, 4.5))
plt.imshow(grid, cmap="viridis", aspect="auto")
plt.colorbar(label="accuracy (val)")
plt.xticks(range(len(alphas)), [str(a) for a in alphas])
plt.yticks(range(len(etas)), [str(e) for e in etas])
plt.xlabel("alpha")
plt.ylabel("eta0")
plt.title("Perceptron (l2): val accuracy, eta0 x alpha")
for i in range(len(etas)):
    for j in range(len(alphas)):
        plt.text(j, i, "%.3f" % grid[i, j], ha="center", va="center",
                 color="white", fontsize=8)
plt.tight_layout()
plt.savefig("plots/тепловая карта eta0 × alpha(7).png", dpi=150)
plt.close()

# ----- MLP -----
print("\n=== Шаг 7: поиск лучших параметров MLP (займёт 2-4 минуты) ===")
mlp_results = []
hidden_sizes = [(50,), (100,), (100, 50)]
mlp_alphas = [1e-4, 1e-3, 1e-2]

# lbfgs: learning_rate_init не используется
for h, a in product(hidden_sizes, mlp_alphas):
    params = {"solver": "lbfgs", "hidden_layer_sizes": h, "alpha": a}
    tr, va = eval_model(MLPClassifier(max_iter=300, random_state=RANDOM_STATE, **params))
    mlp_results.append((va, tr, params))
    print("val %.4f  train %.4f  %s" % (va, tr, params), flush=True)

# adam: перебираем ещё и learning_rate_init
for h, a, lr in product(hidden_sizes, mlp_alphas, [0.001, 0.01]):
    params = {"solver": "adam", "hidden_layer_sizes": h, "alpha": a,
              "learning_rate_init": lr}
    tr, va = eval_model(MLPClassifier(max_iter=300, random_state=RANDOM_STATE, **params))
    mlp_results.append((va, tr, params))
    print("val %.4f  train %.4f  %s" % (va, tr, params), flush=True)

mlp_results.sort(key=lambda r: r[0], reverse=True)
print("\nТоп-5 конфигураций MLP (по val):")
for va, tr, params in mlp_results[:5]:
    print("val %.4f  train %.4f  %s" % (va, tr, params))
best_mlp_params = mlp_results[0][2]
print("Лучшие параметры MLP:", best_mlp_params)
# ---------- Шаг 8. Итоговая проверка на тестовой выборке ----------
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

final_perc = Perceptron(random_state=RANDOM_STATE, **best_perc_params)
final_perc.fit(X_train_s, y_train)

final_mlp = MLPClassifier(max_iter=300, random_state=RANDOM_STATE, **best_mlp_params)
final_mlp.fit(X_train_s, y_train)

final_models = {"Perceptron": final_perc, "MLPClassifier": final_mlp}
test_acc = {}

print("\n=== Шаг 8: итоговая проверка на test ===")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (name, model) in zip(axes, final_models.items()):
    pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    test_acc[name] = acc
    print("\n%s: accuracy на test = %.4f" % (name, acc))
    print(classification_report(y_test, pred, digits=4,
                                target_names=["phishing (-1)", "legitimate (1)"]))
    cm = confusion_matrix(y_test, pred, labels=[-1, 1])
    ConfusionMatrixDisplay(cm, display_labels=["phishing", "legit"]).plot(
        ax=ax, colorbar=False)
    ax.set_title("%s (acc=%.4f)" % (name, acc))
plt.tight_layout()
plt.savefig("plots/матрицы ошибок(8).png", dpi=150)
plt.close()

# сводная таблица: base -> tuned -> test
base_perc_val = accuracy_score(y_val, perc.predict(X_val_s))
base_mlp_val = accuracy_score(y_val, mlp.predict(X_val_s))
tuned_perc_val = accuracy_score(y_val, final_perc.predict(X_val_s))
tuned_mlp_val = accuracy_score(y_val, final_mlp.predict(X_val_s))

print("\nСводка (accuracy):")
print("%-14s base val %.4f | tuned val %.4f | test %.4f" % (
    "Perceptron", base_perc_val, tuned_perc_val, test_acc["Perceptron"]))
print("%-14s base val %.4f | tuned val %.4f | test %.4f" % (
    "MLPClassifier", base_mlp_val, tuned_mlp_val, test_acc["MLPClassifier"]))

names = ["Perceptron", "MLPClassifier"]
xpos = np.arange(2)
plt.figure(figsize=(7, 4.5))
plt.bar(xpos - 0.27, [base_perc_val, base_mlp_val], width=0.27, label="val, базовые")
plt.bar(xpos, [tuned_perc_val, tuned_mlp_val], width=0.27, label="val, подобранные")
plt.bar(xpos + 0.27, [test_acc[n] for n in names], width=0.27, label="test, подобранные")
plt.xticks(xpos, names)
plt.ylim(0.85, 1.0)
plt.ylabel("accuracy")
plt.title("Сравнение моделей")
plt.legend()
plt.tight_layout()
plt.savefig("plots/финальное(9).png", dpi=150)
plt.close()

print("\nГрафики сохранены в папку plots")