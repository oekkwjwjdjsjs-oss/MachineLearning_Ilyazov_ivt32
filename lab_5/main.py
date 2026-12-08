import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score,
                             normalized_mutual_info_score)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

os.makedirs("out", exist_ok=True)  # папка для графиков (пригодятся в отчёте)

SHOW = False  # True - показывать окна с графиками; False - только сохранять в out/


def finish(filename):
    """Сохраняет текущий график в out/ и (если SHOW) показывает его на экране."""
    plt.savefig(f"out/{filename}", dpi=130)
    if SHOW:
        plt.show()
    plt.close()

# ---------------------------------------------------------------
# Шаг 1-2. Загрузка данных и первичный анализ
# ---------------------------------------------------------------
df = pd.read_csv("Wholesale customers data.csv")
spend = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

print("Размер:", df.shape)
print("Пропусков:", df.isna().sum().sum())
print(df.describe().round(1))
print("\nКаналы:\n", df["Channel"].value_counts())
print("\nРегионы:\n", df["Region"].value_counts())
print("\nАсимметрия (skew):\n", df[spend].skew().round(2))

# Гистограммы расходов
df[spend].hist(figsize=(12, 7), bins=30)
plt.suptitle("Распределение признаков (исходные данные)")
plt.tight_layout()
finish("01_hist_raw.png")

# Матрица корреляций
plt.figure(figsize=(7, 5.5))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Корреляции")
plt.tight_layout()
finish("02_corr.png")

# ---------------------------------------------------------------
# Шаг 3. Подготовка признаков и масштабирование
# ---------------------------------------------------------------
y_true = df["Channel"].values  # эталон, только для проверки качества
X_raw = df[spend].values       # только расходы; Channel и Region не используем

# Вариант A: только стандартизация
X_std = StandardScaler().fit_transform(X_raw)

# Вариант B: логарифм + стандартизация
X_log = StandardScaler().fit_transform(np.log1p(X_raw))

print("\nСкошенность после log1p:\n", pd.DataFrame(np.log1p(X_raw), columns=spend).skew().round(2))
print("\nСредние после масштабирования (A):", X_std.mean(axis=0).round(2))
print("Std после масштабирования (A):", X_std.std(axis=0).round(2))
print("Средние (B):", X_log.mean(axis=0).round(2))
print("Std (B):", X_log.std(axis=0).round(2))

# Сравнение гистограмм: до и после логарифма
fig, axes = plt.subplots(2, 6, figsize=(18, 6))
for i, col in enumerate(spend):
    axes[0, i].hist(df[col], bins=30)
    axes[0, i].set_title(col, fontsize=9)
    axes[1, i].hist(np.log1p(df[col]), bins=30, color="tab:orange")
axes[0, 0].set_ylabel("исходные")
axes[1, 0].set_ylabel("log1p")
plt.tight_layout()
finish("03_hist_log.png")


# ---------------------------------------------------------------
# Шаг 4. Метрики качества кластеризации
# ---------------------------------------------------------------
def evaluate(X, labels):
    """Возвращает словарь метрик. Для DBSCAN шум (метка -1) исключается."""
    m = labels != -1
    if len(set(labels[m])) < 2:  # нужно минимум 2 кластера
        return None
    return dict(
        n_clusters=len(set(labels[m])),
        noise=int((~m).sum()),
        min_size=int(np.bincount(labels[m]).min()),  # размер самого маленького кластера
        silhouette=silhouette_score(X[m], labels[m]),
        CH=calinski_harabasz_score(X[m], labels[m]),
        DB=davies_bouldin_score(X[m], labels[m]),
        ARI=adjusted_rand_score(y_true, labels),
        NMI=normalized_mutual_info_score(y_true, labels),
    )


# ---------------------------------------------------------------
# Шаг 5. Запуск алгоритмов и перебор параметров
# ---------------------------------------------------------------
RS = 0  # random_state для воспроизводимости
variants = {"scaler": X_std, "log+scaler": X_log}
rows = []


def add_row(data, algo, params, X, labels):
    r = evaluate(X, labels)
    if r is not None:
        rows.append(dict(data=data, algo=algo, params=params, **r))


for vname, X in variants.items():
    print(f"\n=== Данные: {vname} ===")

    # 1) KMeans: число кластеров 2..10
    for k in range(2, 11):
        labels = KMeans(n_clusters=k, n_init=10, random_state=RS).fit_predict(X)
        add_row(vname, "KMeans", f"k={k}", X, labels)

    # 2) Иерархическая кластеризация: k = 2..10, три способа объединения
    for k in range(2, 11):
        for link in ["ward", "complete", "average"]:
            labels = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X)
            add_row(vname, "Agglomerative", f"k={k}, {link}", X, labels)

    # 3) Гауссовы смеси: k = 2..10, четыре типа ковариации
    for k in range(2, 11):
        for cov in ["full", "diag", "tied", "spherical"]:
            labels = GaussianMixture(n_components=k, covariance_type=cov,
                                     n_init=3, random_state=RS).fit_predict(X)
            add_row(vname, "GMM", f"k={k}, {cov}", X, labels)

    # 4) DBSCAN: сетка eps x min_samples (если в шум ушло >= 50% точек, конфигурацию пропускаем)
    for eps in np.round(np.arange(0.3, 2.01, 0.1), 2):
        for ms in range(4, 11):
            labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            r = evaluate(X, labels)
            if r is not None and r["noise"] < 0.5 * len(X):
                rows.append(dict(data=vname, algo="DBSCAN",
                                 params=f"eps={eps}, min_samples={ms}", **r))

res = pd.DataFrame(rows)
res.to_csv("out/all_results.csv", index=False)

print("\nВсего успешных конфигураций:", len(res))
print(res.groupby(["data", "algo"]).size())

print("\nТоп-10 конфигураций по silhouette (пока без фильтров):")
cols = ["data", "algo", "params", "n_clusters", "noise", "min_size", "silhouette", "ARI"]
print(res.sort_values("silhouette", ascending=False)[cols].head(10).round(3).to_string(index=False))

print("\nКонфигураций с кластером меньше 22 клиентов (5% выборки):",
      int((res.min_size < 22).sum()))


# ---------------------------------------------------------------
# Шаг 6. Графики для обоснования параметров
# ---------------------------------------------------------------
for vname, X in variants.items():
    safe = vname.replace("+", "_")

    # --- KMeans: метод локтя и silhouette в зависимости от k ---
    ks = list(range(2, 11))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))

    print(f"\nKMeans, данные {vname}:")
    print(pd.DataFrame({"k": ks, "inertia": np.round(inertia, 1), "silhouette": np.round(sil, 3)}).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ks, inertia, "o-")
    ax[0].set_title(f"KMeans: метод локтя ({vname})")
    ax[0].set_xlabel("k")
    ax[0].set_ylabel("inertia")
    ax[1].plot(ks, sil, "o-", color="tab:orange")
    ax[1].set_title(f"KMeans: silhouette ({vname})")
    ax[1].set_xlabel("k")
    ax[1].set_ylabel("silhouette")
    plt.tight_layout()
    finish(f"04_kmeans_{safe}.png")

    # --- DBSCAN: график k-расстояний для выбора eps ---
    ms = 6  # примерно 2 * число признаков
    dist = np.sort(NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)[0][:, -1])
    print(f"\nDBSCAN, данные {vname}: расстояние до {ms}-го соседа, квантили 50/80/90/95/99%:",
          np.round(np.quantile(dist, [0.5, 0.8, 0.9, 0.95, 0.99]), 2))
    plt.figure(figsize=(6, 4))
    plt.plot(dist)
    plt.title(f"DBSCAN: график k-расстояний, k={ms} ({vname})")
    plt.xlabel("точки (по возрастанию расстояния)")
    plt.ylabel(f"расстояние до {ms}-го соседа")
    plt.tight_layout()
    finish(f"05_kdist_{safe}.png")

    # --- Иерархическая кластеризация: дендрограмма (Ward) ---
    plt.figure(figsize=(10, 4.5))
    dendrogram(linkage(X, "ward"), truncate_mode="lastp", p=30, no_labels=True)
    plt.title(f"Дендрограмма (Ward, {vname})")
    plt.ylabel("расстояние объединения")
    plt.tight_layout()
    finish(f"06_dendro_{safe}.png")

print("\nГрафики шага 6 сохранены в папке out/")


# ---------------------------------------------------------------
# Шаг 7. Отсев ложных "лучших" моделей и выбор лучшего алгоритма
# ---------------------------------------------------------------
# Кластеры из 1-2 выбросов дают завышенный silhouette. Поэтому оставляем только
# конфигурации, где каждый кластер содержит не менее 5% выборки.
MIN_SIZE = int(0.05 * len(df))  # 22 клиента
valid = res[res.min_size >= MIN_SIZE].copy()
valid.to_csv("out/valid_results.csv", index=False)
print(f"\nПосле фильтра (каждый кластер >= {MIN_SIZE} клиентов) осталось конфигураций: "
      f"{len(valid)} из {len(res)}")
print(valid.groupby(["data", "algo"]).size())

cols = ["data", "algo", "params", "n_clusters", "noise", "min_size",
        "silhouette", "CH", "DB", "ARI", "NMI"]

# Лучшая конфигурация каждого алгоритма (по silhouette) для каждого варианта данных
best = (valid.sort_values("silhouette", ascending=False)
        .groupby(["data", "algo"]).head(1)
        .sort_values(["data", "silhouette"], ascending=[True, False]))
print("\nЛучшая конфигурация каждого алгоритма (по silhouette):")
print(best[cols].round(3).to_string(index=False))
best[cols].round(4).to_csv("out/best_by_algo.csv", index=False)

# То же, но только для разбиений на 3-6 кластеров (для содержательной сегментации клиентов)
seg = valid[(valid.n_clusters >= 3) & (valid.n_clusters <= 6)]
best_seg = (seg.sort_values("silhouette", ascending=False)
            .groupby(["data", "algo"]).head(1)
            .sort_values(["data", "silhouette"], ascending=[True, False]))
print("\nЛучшая конфигурация каждого алгоритма при 3-6 кластерах:")
print(best_seg[cols].round(3).to_string(index=False))
best_seg[cols].round(4).to_csv("out/best_by_algo_3to6.csv", index=False)

# Какие разбиения лучше всего совпадают с реальными каналами (ARI)
print("\nТоп-5 по совпадению с Channel (ARI) среди допустимых:")
print(valid.sort_values("ARI", ascending=False)[cols].head(5).round(3).to_string(index=False))


# ---------------------------------------------------------------
# Шаг 8. Визуализация кластеров (PCA до 2 осей)
# ---------------------------------------------------------------
pca_log = PCA(n_components=2, random_state=RS).fit(X_log)
Z_log = pca_log.transform(X_log)
print("\nPCA (log+scaler): доля дисперсии по осям:", pca_log.explained_variance_ratio_.round(3),
      "| всего:", round(pca_log.explained_variance_ratio_.sum(), 3))


def draw(ax, Z, labels, title):
    """Рисует точки на плоскости PCA; шум DBSCAN (-1) - серым."""
    noise = labels == -1
    ax.scatter(Z[~noise, 0], Z[~noise, 1], c=labels[~noise], cmap="tab10", s=14, vmin=0, vmax=9)
    if noise.any():
        ax.scatter(Z[noise, 0], Z[noise, 1], c="lightgray", s=10, label="шум")
        ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")


def channel_panel(ax, Z):
    ax.scatter(Z[:, 0], Z[:, 1], c=(y_true == 2).astype(int), cmap="coolwarm", s=14)
    ax.set_title("Эталон: Channel (синий=1 Horeca, красный=2 Retail)", fontsize=10)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")


# Рисунок 1: разбиения на 2 кластера (данные log+scaler)
lab_km2 = KMeans(n_clusters=2, n_init=10, random_state=RS).fit_predict(X_log)
lab_gmm2 = GaussianMixture(n_components=2, covariance_type="diag", n_init=3, random_state=RS).fit_predict(X_log)
lab_ag2 = AgglomerativeClustering(n_clusters=2, linkage="complete").fit_predict(X_log)

fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
channel_panel(axes[0], Z_log)
draw(axes[1], Z_log, lab_km2, "KMeans, k=2")
draw(axes[2], Z_log, lab_gmm2, "GMM, k=2, diag")
draw(axes[3], Z_log, lab_ag2, "Agglomerative, k=2, complete")
plt.tight_layout()
finish("07_pca_k2.png")

# Рисунок 2: разбиения на 3 кластера (данные log+scaler)
lab_km3 = KMeans(n_clusters=3, n_init=10, random_state=RS).fit_predict(X_log)
lab_gmm3 = GaussianMixture(n_components=3, covariance_type="diag", n_init=3, random_state=RS).fit_predict(X_log)
lab_ag3 = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_log)

fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
channel_panel(axes[0], Z_log)
draw(axes[1], Z_log, lab_km3, "KMeans, k=3")
draw(axes[2], Z_log, lab_gmm3, "GMM, k=3, diag")
draw(axes[3], Z_log, lab_ag3, "Agglomerative, k=3, ward")
plt.tight_layout()
finish("08_pca_k3.png")

# Рисунок 3: DBSCAN (лучшая допустимая конфигурация нашлась на данных scaler)
pca_std = PCA(n_components=2, random_state=RS).fit(X_std)
Z_std = pca_std.transform(X_std)
lab_db = DBSCAN(eps=0.5, min_samples=9).fit_predict(X_std)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
channel_panel(axes[0], Z_std)
draw(axes[1], Z_std, lab_db, "DBSCAN, eps=0.5, min_samples=9 (данные scaler)")
plt.tight_layout()
finish("09_pca_dbscan.png")

print("\nГрафики шага 8 сохранены: 07_pca_k2.png, 08_pca_k3.png, 09_pca_dbscan.png")


# ---------------------------------------------------------------
# Шаг 9. Интерпретация кластеров
# ---------------------------------------------------------------
def describe_clusters(labels, title, filename):
    """Профиль кластеров: средние и медианы расходов, размеры, связь с Channel, тепловая карта."""
    tmp = df[spend].copy()
    tmp["cluster"] = labels
    prof = tmp.groupby("cluster")[spend].mean().round(0)
    prof["size"] = tmp.groupby("cluster").size()
    print(f"\n===== {title} =====")
    print("Средние расходы по кластерам:")
    print(prof.to_string())
    print("\nМедианы расходов по кластерам:")
    print(tmp.groupby("cluster")[spend].median().round(0).to_string())
    print("\nКластеры и Channel (1=Horeca, 2=Retail):")
    print(pd.crosstab(tmp["cluster"], y_true, rownames=["cluster"], colnames=["Channel"]).to_string())
    prof.to_csv(f"out/{filename}.csv")

    # Тепловая карта: во сколько раз средние расходы кластера отличаются от среднего по всем клиентам
    rel = prof[spend].div(df[spend].mean())
    plt.figure(figsize=(8.5, 1.2 + 0.9 * len(rel)))
    sns.heatmap(rel, annot=True, fmt=".2f", cmap="RdBu_r", center=1, vmin=0, vmax=2.5)
    plt.title(f"{title}\nсредние расходы кластера / среднее по выборке (1.0 = как в среднем)")
    plt.tight_layout()
    finish(f"{filename}.png")


# Лучшее разбиение на 2 кластера и лучшее на 3 кластера (данные log+scaler, GMM)
describe_clusters(lab_gmm2, "GMM, k=2, diag", "10_profile_k2")
describe_clusters(lab_gmm3, "GMM, k=3, diag", "11_profile_k3")

print("\nГрафики шага 9 сохранены: 10_profile_k2.png, 11_profile_k3.png")