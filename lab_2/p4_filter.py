"""Пункт 4. Сохранение строк, где x1 < среднее x1 ИЛИ x2 < среднее x2."""
from p1_generate import BASE, load_data

df = load_data()

df_new = df[(df["x1"] < df["x1"].mean()) | (df["x2"] < df["x2"].mean())]

out_path = BASE / "new.csv"
df_new.to_csv(out_path, index=False)
print(f"В {out_path} сохранено строк: {len(df_new)} из {len(df)}")
