import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import FunctionTransformer


df = pd.read_csv("renault_final_train.csv")

X = df[[
    "model", "motor", "paket", "vites", "yakit",
    "yil", "km", "boya_sayisi", "degisen_sayisi", "tramer_tl"
]]
y = df["fiyat"]

cat_cols = ["model", "paket", "vites", "yakit"]
num_cols = ["motor", "yil", "km", "boya_sayisi", "degisen_sayisi", "tramer_tl"]

pre_sparse = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols),
])


to_dense = FunctionTransformer(lambda x: x.toarray(), accept_sparse=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = [
    ("Ridge (Linear Baseline)", Pipeline([
        ("prep", pre_sparse),
        ("model", Ridge(alpha=1.0, random_state=42))
    ])),
    ("RandomForest", Pipeline([
        ("prep", pre_sparse),
        ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))
    ])),
    ("HistGradientBoosting", Pipeline([
        ("prep", pre_sparse),
        ("dense", to_dense),
        ("model", HistGradientBoostingRegressor(random_state=42))
    ])),
]

results = []

for name, pipe in models:
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    results.append((name, mae, r2))

print("\n--- Model Karşılaştırma Sonuçları ---")
for name, mae, r2 in sorted(results, key=lambda x: x[1]):
    print(f"{name:24s} | MAE: {mae:10.2f} TL | R²: {r2:.4f}")