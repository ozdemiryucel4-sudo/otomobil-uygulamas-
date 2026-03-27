import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("renault_final_train.csv")

X = df[[
    "model",
    "motor",
    "paket",
    "vites",
    "yakit",
    "yil",
    "km",
    "boya_sayisi",
    "degisen_sayisi",
    "tramer_tl"
]]

y = df["fiyat"]

cat_cols = ["model", "paket", "vites", "yakit"]
num_cols = ["motor", "yil", "km", "boya_sayisi", "degisen_sayisi", "tramer_tl"]

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols)
])

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

pipe = Pipeline([
    ("prep", pre),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)

mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("\nMAE:", round(mae, 2), "TL")
print("R²:", round(r2, 4))