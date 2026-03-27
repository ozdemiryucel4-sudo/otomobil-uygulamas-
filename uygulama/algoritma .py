import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor


df = pd.read_csv("renault_final_train_realistic.csv")

X = df[[
    "model", "motor", "paket", "vites", "yakit",
    "yil", "km", "boya_sayisi", "degisen_sayisi", "tramer_tl"
]]
y = df["fiyat"]

cat_cols = ["model", "paket", "vites", "yakit"]
num_cols = ["motor", "yil", "km", "boya_sayisi", "degisen_sayisi", "tramer_tl"]

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", "passthrough", num_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("prep", pre),
    ("model", HistGradientBoostingRegressor(random_state=42))
])

model.fit(X_train, y_train)

pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("✅ HistGradientBoosting modeli eğitildi")
print("MAE:", round(mae), "TL")
print("R²:", round(r2, 4))

print("\n--- Yeni Araç Bilgisi Gir ---")
model_in = input("Model: ").strip().title()
motor_in = float(input("Motor: ").strip())
paket_in = input("Paket: ").strip().title()
vites_in = input("Vites: ").strip().title()
yakit_in = input("Yakıt: ").strip().title()
yil_in = int(input("Yıl: ").strip())
km_in = int(input("KM: ").strip())
boya_in = int(input("Boya sayısı: ").strip())
degisen_in = int(input("Değişen sayısı: ").strip())
tramer_in = int(input("Tramer TL: ").strip())

new_data = pd.DataFrame([{
    "model": model_in,
    "motor": motor_in,
    "paket": paket_in,
    "vites": vites_in,
    "yakit": yakit_in,
    "yil": yil_in,
    "km": km_in,
    "boya_sayisi": boya_in,
    "degisen_sayisi": degisen_in,
    "tramer_tl": tramer_in
}])

price = model.predict(new_data)[0]

price = price * 1.30
print("\n🚗 Tahmini araç fiyatı:")
print(round(price), "TL")