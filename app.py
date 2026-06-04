from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

df = pd.read_csv("renault_final_train_realistic.csv")
model = joblib.load("model.pkl")

class CarFeatures(BaseModel):
    model: str
    motor: float
    paket: str
    vites: str
    yakit: str
    yil: int
    km: int
    boya_sayisi: int
    degisen_sayisi: int
    tramer_tl: float

@app.get("/models")
def get_models():
    models = sorted(df["model"].unique().tolist())
    return {"models": models}

@app.get("/filter")
def get_filters(model_name: str, yil: int):
    filtered = df[(df["model"] == model_name) & (df["yil"] == yil)]
    
    if filtered.empty:
        filtered = df[df["model"] == model_name]
        
    return {
        "motors": sorted(filtered["motor"].astype(str).unique().tolist()),
        "pakets": sorted(filtered["paket"].unique().tolist()),
        "vitesler": sorted(filtered["vites"].unique().tolist()),
        "yakitlar": sorted(filtered["yakit"].unique().tolist())
    }

@app.post("/predict")
def predict_price(features: CarFeatures):
    input_data = pd.DataFrame([{
        'model': features.model,
        'motor': features.motor,
        'paket': features.paket,
        'vites': features.vites,
        'yakit': features.yakit,
        'yil': features.yil,
        'km': features.km,
        'boya_sayisi': features.boya_sayisi,
        'degisen_sayisi': features.degisen_sayisi,
        'tramer_tl': features.tramer_tl
    }])
    
    prediction = model.predict(input_data)
    fiyat = np.expm1(prediction[0])
    return {"prediction": float(fiyat)}