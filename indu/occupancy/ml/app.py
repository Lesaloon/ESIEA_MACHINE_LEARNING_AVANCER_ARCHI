import pickle

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import StandardScaler


app = FastAPI(title="Parking Occupancy ML Service")
model = None
weather_mapping = {}
parking_mapping = {}
select_k_best = None
pca = None
scaler = None


class PredictionInput(BaseModel):
    parking_id: int = Field(1, ge=1)
    hour: int = Field(12, ge=0, le=23)
    day_of_week: int = Field(1, ge=0, le=6)
    temperature: float = 20.0
    weather: str = "soleil"
    event_nearby: int = Field(0, ge=0, le=1)
    parking_type: str = "centre_ville"
    entries_last_hour: int = Field(20, ge=0)
    exits_last_hour: int = Field(10, ge=0)


@app.on_event("startup")
def load_model_and_preprocessing():
    global model, weather_mapping, parking_mapping, select_k_best, pca, scaler

    try:
        with open("best_model_GradientBoostingRegressor.pkl", "rb") as file:
            model = pickle.load(file)

        df = pd.read_csv("parking_dataset.csv")
        weather_mapping = {value: idx for idx, value in enumerate(df["weather"].unique())}
        parking_mapping = {value: idx for idx, value in enumerate(df["parking_type"].unique())}

        df_processed = df.copy()
        df_processed["weather"] = df_processed["weather"].map(weather_mapping)
        df_processed["parking_type"] = df_processed["parking_type"].map(parking_mapping)
        df_processed = df_processed.dropna()
        df_processed = df_processed.drop(columns=["parking_id"], errors="ignore")

        x = df_processed.drop(columns=["occupation_rate"], errors="ignore")
        y = df_processed["occupation_rate"]

        select_k_best = SelectKBest(score_func=f_regression, k="all")
        selected = select_k_best.fit_transform(x, y)

        pca = PCA(n_components=0.95)
        reduced = pca.fit_transform(selected)

        columns = [f"feature_{i}" for i in range(reduced.shape[1])]
        reduced_df = pd.DataFrame(reduced, columns=columns)

        scaler = StandardScaler()
        scaler.fit(reduced_df)
    except Exception as exc:
        raise RuntimeError(f"Could not load model/preprocessing: {exc}") from exc


@app.get("/")
def root():
    return {"service": "ml", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(payload: PredictionInput):
    if payload.weather not in weather_mapping:
        raise HTTPException(status_code=400, detail=f"Unknown weather: {payload.weather}")
    if payload.parking_type not in parking_mapping:
        raise HTTPException(status_code=400, detail=f"Unknown parking_type: {payload.parking_type}")

    row = pd.DataFrame([{
        "hour": payload.hour,
        "day_of_week": payload.day_of_week,
        "temperature": payload.temperature,
        "weather": weather_mapping[payload.weather],
        "event_nearby": payload.event_nearby,
        "parking_type": parking_mapping[payload.parking_type],
        "entries_last_hour": payload.entries_last_hour,
        "exits_last_hour": payload.exits_last_hour,
    }])

    selected = select_k_best.transform(row)
    reduced = pca.transform(selected)
    columns = [f"feature_{i}" for i in range(reduced.shape[1])]
    scaled = scaler.transform(pd.DataFrame(reduced, columns=columns))
    model_input = pd.DataFrame(scaled, columns=columns)

    occupation_rate = float(model.predict(model_input)[0])
    occupation_rate = max(0, min(100, round(occupation_rate, 2)))
    return {"occupation_rate": occupation_rate, "model": "best_model_GradientBoostingRegressor.pkl"}
