import os

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://localhost:8001")

app = FastAPI(title="Parking Occupancy Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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


@app.get("/")
def root():
    return {"service": "backend", "docs": "/docs", "ml": ML_SERVICE_URL}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(payload: PredictionInput):
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.post(f"{ML_SERVICE_URL}/predict", json=payload.model_dump())
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"ML service error: {exc}") from exc
