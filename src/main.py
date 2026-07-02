from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.modeling import load_or_train_model, predict_with_explanation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "incidents.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "incident_classifier.joblib"
MODEL = load_or_train_model(DATA_PATH, MODEL_PATH)

app = FastAPI(
    title="Insight MLOps",
    description="Incident intelligence API for classification, confidence scoring, and lightweight explainability.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    text: str = Field(min_length=10, max_length=300)


class BatchPredictionRequest(BaseModel):
    items: list[PredictionRequest]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/labels")
def labels() -> dict[str, list[str]]:
    return {"labels": list(MODEL.classes_)}


@app.post("/predict")
def predict(payload: PredictionRequest) -> dict[str, object]:
    return predict_with_explanation(MODEL, payload.text)


@app.post("/batch-predict")
def batch_predict(payload: BatchPredictionRequest) -> dict[str, list[dict[str, object]]]:
    return {"predictions": [predict_with_explanation(MODEL, item.text) for item in payload.items]}
