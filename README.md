# Insight MLOps

`Insight MLOps` is the `data & IA` deliverable: a compact machine learning product that trains an incident classifier, serves predictions through an API, and returns lightweight explanations for operational teams.

## Why this topic

- Demonstrates the full flow: dataset, training, model persistence, and inference API.
- Stays realistic for a technical evaluation by focusing on incident triage automation.
- Creates a bridge between data science and production usage.

## Stack

- Python 3.11
- Scikit-learn
- Joblib
- FastAPI

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
uvicorn src.main:app --reload
```

## Test

```bash
pytest
```

## Main endpoints

- `GET /health`
- `GET /labels`
- `POST /predict`
- `POST /batch-predict`

## Product value

- Speeds up first-level incident routing.
- Surfaces a confidence score for operator trust.
- Exposes explainability signals that can be shown in a dashboard or SOC workflow.
