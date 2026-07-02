from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_labels_endpoint_exposes_classes() -> None:
    response = client.get("/labels")

    assert response.status_code == 200
    assert set(response.json()["labels"]) == {"application", "network", "security"}


def test_predict_returns_explanation() -> None:
    response = client.post(
        "/predict",
        json={"text": "suspicious sql injection attempts detected by the waf"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["label"] == "security"
    assert payload["confidence"] > 0
    assert "top_terms" in payload


def test_batch_predict_handles_multiple_items() -> None:
    response = client.post(
        "/batch-predict",
        json={
            "items": [
                {"text": "cache miss storm increases endpoint latency"},
                {"text": "packet loss between gateway nodes causes timeout"},
            ]
        },
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
