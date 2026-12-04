import pytest
from fastapi.testclient import TestClient

from backend import api


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "history.sqlite3")
    monkeypatch.setattr(api, "predict_risk", lambda values: {
        "risk_category": "Moderate",
        "probabilities": {"Low": 0.1, "Moderate": 0.7, "High": 0.15, "Urgent": 0.05},
        "drivers": [{"feature": "profile", "message": "Demo driver"}],
        "model_name": "Test model",
    })
    return TestClient(api.app)


def profile(**changes):
    payload = {
        "age": 35, "temperature_c": 37.0, "heart_rate": 78,
        "systolic_bp": 120, "spo2": 98,
        "fever": 0, "cough": 0, "breathlessness": 0, "chest_pain": 0,
        "fatigue": 0, "headache": 0, "nausea": 0,
        "notes": "", "consent_to_save": True,
    }
    payload.update(changes)
    return payload


def test_normal_profile_returns_scores_and_disclaimer(client):
    response = client.post("/screen", json=profile())
    assert response.status_code == 200
    assert response.json()["risk_category"] == "Moderate"
    assert set(response.json()["probabilities"]) == {"Low", "Moderate", "High", "Urgent"}
    assert "cannot diagnose" in response.json()["disclaimer"]


def test_ambiguous_symptom_profile_is_still_scored(client):
    response = client.post("/screen", json=profile(cough=1, fatigue=1, headache=1))
    assert response.status_code == 200
    assert response.json()["risk_category"]


def test_emergency_sign_has_separate_urgent_message(client):
    response = client.post("/screen", json=profile(chest_pain=1))
    assert response.status_code == 200
    assert "emergency" in response.json()["urgent_message"].lower()


def test_out_of_range_input_is_rejected(client):
    response = client.post("/screen", json=profile(spo2=120))
    assert response.status_code == 422


def test_consent_false_does_not_save_history(client):
    response = client.post("/screen", json=profile(consent_to_save=False))
    assert response.status_code == 200
    assert client.get("/history").json()["items"] == []


def test_consented_profile_appears_in_history(client):
    response = client.post("/screen", json=profile())
    assert response.status_code == 200
    history = client.get("/history").json()["items"]
    assert len(history) == 1
    assert history[0]["id"] == response.json()["screening_id"]