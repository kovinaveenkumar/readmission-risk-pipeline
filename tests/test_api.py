from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

PAYLOAD = {
    "age": 72,
    "is_female": 1,
    "is_commercial": 0,
    "length_of_stay_days": 6,
    "n_medications": 9,
    "n_comorbidities": 3,
    "n_prior_admissions_12m": 2,
    "is_emergency": 1,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_probability_in_range():
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["readmission_probability"] <= 1.0
    assert body["high_risk"] == (body["readmission_probability"] >= 0.5)


def test_predict_rejects_implausible_age():
    r = client.post("/predict", json={**PAYLOAD, "age": 5})
    assert r.status_code == 422
