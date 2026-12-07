import json

from fastapi.testclient import TestClient

from api import events
from api.main import app

client = TestClient(app)

FEATURES = {
    "age": 72,
    "is_female": 1,
    "is_commercial": 0,
    "length_of_stay_days": 6,
    "n_medications": 9,
    "n_comorbidities": 3,
    "n_prior_admissions_12m": 2,
    "is_emergency": 1,
}


def _event(event_id="evt-1", **overrides):
    return {
        "event_id": event_id,
        "event_type": "discharge",
        "encounter_id": "E000001",
        "features": {**FEATURES, **overrides},
    }


def test_discharge_event_returns_workflow_action(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "OUTBOX_PATH", str(tmp_path / "outbox.jsonl"))
    r = client.post("/events/discharge", json=_event())
    assert r.status_code == 200
    body = r.json()
    assert body["action"] in {"create_care_management_task", "no_action"}
    assert body["high_risk"] == (body["action"] == "create_care_management_task")


def test_every_decision_is_written_to_outbox(tmp_path, monkeypatch):
    outbox = tmp_path / "outbox.jsonl"
    monkeypatch.setattr(events, "OUTBOX_PATH", str(outbox))
    client.post("/events/discharge", json=_event("evt-a"))
    client.post("/events/discharge", json=_event("evt-b", age=30, is_emergency=0))
    lines = [json.loads(line) for line in outbox.read_text().splitlines()]
    assert [line["event_id"] for line in lines] == ["evt-a", "evt-b"]


def test_wrong_event_type_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "OUTBOX_PATH", str(tmp_path / "outbox.jsonl"))
    r = client.post("/events/discharge", json={**_event(), "event_type": "admit"})
    assert r.status_code == 422
