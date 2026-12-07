"""Event-driven workflow endpoint (Elementum-style automation, simplified).

An upstream system (EHR, ADT feed, or a workflow platform) posts an encounter event. The service scores it
and returns a workflow action. High-risk discharges create a care-management task, and every decision is
appended to an outbox file so the downstream system can pick it up and it can be audited.
"""
import json
import os
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from api.scoring import Encounter as EncounterFeatures
from api.scoring import score

OUTBOX_PATH = os.getenv("WORKFLOW_OUTBOX", "reports/workflow_outbox.jsonl")
HIGH_RISK_THRESHOLD = float(os.getenv("HIGH_RISK_THRESHOLD", "0.5"))

router = APIRouter(prefix="/events", tags=["events"])


class DischargeEvent(BaseModel):
    event_id: str = Field(min_length=1, max_length=64)
    event_type: Literal["discharge"]
    encounter_id: str = Field(min_length=1, max_length=64)
    features: EncounterFeatures


class WorkflowAction(BaseModel):
    event_id: str
    encounter_id: str
    action: Literal["create_care_management_task", "no_action"]
    readmission_probability: float
    high_risk: bool
    created_at: str


def _append_outbox(record: dict) -> None:
    os.makedirs(os.path.dirname(OUTBOX_PATH) or ".", exist_ok=True)
    with open(OUTBOX_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


@router.post("/discharge", response_model=WorkflowAction)
def handle_discharge(event: DischargeEvent):
    result = score(event.features)
    high_risk = result.readmission_probability >= HIGH_RISK_THRESHOLD
    action = WorkflowAction(
        event_id=event.event_id,
        encounter_id=event.encounter_id,
        action="create_care_management_task" if high_risk else "no_action",
        readmission_probability=result.readmission_probability,
        high_risk=high_risk,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    _append_outbox(action.model_dump())
    return action
