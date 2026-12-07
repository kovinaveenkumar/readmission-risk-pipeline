"""FastAPI service that serves the readmission risk model."""
from fastapi import FastAPI

from api.events import router as events_router
from api.scoring import Encounter, Prediction, score

app = FastAPI(title="Readmission Risk API", version="1.0.0")
app.include_router(events_router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(encounter: Encounter):
    return score(encounter)
