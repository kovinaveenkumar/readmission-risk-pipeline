"""Shared model loading and scoring, used by the REST endpoint and the event workflow."""
import os
from functools import lru_cache

import joblib
import pandas as pd
from pydantic import BaseModel, Field

from src.features import FEATURES

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")


class Encounter(BaseModel):
    age: int = Field(ge=18, le=120)
    is_female: int = Field(ge=0, le=1)
    is_commercial: int = Field(ge=0, le=1)
    length_of_stay_days: int = Field(ge=0, le=365)
    n_medications: int = Field(ge=0, le=200)
    n_comorbidities: int = Field(ge=0, le=50)
    n_prior_admissions_12m: int = Field(ge=0, le=100)
    is_emergency: int = Field(ge=0, le=1)


class Prediction(BaseModel):
    readmission_probability: float
    high_risk: bool


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODEL_PATH)


def score(encounter: Encounter) -> Prediction:
    row = pd.DataFrame([encounter.model_dump()])[FEATURES]
    prob = float(get_model().predict_proba(row)[0, 1])
    return Prediction(readmission_probability=round(prob, 4), high_risk=prob >= 0.5)
