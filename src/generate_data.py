"""Generate synthetic patients and index encounters (no real PHI) and load them into the warehouse 'raw' schema.

Stand-in for Synthea plus a Snowflake bulk load. The 30-day readmission label comes from a known
logistic model, so the classifier has real signal to learn and the pipeline can be tested end to end.
"""
import argparse
import os

import duckdb
import numpy as np
import pandas as pd


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def generate(n_patients: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = n_patients

    ids = [f"P{i:06d}" for i in range(n)]
    age = rng.integers(18, 95, n)
    sex = rng.choice(["F", "M"], n)
    insurance = rng.choice(
        ["medicare", "medicaid", "commercial", "uninsured"], n, p=[0.40, 0.20, 0.30, 0.10]
    )
    admission_type = rng.choice(["emergency", "elective"], n, p=[0.6, 0.4])
    length_of_stay = rng.poisson(4, n) + 1
    n_meds = rng.poisson(6, n)
    n_comorb = rng.poisson(2, n)
    n_prior = rng.poisson(0.5, n)

    z = (
        -4.0
        + 0.02 * (age - 50)
        + 0.35 * n_prior
        + 0.10 * length_of_stay
        + 0.05 * n_meds
        + 0.25 * n_comorb
        + 0.5 * (admission_type == "emergency")
        - 0.3 * (insurance == "commercial")
    )
    readmitted = rng.binomial(1, sigmoid(z))

    patients = pd.DataFrame(
        {"patient_id": ids, "age": age, "sex": sex, "insurance": insurance}
    )
    encounters = pd.DataFrame(
        {
            "encounter_id": [f"E{i:06d}" for i in range(n)],
            "patient_id": ids,
            "admit_date": pd.Timestamp("2025-01-01")
            + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
            "length_of_stay_days": length_of_stay,
            "admission_type": admission_type,
            "n_medications": n_meds.astype(float),
            "n_comorbidities": n_comorb,
            "n_prior_admissions_12m": n_prior,
            "readmitted_30d": readmitted,
        }
    )
    # Simulate messy source data: ~1% missing medication counts, fixed in dbt staging.
    missing = rng.random(n) < 0.01
    encounters.loc[missing, "n_medications"] = np.nan
    return patients, encounters


def load(db_path: str, patients: pd.DataFrame, encounters: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    con = duckdb.connect(db_path)
    con.execute("create schema if not exists raw")
    con.register("patients_df", patients)
    con.register("encounters_df", encounters)
    con.execute("create or replace table raw.patients as select * from patients_df")
    con.execute("create or replace table raw.encounters as select * from encounters_df")
    con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="warehouse/readmission.duckdb")
    ap.add_argument("--patients", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    p, e = generate(args.patients, args.seed)
    load(args.db, p, e)
    print(f"Loaded {len(p)} patients and {len(e)} encounters into {args.db}")
    print(f"Readmission rate: {e['readmitted_30d'].mean():.1%}")
