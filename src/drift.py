"""Feature drift check using the Population Stability Index (PSI) against the training data.

Rule of thumb: PSI < 0.1 stable, 0.1 to 0.2 moderate shift, > 0.2 significant shift (alert).
"""
import argparse
import json
import os
import sys

import duckdb
import numpy as np
import pandas as pd

from src.features import FEATURES

PSI_ALERT = 0.2


def psi(expected, actual, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    # Bin edges come from the reference (training) distribution's quantiles.
    inner = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    n_bins = len(inner) + 1
    e_counts = np.bincount(np.searchsorted(inner, expected, side="right"), minlength=n_bins)
    a_counts = np.bincount(np.searchsorted(inner, actual, side="right"), minlength=n_bins)
    e_pct = np.clip(e_counts / e_counts.sum(), 1e-6, None)
    a_pct = np.clip(a_counts / a_counts.sum(), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def check_drift(reference: pd.DataFrame, current: pd.DataFrame, columns=FEATURES, threshold=PSI_ALERT):
    per_feature = {}
    for col in columns:
        score = psi(reference[col], current[col])
        per_feature[col] = {"psi": round(score, 4), "alert": score > threshold}
    return {
        "alert": any(v["alert"] for v in per_feature.values()),
        "threshold": threshold,
        "features": per_feature,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="warehouse/readmission.duckdb")
    ap.add_argument("--reference", default="models/reference_features.csv")
    ap.add_argument("--out", default="reports/drift_report.json")
    ap.add_argument("--fail-on-drift", action="store_true")
    args = ap.parse_args()

    reference = pd.read_csv(args.reference)
    con = duckdb.connect(args.db, read_only=True)
    current = con.execute("select * from main.mart_readmission_features").df()
    con.close()

    report = check_drift(reference, current)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    flagged = [k for k, v in report["features"].items() if v["alert"]]
    if report["alert"]:
        print(f"DRIFT ALERT on: {', '.join(flagged)}")
        if args.fail_on_drift:
            sys.exit(1)
    else:
        print("No drift alerts. All features below PSI threshold.")


if __name__ == "__main__":
    main()
