"""Train a 30-day readmission classifier, log the run to MLflow, and save artifacts for the API and drift checks."""
import argparse
import json
import os

import duckdb
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES, LABEL


def load_mart(db_path: str):
    con = duckdb.connect(db_path, read_only=True)
    df = con.execute("select * from main.mart_readmission_features").df()
    con.close()
    return df


def load_mart_snowflake():
    """Read the dbt mart from READMISSION.ANALYTICS (needs SNOWFLAKE_* env vars)."""
    from src.snowflake_io import connect

    conn = connect(database="READMISSION", schema="ANALYTICS")
    try:
        df = conn.cursor().execute("select * from MART_READMISSION_FEATURES").fetch_pandas_all()
    finally:
        conn.close()
    # Snowflake returns upper-case column names; the model expects the lower-case names in FEATURES.
    df.columns = [c.lower() for c in df.columns]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["duckdb", "snowflake"], default="duckdb")
    ap.add_argument("--db", default="warehouse/readmission.duckdb")
    ap.add_argument("--out", default="models")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_mart_snowflake() if args.source == "snowflake" else load_mart(args.db)
    X, y = df[FEATURES], df[LABEL]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )

    # Baseline on purpose: logistic regression is easy to explain in an interview and easy to monitor.
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
    )

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("readmission-risk")
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "model": "logistic_regression",
                "data_source": args.source,
                "class_weight": "balanced",
                "test_size": 0.2,
                "seed": args.seed,
                "n_train": len(X_tr),
                "n_test": len(X_te),
                "features": ",".join(FEATURES),
            }
        )
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        metrics = {
            "roc_auc": float(roc_auc_score(y_te, proba)),
            "pr_auc": float(average_precision_score(y_te, proba)),
            "brier": float(brier_score_loss(y_te, proba)),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        run_id = run.info.run_id

    os.makedirs(args.out, exist_ok=True)
    joblib.dump(model, os.path.join(args.out, "model.joblib"))
    # Training features are the reference distribution for drift checks.
    X_tr.to_csv(os.path.join(args.out, "reference_features.csv"), index=False)
    with open(os.path.join(args.out, "model_card.json"), "w") as f:
        json.dump({"mlflow_run_id": run_id, "metrics": metrics, "features": FEATURES}, f, indent=2)

    print(f"MLflow run {run_id}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
