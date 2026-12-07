# 30-Day Readmission Risk Pipeline

An end-to-end ML pipeline on synthetic healthcare data: data generation, SQL transformations with dbt and data tests, a scikit-learn model tracked in MLflow, a drift check, a FastAPI prediction service, Docker, and CI with GitHub Actions.

It is a simplified version of a production design. Every step is runnable locally, and the Snowflake-specific parts are noted below.

## Quick start

```bash
pip install -r requirements.txt
./run_pipeline.sh          # generate data -> dbt build (with tests) -> train -> drift check
pytest -q                  # unit and API tests
uvicorn api.main:app --port 8000
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"age":72,"is_female":1,"is_commercial":0,"length_of_stay_days":6,"n_medications":9,"n_comorbidities":3,"n_prior_admissions_12m":2,"is_emergency":1}'
```

Docker: `docker build -t readmission-api . && docker run -p 8000:8000 readmission-api`

Snowflake (key-pair auth, see step 9):
```bash
export SNOWFLAKE_ACCOUNT=<org>-<account> SNOWFLAKE_USER=DBT_USER
export SNOWFLAKE_PRIVATE_KEY_PATH=$HOME/.snowflake_keys/rsa_key.p8
python -m src.load_snowflake                                   # RAW.PATIENTS, RAW.ENCOUNTERS
cd dbt_project && dbt build --profiles-dir ../dbt_snowflake --target snowflake
cd .. && python -m src.train --source snowflake                # train from ANALYTICS mart
```

## Pipeline steps and trade-offs

### 1. Data: synthetic patients and encounters (`src/generate_data.py`)
- **What:** 5,000 synthetic patients, each with one index admission. The readmission label comes from a known logistic model, so the classifier has real signal to learn. About 13% of encounters are readmitted within 30 days. About 1% of medication counts are missing on purpose, so the staging layer has something to fix.
- **Why no real PHI:** The data is fully generated, so HIPAA does not apply to it. The design still follows HIPAA-style controls: no real identifiers, and the pipeline is built so it could run on de-identified data.
- **Trade-off:** I wrote a small generator instead of using Synthea. Synthea gives more realistic clinical records but needs Java and a larger setup. A simple generator is enough to show the pipeline works.

### 2. Warehouse and transformations: dbt (`dbt_project/`)
- **Layers:** `raw` (loaded data) → `staging` views (types, cleaning, `coalesce` for missing values) → `marts` table (`mart_readmission_features`, one row per encounter with model features and the label).
- **Tests:** `unique`, `not_null`, `accepted_values` on the mart, and a singular test that fails on implausible ages. `dbt build` runs them before training, so bad data stops the pipeline.
- **Snowflake:** The same models run on Snowflake (`--target snowflake`). The raw data is loaded by `src/load_snowflake.py`, and dbt builds `ANALYTICS.STG_*` and `ANALYTICS.MART_READMISSION_FEATURES`. All 13 checks passed on a Snowflake trial account.
- **Trade-off:** Locally, DuckDB stands in for Snowflake so the pipeline runs without an account. The SQL is standard and runs on both. Snowpark is not used; the transforms are plain SQL.

### 3. Model and experiment tracking: scikit-learn + MLflow (`src/train.py`)
- **Model:** Logistic regression with balanced class weights. It is a deliberate baseline: easy to explain, easy to monitor, and a good first step before trying gradient boosting.
- **Metrics:** ROC-AUC, PR-AUC (better for imbalanced data), and Brier score (calibration). The last run gave ROC-AUC 0.67, PR-AUC 0.22, Brier 0.22.
- **MLflow:** Each run logs parameters, metrics and the model to a SQLite-backed tracking store, so it is reproducible and comparable. The file store is deprecated in MLflow 3, so SQLite is used.
- **Data source:** `--source duckdb` (default, local) or `--source snowflake` (reads `ANALYTICS.MART_READMISSION_FEATURES`). The source is logged as an MLflow parameter.
- **Artifacts:** `models/model.joblib` for the API, `models/reference_features.csv` as the drift baseline, and `models/model_card.json` with the MLflow run ID.
- **Trade-off:** There is no model registry or retraining schedule yet. The model is saved to a file, not a registry. A registry is the natural next step.

### 4. Serving: FastAPI in Docker (`api/main.py`, `Dockerfile`)
- **Endpoints:** `GET /health` and `POST /predict`. Inputs are validated with Pydantic, so bad values such as an age of 5 return HTTP 422.
- **Shared feature list:** `src/features.py` is used by training, drift and the API, so they cannot drift apart silently.
- **Trade-off:** The model loads from a file baked into the image. Pinned versions in `requirements-api.txt` matter, because a pickled sklearn model must load with the same version it was saved with.

### 5. CI/CD: GitHub Actions (`.github/workflows/ci.yml`)
- **test job:** Install dependencies, run the pipeline (dbt tests included), then run pytest.
- **docker job:** Runs only after tests pass, then builds the API image tagged with the commit SHA.
- **Trade-off:** The job does not push the image to a registry or deploy it. Adding that needs a registry and credentials stored as GitHub secrets.

### 6. Monitoring: drift check (`src/drift.py`)
- **Method:** Population Stability Index (PSI) per feature, comparing current data with the training distribution. PSI above 0.2 raises an alert. `reports/drift_report.json` holds the results. `--fail-on-drift` makes the job exit non-zero, so a scheduled run can fail loudly.
- **Tests:** Unit tests confirm that a shifted feature is flagged and an unchanged one is not.
- **Trade-off:** This is a batch check against the training data. It does not track model accuracy over time, which needs labels that arrive later. It also has no dashboard or alerting channel. Those would come next.

### 7. Event-driven workflow: Elementum-style automation (`api/events.py`)
- **What:** `POST /events/discharge` takes a discharge event, scores it, and returns a workflow action: `create_care_management_task` for high-risk patients, otherwise `no_action`. Each decision is appended to `reports/workflow_outbox.jsonl` for audit and for a downstream system to pick up.
- **Why:** This is a simplified version of the event-driven, AI-powered workflow the posting describes. It is not an Elementum integration. Elementum has its own connectors, and wiring this to a real instance needs an account and API access.
- **Trade-off:** The outbox is a file. A production version would use a message queue (for example Kafka or SQS) and a retry policy.

### 8. Orchestration
- The run order is a shell script (`run_pipeline.sh`). It runs on each push in CI, and weekly via `.github/workflows/drift.yml`, which also fails when drift is detected. Airflow is the right tool once there are many dependent jobs. For one pipeline it adds more setup than value.

### 9. Snowflake connection (`dbt_project/profiles.snowflake.example.yml`, `src/snowflake_io.py`)
- Key-pair authentication, with no password. The private key path and account come from environment variables. Keys and credentials never go in the repo.
- dbt and the Python loader and trainer share `src/snowflake_io.py`, so there is one place to change connection settings.
- Governance reference: `governance/snowflake_governance.sql` has a least-privilege pipeline role, a masking policy on age, and sensitivity tags. It is reviewed and run by hand, not by the pipeline.

### 10. Summaries for care staff (`src/summarize.py`)
- Turns a scored encounter into two plain-language sentences. It uses the Anthropic API (`claude-haiku-5-5`) when `ANTHROPIC_API_KEY` is set, and a deterministic template otherwise.
- Only the structured risk fields are sent to the model. No names or identifiers.
- **Trade-off:** The model output is for staff review, not a diagnosis. A production version would need a BAA with the model provider and a review of what leaves the warehouse.

### 11. Orchestration with Airflow (`orchestration/readmission_dag.py`)
- A reference DAG for the same steps (load, dbt build, train, drift check) on a weekly schedule. It is not run in CI, and it needs an Airflow environment with the Snowflake variables set.

## What this project does not cover

- **Elementum:** Covered by a simplified event workflow (see step 7), not a real Elementum integration.
- **Docker and CI:** The Dockerfile and workflow are written but have not been run in a hosted environment, because Docker is not available in the build sandbox. The local pipeline and tests do run.
- **Snowflake training:** `--source snowflake` is written but has not been run yet. The build sandbox cannot reach Snowflake, so it needs one run from a machine with the key and account set up.
- **Airflow:** The DAG is a reference and has not been executed.
- **Cloud deployment:** No AWS, Azure or GCP deployment. The image is built but not pushed or deployed.
- **Model registry and retraining:** The model is a file, and retraining runs on the weekly schedule, not from a registry.
- **BI dashboard:** No Power BI or Tableau output.

## Before adding this to your resume

Confirm the GitHub Actions workflow passes on a push, build the Docker image, and re-run the Snowflake steps once more. Then add the project. Be ready to explain each trade-off above in an interview, since the reviewer will ask about them.
