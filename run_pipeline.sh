#!/usr/bin/env bash
# Runs the whole pipeline locally or in CI: generate data -> dbt build (transform + tests) -> train -> drift check.
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p warehouse models reports

python -m src.generate_data --db warehouse/readmission.duckdb
(cd dbt_project && dbt build --profiles-dir .)
python -m src.train --db warehouse/readmission.duckdb --out models
python -m src.drift --db warehouse/readmission.duckdb --reference models/reference_features.csv --out reports/drift_report.json
