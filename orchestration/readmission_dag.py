"""Airflow DAG for the readmission pipeline: load -> dbt build -> train -> drift check.

Reference orchestration. It mirrors run_pipeline.sh, with Snowflake as the warehouse.
Not executed in this project's CI. Set SNOWFLAKE_* variables in the Airflow environment.
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = "/opt/readmission-risk-pipeline"

default_args = {"retries": 2, "retry_delay": timedelta(minutes=5)}

with DAG(
    dag_id="readmission_risk_weekly",
    start_date=datetime(2026, 1, 1),
    schedule="0 6 * * 1",  # Mondays 06:00
    catchup=False,
    default_args=default_args,
    tags=["ml", "snowflake"],
) as dag:
    load = BashOperator(task_id="load_raw", bash_command=f"cd {PROJECT} && python -m src.load_snowflake")
    dbt_build = BashOperator(
        task_id="dbt_build",
        bash_command=f"cd {PROJECT}/dbt_project && dbt build --profiles-dir ../dbt_snowflake --target snowflake",
    )
    train = BashOperator(
        task_id="train",
        bash_command=f"cd {PROJECT} && python -m src.train --source snowflake",
    )
    drift = BashOperator(
        task_id="drift_check",
        bash_command=f"cd {PROJECT} && python -m src.drift --fail-on-drift",
    )

    load >> dbt_build >> train >> drift
