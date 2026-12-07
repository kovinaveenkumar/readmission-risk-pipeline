"""Load the synthetic patients and encounters into Snowflake RAW tables.

Run from the project root after setting SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER and
SNOWFLAKE_PRIVATE_KEY_PATH (key-pair auth, same as dbt). Uses the same seed as
generate_data.py, so the data matches the local DuckDB warehouse.
"""
from snowflake.connector.pandas_tools import write_pandas

from src.generate_data import generate
from src.snowflake_io import connect


def main() -> None:
    conn = connect(database="READMISSION", schema="RAW")
    patients, encounters = generate()
    # Snowflake folds unquoted names to upper case, so write upper-case columns.
    patients.columns = [c.upper() for c in patients.columns]
    encounters.columns = [c.upper() for c in encounters.columns]
    # Send real DATE values; plain datetimes were stored as integers.
    encounters["ADMIT_DATE"] = encounters["ADMIT_DATE"].dt.date
    try:
        cur = conn.cursor()
        cur.execute("DROP TABLE IF EXISTS RAW.PATIENTS")
        cur.execute("DROP TABLE IF EXISTS RAW.ENCOUNTERS")
        for name, df in [("PATIENTS", patients), ("ENCOUNTERS", encounters)]:
            ok, _, nrows, _ = write_pandas(
                conn, df, table_name=name, database="READMISSION", schema="RAW",
                overwrite=True, auto_create_table=True,
            )
            print(f"RAW.{name}: ok={ok} rows={nrows}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
