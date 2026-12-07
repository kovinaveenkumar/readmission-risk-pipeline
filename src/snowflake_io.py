"""Snowflake connection helpers shared by the loader and Snowflake-backed training.

Uses key-pair auth, configured through environment variables:
SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PRIVATE_KEY_PATH, and optionally
SNOWFLAKE_ROLE (default ACCOUNTADMIN), SNOWFLAKE_WAREHOUSE (default COMPUTE_WH).
"""
import os

import snowflake.connector
from cryptography.hazmat.primitives import serialization


def load_private_key_der(path: str) -> bytes:
    with open(path, "rb") as f:
        key = serialization.load_pem_private_key(f.read(), password=None)
    return key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def connect(database: str = "READMISSION", schema: str = "RAW"):
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        private_key=load_private_key_der(os.environ["SNOWFLAKE_PRIVATE_KEY_PATH"]),
        role=os.environ.get("SNOWFLAKE_ROLE", "ACCOUNTADMIN"),
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
        database=database,
        schema=schema,
    )
