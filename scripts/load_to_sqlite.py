"""Load the analytical dataset into the local SQLite reporting database."""

import sqlite3
from pathlib import Path

import pandas as pd

from pipeline_config import paths_for, validate_subject


def load_to_sqlite(subject: str = "mat") -> dict:
    subject = validate_subject(subject)
    paths = paths_for(subject)
    analytical_file = paths["analytical"]
    if not analytical_file.exists():
        raise FileNotFoundError(f"Analytical file was not found: {analytical_file}")

    df = pd.read_csv(analytical_file)
    paths["database"].parent.mkdir(parents=True, exist_ok=True)
    table = f"student_performance_{subject}"
    with sqlite3.connect(paths["database"]) as connection:
        df.to_sql(table, connection, if_exists="replace", index=False)
        row_count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return {"database": str(paths["database"]), "table": table, "rows_loaded": row_count, "status": "SUCCESS"}
