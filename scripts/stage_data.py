"""Validate raw file structure and write a normalized-delimiter staging copy."""

import argparse
from pathlib import Path

import pandas as pd
from pipeline_config import EXPECTED_COLUMNS, NUMERIC_RANGES, paths_for, validate_subject


def stage_data(subject: str = "mat", source_path: Path | None = None) -> dict:
    subject = validate_subject(subject)
    paths = paths_for(subject)
    source_path = Path(source_path) if source_path is not None else paths["raw"]
    if not source_path.exists():
        raise FileNotFoundError(f"Source file was not found: {source_path}")
    df = pd.read_csv(source_path, sep=";")
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError("Schema check failed: source columns do not match the documented UCI schema.")
    for column in NUMERIC_RANGES:
        converted = pd.to_numeric(df[column], errors="coerce")
        if (converted.isna() & df[column].notna()).any():
            raise TypeError(f"Type check failed: {column} has non-numeric value(s).")
        df[column] = converted
    paths["staging"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths["staging"], index=False)
    return {
        "subject": subject,
        "source_file": str(source_path),
        "input_rows": len(df),
        "column_count": len(df.columns),
        "staging_file": str(paths["staging"]),
        "status": "SUCCESS",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=("mat", "por"), default="mat")
    print(stage_data(parser.parse_args().subject))
