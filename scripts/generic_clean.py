"""Clean arbitrary CSV tables using conservative, schema-independent rules."""

import argparse
import json
from pathlib import Path

import pandas as pd


def clean_csv(input_path: Path, output_path: Path, report_path: Path | None = None) -> dict:
    """Trim text, remove duplicate rows, and report missing values without imputing them."""
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    report_path = (
        Path(report_path).expanduser().resolve()
        if report_path is not None
        else output_path.with_suffix(".report.json")
    )

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV was not found: {input_path}")
    if input_path in (output_path, report_path) or output_path == report_path:
        raise ValueError("Input, output, and report paths must be different files.")

    df = pd.read_csv(input_path, sep=None, engine="python", encoding="utf-8-sig")
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        df[column] = df[column].replace("", pd.NA)

    missing_by_column = df.isna().sum().astype(int).to_dict()
    rows_with_missing_values = int(df.isna().any(axis=1).sum())
    duplicate_mask = df.duplicated(keep="first")
    duplicate_rows_removed = int(duplicate_mask.sum())
    cleaned = df.loc[~duplicate_mask].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    report = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "input_rows": len(df),
        "output_rows": len(cleaned),
        "duplicate_rows_removed": duplicate_rows_removed,
        "rows_with_missing_values": rows_with_missing_values,
        "missing_values_by_column": missing_by_column,
        "column_types": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "cleaning_actions": [
            "Trimmed leading and trailing whitespace in text cells",
            "Converted blank text cells to missing values",
            "Removed exact duplicate rows after text normalization",
            "Preserved missing values without filling them",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Conservatively clean a CSV and create a quality report."
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to the source CSV")
    parser.add_argument("--output", type=Path, help="Cleaned CSV path (defaults to *_cleaned.csv)")
    parser.add_argument("--report", type=Path, help="JSON report path (defaults beside output)")
    args = parser.parse_args()

    output_path = args.output or args.input.with_name(f"{args.input.stem}_cleaned.csv")
    report = clean_csv(args.input, output_path, args.report)
    print(f"Cleaned {report['input_rows']} rows to {report['output_rows']} rows.")
    print(f"Output: {report['output_file']}")
    print(f"Duplicate rows removed: {report['duplicate_rows_removed']}")
    print(f"Rows with missing values retained: {report['rows_with_missing_values']}")


if __name__ == "__main__":
    main()