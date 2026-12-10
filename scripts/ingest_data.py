"""Ingest CSV and Excel files into a content-addressed raw data layer."""

import argparse
import hashlib
import json
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "ingested"
INGESTION_LOG_DIR = PROJECT_ROOT / "data" / "reports" / "ingestion_history"
SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xlsm"}


def read_tabular_file(source_path: Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Read a supported tabular file without imposing a dataset-specific schema."""
    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source_path, sep=None, engine="python", encoding="utf-8-sig")
    if suffix in {".xlsx", ".xlsm"}:
        return pd.read_excel(source_path, sheet_name=sheet_name, engine="openpyxl")
    raise ValueError(f"Unsupported file type '{suffix}'. Supported types: CSV, XLSX, XLSM.")


def ingest_file(
    source_path: Path,
    source_name: str | None = None,
    sheet_name: str | int = 0,
    raw_dir: Path = RAW_DIR,
    log_dir: Path = INGESTION_LOG_DIR,
) -> dict:
    """Preserve an input file and write an ingestion success or failure record."""
    source_path = Path(source_path).expanduser().resolve()
    raw_dir = Path(raw_dir).expanduser().resolve()
    log_dir = Path(log_dir).expanduser().resolve()
    ingestion_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    timestamp = datetime.now(timezone.utc).isoformat()
    record = {
        "ingestion_id": ingestion_id,
        "source_name": source_name or source_path.stem,
        "source_path": str(source_path),
        "source_format": source_path.suffix.lower().lstrip("."),
        "ingestion_timestamp_utc": timestamp,
        "file_status": "FAILED",
        "row_count": None,
        "source_sha256": None,
        "raw_copy": None,
        "error": None,
    }

    try:
        if not source_path.is_file():
            raise FileNotFoundError(f"Source file was not found: {source_path}")
        if source_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"Unsupported file type '{source_path.suffix}'. Supported types: CSV, XLSX, XLSM."
            )

        checksum = hashlib.sha256(source_path.read_bytes()).hexdigest()
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_copy = raw_dir / f"{source_path.stem}_{checksum[:12]}{source_path.suffix.lower()}"
        if not raw_copy.exists():
            shutil.copy2(source_path, raw_copy)
        data = read_tabular_file(raw_copy, sheet_name=sheet_name)
        record.update(
            {
                "file_status": "SUCCESS",
                "row_count": len(data),
                "source_sha256": checksum,
                "raw_copy": str(raw_copy),
                "column_count": len(data.columns),
                "columns": [str(column) for column in data.columns],
                "sheet_name": sheet_name if raw_copy.suffix.lower() in {".xlsx", ".xlsm"} else None,
            }
        )
    except Exception as error:
        record["error"] = {"message": str(error), "traceback": traceback.format_exc()}

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"ingestion_{ingestion_id}.json"
    record["log_file"] = str(log_path)
    log_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    if record["file_status"] != "SUCCESS":
        raise RuntimeError(f"Ingestion failed; details logged to {log_path}: {record['error']['message']}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy and register a CSV or Excel source file.")
    parser.add_argument("--input", required=True, type=Path, help="Source CSV, XLSX, or XLSM file")
    parser.add_argument("--source-name", help="Human-readable source label")
    parser.add_argument("--sheet", default="0", help="Excel sheet name or zero-based sheet index")
    args = parser.parse_args()
    sheet_name: str | int = int(args.sheet) if args.sheet.isdigit() else args.sheet
    record = ingest_file(args.input, source_name=args.source_name, sheet_name=sheet_name)
    print(
        f"Ingested {record['row_count']} rows from {record['source_name']}; "
        f"raw copy: {record['raw_copy']}"
    )
    print(f"Ingestion log: {record['log_file']}")


if __name__ == "__main__":
    main()