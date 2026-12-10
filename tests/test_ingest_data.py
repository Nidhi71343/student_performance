import json

import pandas as pd
import pytest

from ingest_data import ingest_file


def test_csv_ingestion_preserves_one_copy_and_logs_metadata(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("student,score\nS1,88\nS2,91\n", encoding="utf-8")
    raw_dir = tmp_path / "data" / "raw"
    log_dir = tmp_path / "data" / "logs"

    first = ingest_file(source, "approved source", raw_dir=raw_dir, log_dir=log_dir)
    second = ingest_file(source, "approved source", raw_dir=raw_dir, log_dir=log_dir)

    assert first["row_count"] == 2
    assert first["file_status"] == "SUCCESS"
    assert first["source_sha256"] == second["source_sha256"]
    assert first["raw_copy"] == second["raw_copy"]
    assert len(list(raw_dir.iterdir())) == 1
    assert json.loads(open(first["log_file"], encoding="utf-8").read())["source_name"] == "approved source"


def test_excel_ingestion_reads_selected_sheet(tmp_path):
    source = tmp_path / "source.xlsx"
    pd.DataFrame({"student": ["S1"], "score": [88]}).to_excel(
        source, index=False, sheet_name="Results"
    )

    record = ingest_file(
        source,
        sheet_name="Results",
        raw_dir=tmp_path / "raw",
        log_dir=tmp_path / "logs",
    )

    assert record["file_status"] == "SUCCESS"
    assert record["row_count"] == 1
    assert record["sheet_name"] == "Results"


def test_failed_ingestion_is_logged(tmp_path):
    source = tmp_path / "missing.csv"
    log_dir = tmp_path / "logs"

    with pytest.raises(RuntimeError, match="Ingestion failed"):
        ingest_file(source, raw_dir=tmp_path / "raw", log_dir=log_dir)

    log = json.loads(next(log_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert log["file_status"] == "FAILED"
    assert "not found" in log["error"]["message"]