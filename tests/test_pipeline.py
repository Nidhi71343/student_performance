import json
import sqlite3

import pandas as pd
import pytest

import clean_data
import create_analytics
import load_to_sqlite
import run_pipeline
import stage_data
from test_validation import valid_row


def test_pipeline_creates_analytics_database_and_log(monkeypatch, pipeline_paths, tmp_path):
    for module in (stage_data, clean_data, create_analytics, load_to_sqlite):
        monkeypatch.setattr(module, "paths_for", lambda subject: pipeline_paths)
    monkeypatch.setattr(run_pipeline, "paths_for", lambda subject: pipeline_paths)
    monkeypatch.setattr(run_pipeline, "DATA_DIR", tmp_path)
    pd.DataFrame([valid_row()]).to_csv(pipeline_paths["raw"], sep=";", index=False)
    result = run_pipeline.run_pipeline()
    assert result["pipeline_status"] == "SUCCESS"
    assert pd.read_csv(pipeline_paths["analytical"]).loc[0, "performance_category"] == "Good"
    summary = json.loads(pipeline_paths["analytics_summary"].read_text())
    assert summary["row_count"] == 1
    assert summary["performance_category_counts"]["Good"] == 1
    assert "Student Performance Report: mat" in pipeline_paths["human_report"].read_text()
    with sqlite3.connect(pipeline_paths["database"]) as connection:
        assert connection.execute("SELECT COUNT(*) FROM student_performance_mat").fetchone()[0] == 1
    log = json.loads((tmp_path / "reports" / "pipeline_run_log_mat.json").read_text())
    assert [stage["stage"] for stage in log["stages"]] == [
        "ingestion",
        "staging",
        "validation_and_cleaning",
        "feature_engineering",
        "database_loading",
        "analytics_generation",
    ]
    assert log["ingestion"]["row_count"] == 1
    assert log["ingestion"]["file_status"] == "SUCCESS"


def test_pipeline_records_failure_log(monkeypatch, pipeline_paths, tmp_path):
    for module in (stage_data, clean_data, create_analytics, load_to_sqlite):
        monkeypatch.setattr(module, "paths_for", lambda subject: pipeline_paths)
    monkeypatch.setattr(run_pipeline, "paths_for", lambda subject: pipeline_paths)
    monkeypatch.setattr(run_pipeline, "DATA_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="Ingestion failed"):
        run_pipeline.run_pipeline()
    log = json.loads((tmp_path / "reports" / "pipeline_run_log_mat.json").read_text())
    assert log["pipeline_status"] == "FAILED"
    assert log["run_id"]
    assert log["duration_seconds"] >= 0
    assert "Source file was not found" in log["errors"][0]["message"]
    ingestion_logs = list((tmp_path / "reports" / "ingestion_history").glob("*.json"))
    assert json.loads(ingestion_logs[0].read_text())["file_status"] == "FAILED"
