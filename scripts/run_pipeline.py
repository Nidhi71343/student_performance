"""Run the parameterized local ETL pipeline and always persist a run log."""

import argparse
import json
import time
import traceback
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

from clean_data import clean_data
from create_analytics import create_analytics, generate_analytics_reports
from ingest_data import ingest_file
from load_to_sqlite import load_to_sqlite
from pipeline_config import DATA_DIR, paths_for, validate_subject
from stage_data import stage_data


def run_pipeline(subject: str = "mat") -> dict:
    subject = validate_subject(subject)
    paths = paths_for(subject)
    run_log = DATA_DIR / "reports" / f"pipeline_run_log_{subject}.json"
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    started = time.perf_counter()
    log = {"run_id": run_id, "subject": subject,
           "pipeline_start_time": datetime.now(timezone.utc).isoformat(),
           "pipeline_end_time": None, "pipeline_status": "RUNNING", "stages": [], "errors": []}
    try:
        ingestion = ingest_file(
            paths["raw"],
            source_name=f"UCI Student Performance ({subject})",
            raw_dir=DATA_DIR / "raw" / "ingested",
            log_dir=DATA_DIR / "reports" / "ingestion_history",
        )
        log["ingestion"] = ingestion
        log["source_sha256"] = ingestion["source_sha256"]
        log["stages"].append({"stage": "ingestion", "status": "SUCCESS", "result": ingestion})
        stage_result = stage_data(subject, source_path=Path(ingestion["raw_copy"]))
        log["stages"].append({"stage": "staging", "status": "SUCCESS", "result": stage_result})
        for name, action in (
            ("validation_and_cleaning", clean_data),
            ("feature_engineering", create_analytics),
            ("database_loading", load_to_sqlite),
            ("analytics_generation", generate_analytics_reports),
        ):
            result = action(subject)
            log["stages"].append({"stage": name, "status": "SUCCESS", "result": result})
        log["pipeline_status"] = "SUCCESS"
    except Exception as error:
        log["pipeline_status"] = "FAILED"
        log["errors"].append({"message": str(error), "traceback": traceback.format_exc()})
        raise
    finally:
        log["pipeline_end_time"] = datetime.now(timezone.utc).isoformat()
        log["duration_seconds"] = round(time.perf_counter() - started, 3)
        run_log.parent.mkdir(parents=True, exist_ok=True)
        run_log.write_text(json.dumps(log, indent=2), encoding="utf-8")
        history_dir = run_log.parent / "history"
        history_dir.mkdir(parents=True, exist_ok=True)
        (history_dir / f"pipeline_run_log_{subject}_{run_id}.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8"
        )
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=("mat", "por"), default="mat")
    try:
        result = run_pipeline(parser.parse_args().subject)
        print(f"Pipeline succeeded for {result['subject']}; {len(result['stages'])} stages completed.")
    except Exception as error:
        print(f"PIPELINE FAILED: {error}")
        raise SystemExit(1)
