import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


@pytest.fixture
def pipeline_paths(tmp_path):
    return {
        "raw": tmp_path / "raw.csv", "staging": tmp_path / "staging.csv",
        "cleaned": tmp_path / "cleaned.csv", "rejected": tmp_path / "rejected.csv",
        "analytical": tmp_path / "analytics.csv", "validation_report": tmp_path / "validation.json",
        "analytics_summary": tmp_path / "summary.json",
        "human_report": tmp_path / "report.md",
        "database": tmp_path / "performance.sqlite",
    }
