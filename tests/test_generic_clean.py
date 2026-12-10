import json

import pandas as pd
import pytest

from generic_clean import clean_csv


def test_clean_csv_trims_deduplicates_and_reports_missing(tmp_path):
    source = tmp_path / "source.csv"
    output = tmp_path / "out" / "cleaned.csv"
    report_path = tmp_path / "out" / "report.json"
    source.write_text(
        "name;score;note\n Alice ;88;ok\nAlice;88;ok\nBob;;   \n",
        encoding="utf-8",
    )

    result = clean_csv(source, output, report_path)

    cleaned = pd.read_csv(output)
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(cleaned) == 2
    assert cleaned.loc[0, "name"] == "Alice"
    assert result["duplicate_rows_removed"] == 1
    assert result["rows_with_missing_values"] == 1
    assert result["missing_values_by_column"] == {"name": 0, "score": 1, "note": 1}
    assert saved_report["output_rows"] == 2


def test_clean_csv_refuses_to_overwrite_input(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("value\n1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be different"):
        clean_csv(source, source)