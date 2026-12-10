import pandas as pd

import clean_data
import stage_data
from pipeline_config import EXPECTED_COLUMNS


def valid_row():
    return {"school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
            "Medu": 4, "Fedu": 4, "Mjob": "teacher", "Fjob": "health", "reason": "course", "guardian": "mother",
            "traveltime": 2, "studytime": 2, "failures": 0, "schoolsup": "yes", "famsup": "no", "paid": "no",
            "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
            "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 3, "absences": 4,
            "G1": 12, "G2": 13, "G3": 14}


def test_clean_data_rejects_domain_and_duplicate_rows(monkeypatch, pipeline_paths):
    monkeypatch.setattr(stage_data, "paths_for", lambda subject: pipeline_paths)
    monkeypatch.setattr(clean_data, "paths_for", lambda subject: pipeline_paths)
    rows = [valid_row(), valid_row(), {**valid_row(), "age": 30, "school": "XX", "G3": 25}]
    pd.DataFrame(rows, columns=EXPECTED_COLUMNS).to_csv(pipeline_paths["raw"], sep=";", index=False)
    stage_data.stage_data()
    report = clean_data.clean_data()
    assert report["valid_row_count"] == 1
    assert report["rejected_row_count"] == 2
    rejected = pd.read_csv(pipeline_paths["rejected"])
    assert "duplicate_record_detected" in rejected.loc[0, "validation_rule_failed"]
    assert "age_within_domain" in rejected.loc[1, "validation_rule_failed"]
    assert "school_allowed_value" in rejected.loc[1, "validation_rule_failed"]


def test_stage_rejects_incorrect_schema(monkeypatch, pipeline_paths):
    monkeypatch.setattr(stage_data, "paths_for", lambda subject: pipeline_paths)
    pd.DataFrame({"unexpected": [1]}).to_csv(pipeline_paths["raw"], sep=";", index=False)
    try:
        stage_data.stage_data()
    except ValueError as error:
        assert "Schema check failed" in str(error)
    else:
        raise AssertionError("Expected incorrect schema to fail")
