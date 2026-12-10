import hashlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

import api.app as prediction_api
import scripts.start_api as api_launcher
from monitoring.run_monitor import monitor_batch
from ml.train_model import train_model
import ml.train_dropout_model as dropout_trainer
from ml.train_dropout_model import (
    SEMESTER_TWO_PREFIX,
    TARGET_CLASSES as DROPOUT_TARGET_CLASSES,
    TARGET_COLUMN as DROPOUT_TARGET_COLUMN,
)
from scripts.create_api_example import build_example_payload


def _make_test_model(tmp_path, monkeypatch):
    model_dir = tmp_path / "artifacts" / "mat" / "test-version"
    model_dir.mkdir(parents=True)
    pipeline = Pipeline([("classifier", DummyClassifier(strategy="constant", constant=0))])
    pipeline.fit(pd.DataFrame({"age": [16, 17], "sex": ["F", "M"]}), [0, 1])
    model_path = model_dir / "model.joblib"
    joblib.dump(pipeline, model_path)
    metadata = {
        "model_version": "test-version",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "target_description": "Test academic-failure target, not dropout.",
        "feature_columns": ["age", "sex"],
        "numeric_columns": ["age"],
        "categorical_columns": ["sex"],
        "feature_domains": {
            "age": {"kind": "numeric", "minimum": 15, "maximum": 22, "integer": True},
            "sex": {"kind": "categorical", "allowed_values": ["F", "M"]},
        },
        "excluded_leakage_columns": ["G1", "G2", "G3", "average_grade", "performance_category"],
        "feature_baseline": {
            "age": {
                "dtype": "int64",
                "numeric_bin_edges": [-float("inf"), 16.5, float("inf")],
                "numeric_bin_proportions": [0.5, 0.5],
                "category_proportions": None,
            },
            "sex": {
                "dtype": "object",
                "numeric_bin_edges": None,
                "numeric_bin_proportions": None,
                "category_proportions": {"F": 0.5, "M": 0.5},
            },
        },
    }
    metadata_path = model_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    latest_path = model_dir.parent / "latest.json"
    latest_path.write_text(
        json.dumps({"model": str(model_path), "metadata": str(metadata_path)}), encoding="utf-8"
    )
    monkeypatch.setattr(prediction_api, "MODEL_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(prediction_api, "MONITORING_DIR", tmp_path / "api-monitoring")
    monkeypatch.setattr(prediction_api, "EVENT_LOG", tmp_path / "api-monitoring" / "events.jsonl")
    return tmp_path / "artifacts"


def test_prediction_api_and_observed_metrics(tmp_path, monkeypatch):
    _make_test_model(tmp_path, monkeypatch)
    client = TestClient(prediction_api.app)

    response = client.post("/predict", json={"subject": "mat", "features": {"age": 17, "sex": "F"}})
    assert response.status_code == 200, response.text
    assert response.json()["is_dropout_prediction"] is False
    assert client.get("/metrics").json()["successes"] == 1

    invalid = client.post("/predict", json={"subject": "mat", "features": {"age": 17}})
    assert invalid.status_code == 422
    assert client.get("/metrics").json()["failures"] == 1

    invalid_type = client.post(
        "/predict", json={"subject": "mat", "features": {"age": "seventeen", "sex": "F"}}
    )
    assert invalid_type.status_code == 422
    assert invalid_type.json()["detail"]["invalid_feature_types"] == ["age"]

    out_of_domain = client.post(
        "/predict", json={"subject": "mat", "features": {"age": 99, "sex": "X"}}
    )
    assert out_of_domain.status_code == 422
    assert out_of_domain.json()["detail"]["out_of_domain_features"] == ["age", "sex"]

    model_path = tmp_path / "artifacts" / "mat" / "test-version" / "model.joblib"
    model_path.write_bytes(b"modified model bytes")
    tampered = client.post(
        "/predict", json={"subject": "mat", "features": {"age": 17, "sex": "F"}}
    )
    assert tampered.status_code == 503
    assert "checksum" in tampered.json()["detail"]


def test_api_root_lists_docs_and_health():
    response = TestClient(prediction_api.app).get("/")

    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"
    assert response.json()["health"] == "/health"


def test_dropout_prediction_api_returns_three_outcomes(tmp_path, monkeypatch):
    model_dir = tmp_path / "ml" / "dropout_artifacts" / "test-version"
    model_dir.mkdir(parents=True)
    features = pd.DataFrame({"Age": [18, 19, 20], "Course": ["A", "B", "A"]})
    labels = ["Dropout", "Enrolled", "Graduate"]
    model = Pipeline([("classifier", DummyClassifier(strategy="prior"))])
    model.fit(features, labels)
    model_path = model_dir / "model.joblib"
    joblib.dump(model, model_path)
    metadata = {
        "model_version": "dropout-test-version",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "feature_columns": ["Age", "Course"],
        "numeric_columns": ["Age"],
        "categorical_columns": ["Course"],
        "prediction_timing": "After first semester",
    }
    metadata_path = model_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    pointer = model_dir.parent / "latest.json"
    pointer.write_text(
        json.dumps({"model": str(model_path), "metadata": str(metadata_path)}),
        encoding="utf-8",
    )
    monkeypatch.setattr(prediction_api, "ROOT", tmp_path)
    monkeypatch.setattr(prediction_api, "MONITORING_DIR", tmp_path / "monitoring")
    monkeypatch.setattr(prediction_api, "EVENT_LOG", tmp_path / "monitoring" / "events.jsonl")

    response = TestClient(prediction_api.app).post(
        "/predict/dropout",
        json={"features": {"Age": 19, "Course": "A"}},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["outcome_probabilities"]) == {"Dropout", "Enrolled", "Graduate"}
    assert body["dropout_probability"] == body["outcome_probabilities"]["Dropout"]


def test_batch_monitor_reports_drift_and_quality(tmp_path, monkeypatch):
    model_root = _make_test_model(tmp_path, monkeypatch)
    source = tmp_path / "incoming.csv"
    pd.DataFrame({"age": [20, 21], "sex": ["F", "F"], "G3": [8, 12]}).to_csv(source, index=False)

    report = monitor_batch(
        "mat", source, model_root=model_root, report_root=tmp_path / "reports"
    )

    assert report["row_count"] == 2
    assert report["labeled_performance"] is not None
    assert report["feature_drift"]["age"]["psi"] > 0
    assert report["prediction_counts"] == {"0": 2}


def test_training_records_leakage_controls_and_model_checksums(tmp_path, monkeypatch):
    import ml.train_model as trainer
    from test_validation import valid_row

    source = tmp_path / "training.csv"
    rows = []
    for index in range(40):
        rows.append({**valid_row(), "G3": 5 if index < 12 else 14, "age": 15 + index % 6})
    pd.DataFrame(rows).to_csv(source, index=False)

    class FakeRun:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback_value):
            return False

    monkeypatch.setattr(trainer.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(trainer.mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(trainer.mlflow, "start_run", lambda **kwargs: FakeRun())
    monkeypatch.setattr(trainer.mlflow, "log_param", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer.mlflow, "log_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer.mlflow, "log_artifact", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer.mlflow.sklearn, "log_model", lambda *args, **kwargs: None)

    metadata = train_model(
        "mat",
        input_path=source,
        model_root=tmp_path / "artifacts",
        tracking_root=tmp_path / "tracking",
    )

    assert not set(metadata["feature_columns"]) & {
        "G1", "G2", "G3", "average_grade", "performance_category"
    }
    assert metadata["split_ratios"] == {"train": 0.6, "validation": 0.2, "test": 0.2}
    assert len(metadata["source_sha256"]) == 64
    assert len(metadata["model_sha256"]) == 64


def test_example_payload_matches_trained_feature_contract(tmp_path):
    model_root = tmp_path / "artifacts"
    data_dir = tmp_path / "cleaned"
    data_dir.mkdir()
    model_dir = model_root / "mat"
    model_dir.mkdir(parents=True)
    metadata_path = model_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps({"feature_columns": ["age", "sex"]}), encoding="utf-8"
    )
    (model_dir / "latest.json").write_text(
        json.dumps({"metadata": str(metadata_path)}), encoding="utf-8"
    )
    pd.DataFrame({"age": [16, 18], "sex": ["F", "M"], "G3": [8, 14]}).to_csv(
        data_dir / "student-mat-cleaned.csv", index=False
    )

    payload = build_example_payload("mat", model_root=model_root, data_dir=data_dir)

    assert payload["subject"] == "mat"
    assert set(payload["features"]) == {"age", "sex"}
    assert payload["features"]["age"] == 17


def test_api_launcher_has_guarded_main_entry():
    assert callable(api_launcher.main)


def test_api_launcher_defaults_to_dashboard_port(monkeypatch):
    calls = {}
    monkeypatch.setattr(sys, "argv", ["start_api"])
    monkeypatch.setattr(api_launcher.uvicorn, "run", lambda *args, **kwargs: calls.update(kwargs))

    api_launcher.main()

    assert calls["port"] == 8001


def test_dropout_target_is_real_three_class_and_excludes_later_semester():
    source = pd.read_csv("data/dropout/source/data.csv", sep=";")
    second_semester = {
        column for column in source.columns if column.startswith(SEMESTER_TWO_PREFIX)
    }
    eligible_features = set(source.columns) - second_semester - {DROPOUT_TARGET_COLUMN}

    assert set(source[DROPOUT_TARGET_COLUMN].unique()) == set(DROPOUT_TARGET_CLASSES)
    assert DROPOUT_TARGET_CLASSES == ("Dropout", "Enrolled", "Graduate")
    assert not second_semester & eligible_features
    assert len(second_semester) == 6


def test_dropout_training_saves_three_class_model_without_second_semester(tmp_path, monkeypatch):
    source = pd.read_csv("data/dropout/source/data.csv", sep=";")
    small_source = (
        source.groupby("Target", group_keys=False)
        .sample(n=30, random_state=42)
        .reset_index(drop=True)
    )
    input_path = tmp_path / "dropout-sample.csv"
    small_source.to_csv(input_path, sep=";", index=False)

    class FakeRun:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback_value):
            return False

            monkeypatch.setattr(dropout_trainer.mlflow, "start_run", lambda **kwargs: FakeRun())
            monkeypatch.setattr(dropout_trainer.mlflow, "log_param", lambda *args, **kwargs: None)
            monkeypatch.setattr(dropout_trainer.mlflow, "log_metrics", lambda *args, **kwargs: None)
            monkeypatch.setattr(dropout_trainer.mlflow, "log_artifact", lambda *args, **kwargs: None)
            monkeypatch.setattr(dropout_trainer.mlflow.sklearn, "log_model", lambda *args, **kwargs: None)

    tracking_root = tmp_path / "tracking"
    metadata = dropout_trainer.train_dropout_model(
        input_path=input_path,
        artifact_root=tmp_path / "dropout-artifacts",
        tracking_root=tracking_root,
    )

    assert metadata["target_classes"] == ["Dropout", "Enrolled", "Graduate"]
    assert metadata["task"] == "three_class_dropout_outcome_prediction"
    assert not any(column.startswith(SEMESTER_TWO_PREFIX) for column in metadata["feature_columns"])
    assert metadata["excluded_columns"]
    assert len(metadata["model_sha256"]) == 64
    pointer = json.loads((tmp_path / "dropout-artifacts" / "latest.json").read_text())
    assert Path(pointer["model"]).is_file()
    assert (tracking_root / "mlflow.db").is_file()