"""Serve versioned academic-failure models and record operational metrics."""

import json
import hashlib
import math
from numbers import Real
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "ml" / "artifacts"
MONITORING_DIR = ROOT / "monitoring"
EVENT_LOG = MONITORING_DIR / "prediction_events.jsonl"

app = FastAPI(title="Student Academic Failure API", version="1.0.0")


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {
        "service": "Student Academic Failure API",
        "docs": "/docs",
        "health": "/health",
    }


class PredictionRequest(BaseModel):
    subject: Literal["mat", "por"]
    features: dict[str, Any] = Field(min_length=1)


class DropoutPredictionRequest(BaseModel):
    features: dict[str, Any] = Field(min_length=1)


def _load_latest(subject: str):
    pointer_path = MODEL_ROOT / subject / "latest.json"
    if not pointer_path.is_file():
        raise HTTPException(status_code=503, detail=f"No trained model is available for {subject}.")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    metadata_path = Path(pointer["metadata"])
    model_path = Path(pointer["model"])
    if not metadata_path.is_absolute():
        metadata_path = ROOT / metadata_path
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not metadata_path.is_file() or not model_path.is_file():
        raise HTTPException(status_code=503, detail="The registered model artifact is missing.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_hash = metadata.get("model_sha256")
    if expected_hash:
        actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise HTTPException(status_code=503, detail="The model artifact checksum does not match its metadata.")
    return joblib.load(model_path), metadata


def _load_latest_dropout():
    artifact_root = ROOT / "ml" / "dropout_artifacts"
    pointer_path = artifact_root / "latest.json"
    if not pointer_path.is_file():
        raise HTTPException(status_code=503, detail="No dropout outcome model is available.")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    metadata_path = Path(pointer["metadata"])
    model_path = Path(pointer["model"])
    if not metadata_path.is_absolute():
        metadata_path = ROOT / metadata_path
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not metadata_path.is_file() or not model_path.is_file():
        raise HTTPException(status_code=503, detail="The dropout model artifact is missing.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_hash = metadata.get("model_sha256")
    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if expected_hash and actual_hash != expected_hash:
        raise HTTPException(status_code=503, detail="The dropout model checksum does not match its metadata.")
    return joblib.load(model_path), metadata


def _write_event(event: dict) -> None:
    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    with EVENT_LOG.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


@app.get("/health")
def health() -> dict:
    available = {
        subject: (MODEL_ROOT / subject / "latest.json").is_file()
        for subject in ("mat", "por")
    }
    return {
        "status": "ok",
        "models_available": available,
        "dropout_outcome_model_available": (
            ROOT / "ml" / "dropout_artifacts" / "latest.json"
        ).is_file(),
    }


@app.get("/metrics")
def metrics() -> dict:
    if not EVENT_LOG.is_file():
        return {
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "average_latency_ms": None,
            "predicted_classes": {},
        }
    events = [json.loads(line) for line in EVENT_LOG.read_text(encoding="utf-8").splitlines() if line]
    latencies = [event["latency_ms"] for event in events if event.get("latency_ms") is not None]
    classes = Counter(str(event["prediction"]) for event in events if event.get("prediction") is not None)
    return {
        "requests": len(events),
        "successes": sum(event.get("status") == "success" for event in events),
        "failures": sum(event.get("status") == "failed" for event in events),
        "average_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "predicted_classes": dict(classes),
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    started = time.perf_counter()
    model_version = None
    status = "failed"
    prediction_value = None
    try:
        model, metadata = _load_latest(request.subject)
        model_version = metadata["model_version"]
        expected = set(metadata["feature_columns"])
        received = set(request.features)
        missing = sorted(expected - received)
        extra = sorted(received - expected)
        if missing or extra:
            raise HTTPException(
                status_code=422,
                detail={"missing_features": missing, "unexpected_features": extra},
            )
        numeric_features = set(metadata["numeric_columns"])
        invalid_types = []
        for name, value in request.features.items():
            if value is None:
                continue
            if name in numeric_features:
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    invalid_types.append(name)
            elif not isinstance(value, str):
                invalid_types.append(name)
        if invalid_types:
            raise HTTPException(
                status_code=422,
                detail={"invalid_feature_types": sorted(invalid_types)},
            )
        invalid_values = []
        for name, value in request.features.items():
            if value is None:
                continue
            domain = metadata.get("feature_domains", {}).get(name)
            if not domain:
                continue
            if domain["kind"] == "numeric":
                if value < domain["minimum"] or (
                    domain["maximum"] is not None and value > domain["maximum"]
                ) or (domain["integer"] and not float(value).is_integer()):
                    invalid_values.append(name)
            elif value not in domain["allowed_values"]:
                invalid_values.append(name)
        if invalid_values:
            raise HTTPException(
                status_code=422,
                detail={"out_of_domain_features": sorted(invalid_values)},
            )
        import pandas as pd

        frame = pd.DataFrame([{name: request.features[name] for name in metadata["feature_columns"]}])
        prediction = int(model.predict(frame)[0])
        prediction_value = prediction
        probability = float(model.predict_proba(frame)[0, 1])
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        status = "success"
        return {
            "subject": request.subject,
            "model_version": model_version,
            "prediction": prediction,
            "prediction_label": "academic_failure" if prediction == 1 else "not_academic_failure",
            "academic_failure_probability": round(probability, 6),
            "target_definition": metadata["target_description"],
            "is_dropout_prediction": False,
            "latency_ms": latency_ms,
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Prediction input could not be processed: {error}") from error
    finally:
        _write_event(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "subject": request.subject,
                "model_version": model_version,
                "status": status,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "prediction": prediction_value,
            }
        )


@app.post("/predict/dropout")
def predict_dropout(request: DropoutPredictionRequest) -> dict:
    started = time.perf_counter()
    model_version = None
    status = "failed"
    predicted_class = None
    try:
        model, metadata = _load_latest_dropout()
        model_version = metadata["model_version"]
        expected = set(metadata["feature_columns"])
        received = set(request.features)
        missing = sorted(expected - received)
        extra = sorted(received - expected)
        if missing or extra:
            raise HTTPException(
                status_code=422,
                detail={"missing_features": missing, "unexpected_features": extra},
            )

        numeric_columns = set(metadata["numeric_columns"])
        invalid_types = []
        for name, value in request.features.items():
            if value is None:
                continue
            if name in numeric_columns:
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    invalid_types.append(name)
            elif not isinstance(value, str):
                invalid_types.append(name)
        if invalid_types:
            raise HTTPException(status_code=422, detail={"invalid_feature_types": sorted(invalid_types)})

        import pandas as pd

        frame = pd.DataFrame([{name: request.features[name] for name in metadata["feature_columns"]}])
        predicted_class = str(model.predict(frame)[0])
        class_probabilities = model.predict_proba(frame)[0]
        probabilities = {
            str(label): round(float(probability), 6)
            for label, probability in zip(model.classes_, class_probabilities)
        }
        dropout_probability = probabilities.get("Dropout", 0.0)
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        status = "success"
        return {
            "model_version": model_version,
            "prediction": predicted_class,
            "outcome_probabilities": probabilities,
            "dropout_probability": dropout_probability,
            "prediction_timing": metadata["prediction_timing"],
            "task_definition": "Three-class end-of-study outcome: Dropout, Enrolled, or Graduate.",
            "latency_ms": latency_ms,
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Prediction input could not be processed: {error}") from error
    finally:
        _write_event(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "task": "dropout_outcome",
                "model_version": model_version,
                "status": status,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "prediction": predicted_class,
            }
        )