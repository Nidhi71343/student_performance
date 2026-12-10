"""Train a three-class dropout-outcome model from the acquired Janzadeh dataset."""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "dropout" / "source" / "data.csv"
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "ml" / "dropout_artifacts"
DEFAULT_TRACKING_ROOT = PROJECT_ROOT / "ml" / "mlruns"
TARGET_COLUMN = "Target"
TARGET_CLASSES = ("Dropout", "Enrolled", "Graduate")
EXCLUDED_FEATURES = {TARGET_COLUMN}
SEMESTER_TWO_PREFIX = "Curricular units 2nd sem "
CATEGORICAL_COLUMNS = {
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance    ",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
}


def _make_pipeline(estimator, numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformer = ColumnTransformer(
        [
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, categorical_columns),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", transformer), ("classifier", estimator)])


def _metrics(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict:
    predictions = model.predict(features)
    report = classification_report(
        target,
        predictions,
        labels=list(TARGET_CLASSES),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "macro_precision": float(precision_score(target, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(target, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(target, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(target, predictions, labels=list(TARGET_CLASSES)).tolist(),
        "classification_report": report,
        "class_counts": {str(label): int((target == label).sum()) for label in TARGET_CLASSES},
    }


def train_dropout_model(
    input_path: Path = DEFAULT_INPUT,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    tracking_root: Path = DEFAULT_TRACKING_ROOT,
) -> dict:
    input_path = Path(input_path).expanduser().resolve()
    artifact_root = Path(artifact_root).expanduser().resolve()
    tracking_root = Path(tracking_root).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Dropout dataset was not found: {input_path}")

    frame = pd.read_csv(input_path, sep=";", encoding="utf-8-sig")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET_COLUMN}'.")
    unexpected_targets = sorted(set(frame[TARGET_COLUMN].dropna()) - set(TARGET_CLASSES))
    if unexpected_targets:
        raise ValueError(f"Unsupported target values: {unexpected_targets}")
    missing_target_rows = int(frame[TARGET_COLUMN].isna().sum())
    frame = frame.dropna(subset=[TARGET_COLUMN]).drop_duplicates().copy()
    if set(frame[TARGET_COLUMN].unique()) != set(TARGET_CLASSES):
        raise ValueError(f"All target classes must be present: {', '.join(TARGET_CLASSES)}")

    excluded = set(EXCLUDED_FEATURES)
    excluded.update(
        column for column in frame.columns if column.startswith(SEMESTER_TWO_PREFIX)
    )
    feature_columns = [column for column in frame.columns if column not in excluded]
    if not feature_columns:
        raise ValueError("No eligible model features remain after leakage exclusions.")

    features = frame[feature_columns].copy()
    for column in features.columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    categorical_columns = [column for column in feature_columns if column in CATEGORICAL_COLUMNS]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    for column in categorical_columns:
        features[column] = features[column].astype("Int64").astype("string")

    target = frame[TARGET_COLUMN].astype(str)
    train_validation_x, test_x, train_validation_y, test_y = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    train_x, validation_x, train_y, validation_y = train_test_split(
        train_validation_x,
        train_validation_y,
        test_size=0.25,
        random_state=42,
        stratify=train_validation_y,
    )

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }
    validation_metrics = {}
    for name, estimator in candidates.items():
        candidate = _make_pipeline(estimator, numeric_columns, categorical_columns)
        candidate.fit(train_x, train_y)
        validation_metrics[name] = _metrics(candidate, validation_x, validation_y)

    selected_name = max(candidates, key=lambda name: validation_metrics[name]["macro_f1"])
    selected_model = _make_pipeline(candidates[selected_name], numeric_columns, categorical_columns)
    selected_model.fit(train_validation_x, train_validation_y)
    test_metrics = _metrics(selected_model, test_x, test_y)

    model_version = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    version_dir = artifact_root / model_version
    version_dir.mkdir(parents=True, exist_ok=True)
    model_path = version_dir / "model.joblib"
    joblib.dump(selected_model, model_path)
    metadata = {
        "model_version": model_version,
        "task": "three_class_dropout_outcome_prediction",
        "target_column": TARGET_COLUMN,
        "target_classes": list(TARGET_CLASSES),
        "dropout_probability_class": "Dropout",
        "prediction_timing": "After first-semester results; all second-semester fields excluded.",
        "feature_columns": feature_columns,
        "excluded_columns": sorted(excluded),
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "selected_model": selected_name,
        "selection_metric": "validation macro F1",
        "validation_metrics_by_model": validation_metrics,
        "test_metrics": test_metrics,
        "split_ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "random_seed": 42,
        "row_counts": {
            "input": int(len(pd.read_csv(input_path, sep=";", encoding="utf-8-sig"))),
            "dropped_missing_target": missing_target_rows,
            "dropped_duplicates": int(pd.read_csv(input_path, sep=";", encoding="utf-8-sig").duplicated().sum()),
            "used": int(len(frame)),
        },
        "class_counts": {label: int((target == label).sum()) for label in TARGET_CLASSES},
        "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
    }
    metadata_path = version_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    latest_pointer = artifact_root / "latest.json"
    try:
        model_reference = str(model_path.relative_to(PROJECT_ROOT))
        metadata_reference = str(metadata_path.relative_to(PROJECT_ROOT))
    except ValueError:
        model_reference = str(model_path)
        metadata_reference = str(metadata_path)
    latest_pointer.write_text(
        json.dumps(
            {"model_version": model_version, "model": model_reference, "metadata": metadata_reference},
            indent=2,
        ),
        encoding="utf-8",
    )

    tracking_root.mkdir(parents=True, exist_ok=True)
    tracking_database = tracking_root / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_database.resolve().as_posix()}")
    mlflow.set_experiment("student-dropout-outcome")
    with mlflow.start_run(run_name=f"dropout-{selected_name}-{model_version}"):
        mlflow.log_param("target", "Target: Dropout, Enrolled, Graduate")
        mlflow.log_param("prediction_timing", metadata["prediction_timing"])
        mlflow.log_param("selected_model", selected_name)
        mlflow.log_param("source_sha256", metadata["source_sha256"])
        mlflow.log_param("excluded_columns", ",".join(sorted(excluded)))
        mlflow.log_metrics(
            {
                f"validation_{model}_{metric}": value
                for model, result in validation_metrics.items()
                for metric, value in result.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_metrics(
            {
                f"test_{metric}": value
                for metric, value in test_metrics.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_artifact(str(metadata_path))
        mlflow.log_artifact(str(model_path))
        mlflow.sklearn.log_model(
            selected_model,
            name="dropout-outcome-model",
            registered_model_name="student-dropout-outcome",
            input_example=train_x.head(3),
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a three-class dropout outcome model using first-semester features."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    result = train_dropout_model(input_path=args.input)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()