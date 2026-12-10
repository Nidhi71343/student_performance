"""Train and compare leakage-conscious academic-failure classifiers."""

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
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scripts.pipeline_config import CATEGORY_VALUES, NUMERIC_RANGES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "ml" / "artifacts"
TRACKING_ROOT = PROJECT_ROOT / "ml" / "mlruns"
FORBIDDEN_FEATURES = {"G1", "G2", "G3", "average_grade", "performance_category"}


def _metrics(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)) if target.nunique() == 2 else None,
        "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
        "class_counts": {str(key): int(value) for key, value in target.value_counts().items()},
    }


def _make_pipeline(model, numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, categorical_columns),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def train_model(
    subject: str,
    input_path: Path | None = None,
    model_root: Path = MODEL_ROOT,
    tracking_root: Path = TRACKING_ROOT,
) -> dict:
    if subject not in {"mat", "por"}:
        raise ValueError("subject must be 'mat' or 'por'")
    input_path = Path(input_path or PROJECT_ROOT / "data" / "cleaned" / f"student-{subject}-cleaned.csv")
    model_root = Path(model_root).resolve()
    tracking_root = Path(tracking_root).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Cleaned training data not found: {input_path}")

    df = pd.read_csv(input_path)
    if "G3" not in df.columns:
        raise ValueError("The source needs G3 to derive the documented academic-failure target.")
    target = (df["G3"] < 10).astype(int).rename("academic_failure")
    feature_columns = [column for column in df.columns if column not in FORBIDDEN_FEATURES]
    if not feature_columns:
        raise ValueError("No eligible features remain after removing grade leakage fields.")
    features = df[feature_columns].copy()
    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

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
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }
    validation_results = {}
    for name, estimator in candidates.items():
        candidate = _make_pipeline(estimator, numeric_columns, categorical_columns)
        candidate.fit(train_x, train_y)
        validation_results[name] = _metrics(candidate, validation_x, validation_y)

    selected_name = max(candidates, key=lambda name: validation_results[name]["f1"])
    selected_estimator = candidates[selected_name]
    final_model = _make_pipeline(selected_estimator, numeric_columns, categorical_columns)
    final_model.fit(train_validation_x, train_validation_y)
    test_metrics = _metrics(final_model, test_x, test_y)

    source_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    model_version = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    version_dir = model_root / subject / model_version
    version_dir.mkdir(parents=True, exist_ok=True)
    model_path = version_dir / "model.joblib"
    joblib.dump(final_model, model_path)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    metadata = {
        "model_version": model_version,
        "subject": subject,
        "target": "academic_failure = (G3 < 10)",
        "target_description": "Final-grade academic failure indicator; not dropout risk.",
        "prediction_timing": "Intended for an intervention point; source has no dated snapshots to verify predictor availability at that time.",
        "excluded_leakage_columns": sorted(FORBIDDEN_FEATURES),
        "feature_columns": feature_columns,
        "feature_domains": {
            column: (
                {
                    "kind": "numeric",
                    "minimum": NUMERIC_RANGES[column][0],
                    "maximum": NUMERIC_RANGES[column][1],
                    "integer": True,
                }
                if column in NUMERIC_RANGES
                else {"kind": "categorical", "allowed_values": sorted(CATEGORY_VALUES[column])}
            )
            for column in feature_columns
        },
        "feature_baseline": {
            column: {
                "dtype": str(train_x[column].dtype),
                "numeric_bin_edges": (
                    np.unique(np.concatenate((
                        [float(train_x[column].min()) - 1.0],
                        train_x[column].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy(dtype=float),
                        [float(train_x[column].max()) + 1.0],
                    ))).tolist()
                    if column in numeric_columns else None
                ),
                "numeric_bin_proportions": (
                    (np.histogram(
                        train_x[column].to_numpy(dtype=float),
                        bins=np.unique(np.concatenate((
                            [float(train_x[column].min()) - 1.0],
                            train_x[column].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy(dtype=float),
                            [float(train_x[column].max()) + 1.0],
                        ))),
                    )[0] / len(train_x)).tolist()
                    if column in numeric_columns else None
                ),
                "category_proportions": {
                    str(key): float(value)
                    for key, value in train_x[column].astype("string").value_counts(
                        normalize=True, dropna=False
                    ).items()
                } if column in categorical_columns else None,
            }
            for column in feature_columns
        },
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "selected_model": selected_name,
        "selection_metric": "validation F1 for academic_failure class 1",
        "validation_metrics_by_model": validation_results,
        "test_metrics": test_metrics,
        "split_sizes": {
            "train": len(train_x),
            "validation": len(validation_x),
            "test": len(test_x),
        },
        "split_ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "random_seed": 42,
        "candidate_parameters": {
            "logistic_regression": {
                "max_iter": 2000,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "random_forest": {
                "n_estimators": 300,
                "class_weight": "balanced",
                "random_state": 42,
            },
        },
        "source_file": str(input_path.resolve()),
        "source_sha256": source_hash,
        "model_sha256": model_hash,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": __import__("sklearn").__version__,
    }
    metadata_path = version_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    latest_path = model_root / subject / "latest.json"
    try:
        metadata_pointer = str(metadata_path.relative_to(PROJECT_ROOT))
        model_pointer = str(model_path.relative_to(PROJECT_ROOT))
    except ValueError:
        metadata_pointer = str(metadata_path)
        model_pointer = str(model_path)
    latest_path.write_text(
        json.dumps(
            {
                "model_version": model_version,
                "metadata": metadata_pointer,
                "model": model_pointer,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tracking_root.mkdir(parents=True, exist_ok=True)
    tracking_database = tracking_root / "mlflow.db"
    tracking_uri = f"sqlite:///{tracking_database.resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("student-academic-failure")
    with mlflow.start_run(run_name=f"{subject}-{selected_name}-{model_version}"):
        mlflow.log_param("subject", subject)
        mlflow.log_param("target", "G3 < 10; not dropout")
        mlflow.log_param("selected_model", selected_name)
        mlflow.log_param("source_sha256", source_hash)
        mlflow.log_param("features", ",".join(feature_columns))
        mlflow.log_metrics(
            {f"validation_{name}_{metric}": value
             for name, result in validation_results.items()
             for metric, value in result.items()
             if isinstance(value, (int, float)) and value is not None}
        )
        mlflow.log_metrics(
            {f"test_{metric}": value for metric, value in test_metrics.items()
             if isinstance(value, (int, float)) and value is not None}
        )
        mlflow.log_artifact(str(metadata_path))
        mlflow.log_artifact(str(model_path))
        mlflow.sklearn.log_model(
            final_model,
            name="sklearn-model",
            registered_model_name=f"student-academic-failure-{subject}",
            input_example=train_x.head(3),
            skops_trusted_types=["numpy.dtype"],
        )

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a leakage-conscious academic-failure model.")
    parser.add_argument("--subject", choices=("mat", "por"), required=True)
    args = parser.parse_args()
    result = train_model(args.subject)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()