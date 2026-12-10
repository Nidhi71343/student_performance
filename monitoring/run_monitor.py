"""Compare an incoming batch with a model's training baseline."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "ml" / "artifacts"
REPORT_ROOT = ROOT / "monitoring" / "reports"


def _population_stability_index(
    expected_shares: list[float], edges: list[float], actual: np.ndarray
) -> float | None:
    if len(edges) < 3 or len(expected_shares) != len(edges) - 1:
        return None
    bounded_actual = np.clip(actual, edges[0], edges[-1])
    actual_bins = np.histogram(bounded_actual, bins=np.asarray(edges, dtype=float))[0].astype(float)
    expected_share = np.clip(np.asarray(expected_shares, dtype=float), 1e-6, None)
    actual_share = np.clip(actual_bins / max(actual_bins.sum(), 1), 1e-6, None)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


def monitor_batch(subject: str, input_path: Path, model_root: Path = MODEL_ROOT, report_root: Path = REPORT_ROOT) -> dict:
    if subject not in {"mat", "por"}:
        raise ValueError("subject must be 'mat' or 'por'")
    input_path = Path(input_path).resolve()
    pointer_path = Path(model_root).resolve() / subject / "latest.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(f"No trained model is available for {subject}.")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    metadata_path = Path(pointer["metadata"])
    model_path = Path(pointer["model"])
    if not metadata_path.is_absolute():
        metadata_path = Path(model_root).resolve().parents[1] / metadata_path
    if not model_path.is_absolute():
        model_path = Path(model_root).resolve().parents[1] / model_path
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    incoming = pd.read_csv(input_path)
    columns = metadata["feature_columns"]
    missing_columns = sorted(set(columns) - set(incoming.columns))
    extra_columns = sorted(
        set(incoming.columns) - set(columns) - set(metadata["excluded_leakage_columns"])
    )
    usable = incoming.reindex(columns=columns)
    feature_baseline = metadata["feature_baseline"]
    drift = {}
    for column in columns:
        baseline = feature_baseline[column]
        if baseline["numeric_bin_edges"] is not None:
            current = pd.to_numeric(usable[column], errors="coerce").dropna().to_numpy(dtype=float)
            psi = (
                _population_stability_index(
                    baseline["numeric_bin_proportions"],
                    baseline["numeric_bin_edges"],
                    current,
                )
                if len(current) else None
            )
            drift[column] = {
                "kind": "numeric_population_stability_index",
                "psi": psi,
                "status": "unavailable" if psi is None else ("review" if psi >= 0.2 else "ok"),
            }
        else:
            expected = baseline["category_proportions"] or {}
            observed = usable[column].astype("string").fillna("<MISSING>").value_counts(normalize=True).to_dict()
            observed = {str(key): float(value) for key, value in observed.items()}
            all_categories = set(expected) | set(observed)
            total_variation = 0.5 * sum(
                abs(float(expected.get(category, 0)) - float(observed.get(category, 0)))
                for category in all_categories
            )
            drift[column] = {
                "kind": "categorical_total_variation_distance",
                "distance": total_variation,
                "status": "review" if total_variation >= 0.2 else "ok",
            }

    prediction_counts = {}
    labeled_metrics = None
    if not missing_columns and not usable.empty:
        predictions = model.predict(usable)
        prediction_counts = {str(key): int(value) for key, value in pd.Series(predictions).value_counts().items()}
        if "G3" in incoming.columns:
            labels = (incoming["G3"] < 10).astype(int)
            probabilities = model.predict_proba(usable)[:, 1]
            labeled_metrics = {
                "accuracy": float(accuracy_score(labels, predictions)),
                "precision": float(precision_score(labels, predictions, zero_division=0)),
                "recall": float(recall_score(labels, predictions, zero_division=0)),
                "f1": float(f1_score(labels, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(labels, probabilities)) if labels.nunique() == 2 else None,
                "note": "Computed only because this batch included G3; not dropout performance.",
            }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "subject": subject,
        "model_version": metadata["model_version"],
        "input_file": str(input_path),
        "row_count": len(incoming),
        "duplicate_rows": int(incoming.duplicated().sum()),
        "rows_with_missing_features": int(usable.isna().any(axis=1).sum()),
        "missing_columns": missing_columns,
        "unexpected_columns": extra_columns,
        "missing_values_by_feature": {
            column: int(usable[column].isna().sum()) for column in columns
        },
        "feature_drift": drift,
        "prediction_counts": prediction_counts,
        "labeled_performance": labeled_metrics,
        "threshold_note": "Drift status 'review' is a screening flag, not an automatic retraining decision.",
    }
    report_root = Path(report_root).resolve()
    report_root.mkdir(parents=True, exist_ok=True)
    report_path = report_root / f"batch_monitor_{subject}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    report["report_file"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor input quality and drift for a trained model.")
    parser.add_argument("--subject", choices=("mat", "por"), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Incoming CSV batch")
    args = parser.parse_args()
    print(json.dumps(monitor_batch(args.subject, args.input), indent=2))


if __name__ == "__main__":
    main()