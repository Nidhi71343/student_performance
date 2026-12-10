"""Generate an API request example from the latest model feature schema."""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "ml" / "artifacts"
DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
EXAMPLE_DIR = PROJECT_ROOT / "api" / "examples"


def _resolve_project_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_example_payload(
    subject: str,
    model_root: Path = MODEL_ROOT,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    if subject not in {"mat", "por"}:
        raise ValueError("subject must be 'mat' or 'por'")
    pointer_path = Path(model_root) / subject / "latest.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(f"No trained model is available for {subject}.")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    metadata_path = _resolve_project_path(pointer["metadata"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    data_path = Path(data_dir) / f"student-{subject}-cleaned.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"Cleaned data not found: {data_path}")
    data = pd.read_csv(data_path)

    features = {}
    for column in metadata["feature_columns"]:
        if column not in data.columns:
            raise ValueError(f"Feature '{column}' is missing from the cleaned data.")
        series = data[column].dropna()
        if series.empty:
            raise ValueError(f"Feature '{column}' contains no non-missing values.")
        if pd.api.types.is_numeric_dtype(series):
            features[column] = float(series.median())
        else:
            features[column] = str(series.mode().iloc[0])
    return {"subject": subject, "features": features}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a JSON request example for POST /predict.")
    parser.add_argument("--subject", choices=("mat", "por"), required=True)
    parser.add_argument("--output", type=Path, help="Output JSON file; defaults to api/examples/predict_<subject>.json")
    args = parser.parse_args()
    output_path = args.output or EXAMPLE_DIR / f"predict_{args.subject}.json"
    payload = build_example_payload(args.subject)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Example request written to {output_path.resolve()}")


if __name__ == "__main__":
    main()