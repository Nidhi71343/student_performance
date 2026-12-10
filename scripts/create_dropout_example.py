"""Generate an illustrative dropout API payload from the trained feature schema."""

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILE = PROJECT_ROOT / "data" / "dropout" / "source" / "data.csv"
ARTIFACT_ROOT = PROJECT_ROOT / "ml" / "dropout_artifacts"
OUTPUT_FILE = PROJECT_ROOT / "api" / "examples" / "predict_dropout.json"


def build_example() -> dict:
    pointer_path = ARTIFACT_ROOT / "latest.json"
    if not pointer_path.is_file():
        raise FileNotFoundError("Train the dropout outcome model before creating an example request.")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    metadata_path = Path(pointer["metadata"])
    if not metadata_path.is_absolute():
        metadata_path = PROJECT_ROOT / metadata_path
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not SOURCE_FILE.is_file():
        raise FileNotFoundError(f"Dropout dataset is missing: {SOURCE_FILE}")
    data = pd.read_csv(SOURCE_FILE, sep=";", encoding="utf-8-sig")
    features = {}
    categorical_columns = set(metadata["categorical_columns"])
    for column in metadata["feature_columns"]:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"Feature '{column}' has no usable values in the source data.")
        if column in categorical_columns:
            features[column] = str(int(values.mode().iloc[0]))
        else:
            features[column] = float(values.median())
    return {"features": features}


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(build_example(), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Illustrative dropout request written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()