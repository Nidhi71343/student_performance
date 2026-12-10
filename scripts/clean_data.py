"""Validate staged records, retain valid rows, and audit rejected rows."""

import argparse
import json
from datetime import datetime, timezone

import pandas as pd
from pipeline_config import CATEGORY_VALUES, EXPECTED_COLUMNS, NUMERIC_RANGES, paths_for, validate_subject


def clean_data(subject: str = "mat") -> dict:
    subject = validate_subject(subject)
    paths = paths_for(subject)
    if not paths["staging"].exists():
        raise FileNotFoundError(f"Staging file was not found: {paths['staging']}. Run stage_data first.")
    df = pd.read_csv(paths["staging"])
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError("Schema check failed: staging columns do not match the documented UCI schema.")
    failures: dict[str, pd.Series] = {
        "required_fields_not_missing": df[EXPECTED_COLUMNS].isna().any(axis=1),
        "duplicate_record_detected": df.duplicated(keep="first"),
    }
    for column, (minimum, maximum) in NUMERIC_RANGES.items():
        # Every numeric field in the documented UCI schema is an integer-coded value.
        invalid = df[column].isna() | (df[column] < minimum) | (df[column] % 1 != 0)
        if maximum is not None:
            invalid |= df[column] > maximum
        failures[f"{column}_within_domain"] = invalid
    for column, allowed in CATEGORY_VALUES.items():
        failures[f"{column}_allowed_value"] = df[column].isna() | ~df[column].isin(allowed)
    rejection_mask = pd.DataFrame(failures).any(axis=1)
    rejected = df.loc[rejection_mask].copy()
    rejected.insert(0, "source_row_number", rejected.index + 2)
    failed_rules = pd.DataFrame(failures).loc[rejection_mask]
    rejected["validation_rule_failed"] = [
        "; ".join(rule for rule, failed in row.items() if failed)
        for _, row in failed_rules.iterrows()
    ]
    rejected["rejection_reason"] = "One or more schema/domain checks failed"
    valid = df.loc[~rejection_mask].copy()
    for key in ("cleaned", "rejected", "validation_report"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    valid.to_csv(paths["cleaned"], index=False)
    rejected.to_csv(paths["rejected"], index=False)
    report = {
        "validation_timestamp": datetime.now(timezone.utc).isoformat(), "subject": subject,
        "input_row_count": len(df), "valid_row_count": len(valid), "rejected_row_count": len(rejected),
        "rule_failure_counts": {rule: int(mask.sum()) for rule, mask in failures.items()},
        "overall_validation_status": "PASSED" if not rejection_mask.any() else "COMPLETED_WITH_REJECTIONS",
    }
    paths["validation_report"].write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=("mat", "por"), default="mat")
    print(clean_data(parser.parse_args().subject))
