"""Create analysis-ready measures from cleaned student performance records."""

import argparse
import json
from datetime import datetime, timezone

import pandas as pd
from pipeline_config import paths_for, validate_subject


def create_analytics(subject: str = "mat") -> dict:
    subject = validate_subject(subject)
    paths = paths_for(subject)
    if not paths["cleaned"].exists():
        raise FileNotFoundError(f"Cleaned file was not found: {paths['cleaned']}. Run clean_data first.")
    df = pd.read_csv(paths["cleaned"])
    df["average_grade"] = (df["G1"] + df["G2"] + df["G3"]) / 3
    df["performance_category"] = pd.cut(df["G3"], [-1, 9, 13, 16, 20], labels=["Low", "Average", "Good", "Excellent"])
    df["absence_category"] = pd.cut(df["absences"], [-1, 5, 10, 20, float("inf")], labels=["Low", "Moderate", "High", "Very High"])
    paths["analytical"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths["analytical"], index=False)
    return {"subject": subject, "analytical_rows": len(df), "analytical_file": str(paths["analytical"]), "status": "SUCCESS"}


def generate_analytics_reports(subject: str = "mat") -> dict:
    subject = validate_subject(subject)
    paths = paths_for(subject)
    if not paths["analytical"].exists():
        raise FileNotFoundError(f"Analytical file was not found: {paths['analytical']}")
    df = pd.read_csv(paths["analytical"])
    summary = {
        "subject": subject,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(df),
        "average_grade": round(float(df["average_grade"].mean()), 3),
        "average_final_grade": round(float(df["G3"].mean()), 3),
        "average_absences": round(float(df["absences"].mean()), 3),
        "performance_category_counts": df["performance_category"].value_counts(sort=False).astype(int).to_dict(),
        "absence_category_counts": df["absence_category"].value_counts(sort=False).astype(int).to_dict(),
    }
    paths["analytics_summary"].parent.mkdir(parents=True, exist_ok=True)
    paths["analytics_summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_lines = [
        f"# Student Performance Report: {subject}",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "## Overview",
        "",
        f"- Students: {summary['row_count']}",
        f"- Average grade across periods: {summary['average_grade']}",
        f"- Average final grade: {summary['average_final_grade']}",
        f"- Average absences: {summary['average_absences']}",
        "",
        "## Performance Categories",
        "",
        "| Category | Students |",
        "| --- | ---: |",
    ]
    report_lines.extend(
        f"| {category} | {count} |"
        for category, count in summary["performance_category_counts"].items()
    )
    report_lines.extend(["", "## Absence Categories", "", "| Category | Students |", "| --- | ---: |"])
    report_lines.extend(
        f"| {category} | {count} |"
        for category, count in summary["absence_category_counts"].items()
    )
    paths["human_report"].parent.mkdir(parents=True, exist_ok=True)
    paths["human_report"].write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "subject": subject,
        "analytical_rows": len(df),
        "summary_file": str(paths["analytics_summary"]),
        "human_report": str(paths["human_report"]),
        "status": "SUCCESS",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=("mat", "por"), default="mat")
    subject = parser.parse_args().subject
    print(create_analytics(subject))
    print(generate_analytics_reports(subject))
