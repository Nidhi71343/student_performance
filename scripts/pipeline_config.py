"""Shared paths and schema rules for the Student Performance pipeline."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SUBJECTS = ("mat", "por")

EXPECTED_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    "absences", "G1", "G2", "G3",
]

NUMERIC_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4),
    "studytime": (1, 4), "failures": (0, 4), "famrel": (1, 5), "freetime": (1, 5),
    "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, None), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}

CATEGORY_VALUES = {
    "school": {"GP", "MS"}, "sex": {"F", "M"}, "address": {"U", "R"},
    "famsize": {"LE3", "GT3"}, "Pstatus": {"A", "T"},
    "Mjob": {"teacher", "health", "services", "at_home", "other"},
    "Fjob": {"teacher", "health", "services", "at_home", "other"},
    "reason": {"home", "reputation", "course", "other"},
    "guardian": {"mother", "father", "other"},
}
for _column in ("schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"):
    CATEGORY_VALUES[_column] = {"yes", "no"}


def validate_subject(subject: str) -> str:
    if subject not in SUBJECTS:
        raise ValueError(f"Unsupported subject '{subject}'. Choose one of: {', '.join(SUBJECTS)}.")
    return subject


def paths_for(subject: str) -> dict[str, Path]:
    validate_subject(subject)
    return {
        "raw": DATA_DIR / "raw" / f"student-{subject}.csv",
        "staging": DATA_DIR / "staging" / f"student-{subject}-staging.csv",
        "cleaned": DATA_DIR / "cleaned" / f"student-{subject}-cleaned.csv",
        "rejected": DATA_DIR / "rejected" / f"student-{subject}-rejected.csv",
        "analytical": DATA_DIR / "analytical" / f"student-{subject}-analytics.csv",
        "validation_report": DATA_DIR / "reports" / f"validation_report_{subject}.json",
        "analytics_summary": DATA_DIR / "reports" / f"analytics_summary_{subject}.json",
        "human_report": PROJECT_ROOT / "report" / f"student-performance-{subject}.md",
        "database": PROJECT_ROOT / "databases" / "student_performance.sqlite",
    }
