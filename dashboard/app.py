"""Streamlit dashboard for Student Performance Analytics."""

import sqlite3
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# 1. DATABASE LOCATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "databases" / "student_performance.sqlite"


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# 3. TITLE
# ============================================================

st.title("🎓 Student Performance Analytics Dashboard")
st.caption("Academic performance analysis using student-level data")


# ============================================================
# 4. CHECK DATABASE
# ============================================================

if not DATABASE.exists():
    st.error(
        "Database not found. "
        "Please run the pipeline first:\n\n"
        "`python scripts/run_pipeline.py --subject mat`"
    )
    st.stop()


# ============================================================
# 5. SUBJECT SELECTION
# ============================================================

subject = st.selectbox(
    "Select Subject",
    ["mat", "por"],
    format_func=lambda item: (
        "Mathematics" if item == "mat" else "Portuguese"
    )
)


# ============================================================
# 6. LOAD DATA FROM SQLITE
# ============================================================

table = f"student_performance_{subject}"

try:
    with sqlite3.connect(DATABASE) as connection:
        data = pd.read_sql_query(
            f"SELECT * FROM {table}",
            connection
        )

except Exception:
    st.error(
        f"No {subject} output table was found in the database. "
        f"Run the pipeline for this subject first."
    )
    st.stop()


# ============================================================
# 7. CHECK WHETHER DATA IS AVAILABLE
# ============================================================

if data.empty:
    st.warning("The selected table contains no student records.")
    st.stop()


# ============================================================
# 8. CREATE REQUIRED CATEGORIES IF NOT PRESENT
# ============================================================

# Performance category
if "performance_category" not in data.columns:
    data["performance_category"] = pd.cut(
        data["G3"],
        bins=[-float("inf"), 10, 14, 17, float("inf")],
        labels=["Low", "Average", "Good", "Excellent"],
        right=False
    )


# Absence category
if "absence_category" not in data.columns:
    data["absence_category"] = pd.cut(
        data["absences"],
        bins=[-float("inf"), 5, 10, 20, float("inf")],
        labels=["Low", "Moderate", "High", "Very High"],
        right=False
    )


# ============================================================
# 9. SIDEBAR FILTERS
# ============================================================

st.sidebar.header("Dashboard Filters")


# Performance filter
performance_options = ["All"] + sorted(
    data["performance_category"].dropna().astype(str).unique().tolist()
)

selected_performance = st.sidebar.selectbox(
    "Performance Category",
    performance_options
)


# Gender filter
if "sex" in data.columns:
    gender_options = ["All"] + sorted(
        data["sex"].dropna().astype(str).unique().tolist()
    )

    selected_gender = st.sidebar.selectbox(
        "Gender",
        gender_options
    )
else:
    selected_gender = "All"


# Study time filter
if "studytime" in data.columns:
    studytime_options = ["All"] + sorted(
        data["studytime"].dropna().unique().tolist()
    )

    selected_studytime = st.sidebar.selectbox(
        "Study Time",
        studytime_options
    )
else:
    selected_studytime = "All"


# ============================================================
# 10. APPLY FILTERS
# ============================================================

filtered_data = data.copy()


if selected_performance != "All":
    filtered_data = filtered_data[
        filtered_data["performance_category"].astype(str)
        == selected_performance
    ]


if selected_gender != "All" and "sex" in filtered_data.columns:
    filtered_data = filtered_data[
        filtered_data["sex"].astype(str)
        == selected_gender
    ]


if selected_studytime != "All" and "studytime" in filtered_data.columns:
    filtered_data = filtered_data[
        filtered_data["studytime"]
        == selected_studytime
    ]


# ============================================================
# 11. KPI CALCULATIONS
# ============================================================

total_students = len(filtered_data)

average_final_grade = (
    filtered_data["G3"].mean()
    if not filtered_data.empty
    else 0
)

average_absences = (
    filtered_data["absences"].mean()
    if not filtered_data.empty
    else 0
)

# Academic at-risk definition:
# Final grade below 10
at_risk_students = (
    (filtered_data["G3"] < 10).sum()
    if not filtered_data.empty
    else 0
)


# ============================================================
# 12. KPI CARDS
# ============================================================

st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "👨‍🎓 Total Students",
    total_students
)

col2.metric(
    "📊 Average Final Grade",
    f"{average_final_grade:.2f}"
)

col3.metric(
    "📅 Average Absences",
    f"{average_absences:.2f}"
)

col4.metric(
    "⚠️ Academically At-Risk",
    at_risk_students
)


st.divider()


# ============================================================
# 13. PERFORMANCE DISTRIBUTION
# ============================================================

st.subheader("Performance Distribution")

performance_counts = (
    filtered_data["performance_category"]
    .value_counts()
    .reindex(
        ["Low", "Average", "Good", "Excellent"],
        fill_value=0
    )
)

st.bar_chart(performance_counts)


# ============================================================
# 14. G1 → G2 → G3 PERFORMANCE PROGRESSION
# ============================================================

st.subheader("Grade Progression: G1 → G2 → G3")

if not filtered_data.empty:

    grade_progression = pd.DataFrame(
        {
            "Grade": [
                "G1 - First Period",
                "G2 - Second Period",
                "G3 - Final Grade"
            ],
            "Average Grade": [
                filtered_data["G1"].mean(),
                filtered_data["G2"].mean(),
                filtered_data["G3"].mean()
            ]
        }
    )

    st.line_chart(
        grade_progression.set_index("Grade")
    )

else:
    st.info("No data available for the selected filters.")


# ============================================================
# 15. TWO-COLUMN ANALYTICAL SECTION
# ============================================================

left_column, right_column = st.columns(2)


# ------------------------------------------------------------
# 15A. STUDY TIME VS FINAL GRADE
# ------------------------------------------------------------

with left_column:

    st.subheader("Study Time vs Final Grade")

    if "studytime" in filtered_data.columns:

        studytime_data = (
            filtered_data
            .groupby("studytime", observed=False)["G3"]
            .mean()
            .reset_index()
        )

        studytime_data["Study Time"] = (
            studytime_data["studytime"]
            .map(
                {
                    1: "< 2 hours",
                    2: "2–5 hours",
                    3: "5–10 hours",
                    4: "> 10 hours"
                }
            )
            .fillna(
                studytime_data["studytime"].astype(str)
            )
        )

        studytime_data = studytime_data.set_index("Study Time")

        st.bar_chart(
            studytime_data["G3"]
            .rename("Average Final Grade")
        )

    else:
        st.info("Study time data is not available.")


# ------------------------------------------------------------
# 15B. FAILURES VS FINAL GRADE
# ------------------------------------------------------------

with right_column:

    st.subheader("Previous Failures vs Final Grade")

    if "failures" in filtered_data.columns:

        failure_data = (
            filtered_data
            .groupby("failures", observed=False)["G3"]
            .mean()
            .reset_index()
        )

        failure_data["Failures"] = (
            failure_data["failures"]
            .astype(int)
            .astype(str)
        )

        failure_data = failure_data.set_index("Failures")

        st.bar_chart(
            failure_data["G3"]
            .rename("Average Final Grade")
        )

    else:
        st.info("Failure data is not available.")


# ============================================================
# 16. ABSENCES VS FINAL GRADE
# ============================================================

st.subheader("Absences vs Final Grade")

if not filtered_data.empty:

    scatter_data = filtered_data[
        ["absences", "G3"]
    ].copy()

    st.scatter_chart(
        scatter_data,
        x="absences",
        y="G3"
    )

else:
    st.info("No data available for the selected filters.")


# ============================================================
# 17. STUDENT DETAILS
# ============================================================

st.subheader("Student Details")

# Show only useful columns instead of all 36 columns
preferred_columns = [
    "school",
    "sex",
    "age",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "G3",
    "average_grade",
    "performance_category",
    "absence_category"
]

available_columns = [
    column
    for column in preferred_columns
    if column in filtered_data.columns
]

display_data = filtered_data[available_columns].copy()

st.dataframe(
    display_data,
    width="stretch",
    height=350
)


st.subheader("Subject Comparison and Pass/Fail Distribution")
comparison_rows = []
with sqlite3.connect(DATABASE) as connection:
    for code, label in (("mat", "Mathematics"), ("por", "Portuguese")):
        table_name = f"student_performance_{code}"
        try:
            row = connection.execute(
                f"SELECT COUNT(*), AVG(G3), SUM(CASE WHEN G3 >= 10 THEN 1 ELSE 0 END), "
                f"SUM(CASE WHEN G3 < 10 THEN 1 ELSE 0 END) FROM {table_name}"
            ).fetchone()
        except sqlite3.OperationalError:
            continue
        if row and row[0]:
            comparison_rows.append(
                {
                    "Subject": label,
                    "Students": int(row[0]),
                    "Average Final Grade": float(row[1]),
                    "Pass (G3 >= 10)": int(row[2] or 0),
                    "Below Threshold (G3 < 10)": int(row[3] or 0),
                }
            )

if comparison_rows:
    comparison = pd.DataFrame(comparison_rows).set_index("Subject")
    st.bar_chart(comparison[["Pass (G3 >= 10)", "Below Threshold (G3 < 10)"]])
    st.dataframe(comparison, width="stretch")
else:
    st.info("No subject tables are available for comparison. Run the data pipeline first.")


st.subheader("Dropout Outcome Risk Estimate")
dropout_pointer = ROOT / "ml" / "dropout_artifacts" / "latest.json"
if not dropout_pointer.is_file():
    st.info("Train the separate dropout outcome model to enable this estimate.")
else:
    try:
        dropout_pointer_data = json.loads(dropout_pointer.read_text(encoding="utf-8"))
        dropout_metadata_path = Path(dropout_pointer_data["metadata"])
        if not dropout_metadata_path.is_absolute():
            dropout_metadata_path = ROOT / dropout_metadata_path
        dropout_metadata = json.loads(dropout_metadata_path.read_text(encoding="utf-8"))
        dropout_source = ROOT / "data" / "dropout" / "source" / "data.csv"
        dropout_data = pd.read_csv(dropout_source, sep=";", encoding="utf-8-sig")
        dropout_features = {}
        categorical_features = set(dropout_metadata["categorical_columns"])
        for feature in dropout_metadata["feature_columns"]:
            values = pd.to_numeric(dropout_data[feature], errors="coerce").dropna()
            if feature in categorical_features:
                dropout_features[feature] = str(int(values.mode().iloc[0]))
            else:
                dropout_features[feature] = float(values.median())

        st.caption(
            "Three-class outcome model (Dropout, Enrolled, Graduate), using first-semester "
            "information. Example values below are dataset medians/modes, not a specific student."
        )
        dropout_payload = st.text_area(
            "Dropout model input (JSON)",
            value=json.dumps({"features": dropout_features}, indent=2),
            height=280,
            key="dropout_prediction_payload",
        )
        if st.button("Estimate dropout outcome", key="estimate_dropout_outcome"):
            api_url = os.environ.get("STUDENT_PREDICTION_API_URL", "http://127.0.0.1:8001")
            request_data = json.dumps(json.loads(dropout_payload)).encode("utf-8")
            prediction_request = urllib.request.Request(
                f"{api_url.rstrip('/')}/predict/dropout",
                data=request_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(prediction_request, timeout=10) as response:
                prediction_result = json.loads(response.read().decode("utf-8"))
            metric_column, outcome_column = st.columns(2)
            metric_column.metric("Dropout probability", f"{prediction_result['dropout_probability']:.1%}")
            outcome_column.metric("Most likely outcome", prediction_result["prediction"])
            st.caption(
                f"Dropout {prediction_result['outcome_probabilities']['Dropout']:.1%} | "
                f"Enrolled {prediction_result['outcome_probabilities']['Enrolled']:.1%} | "
                f"Graduate {prediction_result['outcome_probabilities']['Graduate']:.1%} | "
                f"Model {prediction_result['model_version']}"
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, urllib.error.URLError, TimeoutError) as error:
        st.warning(f"Dropout estimate unavailable: {error}")


st.divider()
st.caption("Student Performance Analytics | Data Engineering and MLOps Project")