# Data dictionary

The source is the UCI Student Performance dataset ([dataset page](https://archive.ics.uci.edu/dataset/320/student+performance), DOI 10.24432/C5TG7T, CC BY 4.0). `mat` means mathematics and `por` means Portuguese; both use the same schema. The pipeline preserves source fields and adds three analytical fields.

The source has no stable student ID, attendance percentage, assignment records, semester identifier, department, or dropout label. `absences` is a count, not an attendance rate. This source supports descriptive grade analysis but not defensible dropout-risk prediction by itself.

## Separate Dropout Outcome Dataset

The project also uses the UCI [Predict Students' Dropout and Academic Success dataset](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), DOI 10.24432/C5MC89, licensed CC BY 4.0. The source file is `data/dropout/source/data.csv` and contains 4,424 student records and 37 columns. Its `Target` field contains `Dropout`, `Enrolled`, and `Graduate`.

This dataset is separate from the 33-column UCI Mathematics/Portuguese datasets and is not processed by their fixed-schema ETL. The dropout model predicts after first-semester results: it uses enrollment, demographic, social-economic, and first-semester curricular-unit fields, and excludes `Target` plus all six `Curricular units 2nd sem ...` columns. The API returns the three class probabilities; `dropout_probability` is specifically the probability assigned to the `Dropout` class.

The dashboard's prefilled request uses aggregate medians/modes from the dataset and is illustrative only. It is not an identified student's record or an individual risk assessment. Use consented, authorized, correctly timed student inputs for individual scoring, and treat the output as decision support rather than an automatic intervention decision.

| Fields | Meaning and allowed values |
|---|---|
| `school` | School: `GP` or `MS`. |
| `sex`, `age` | Student sex: `F`/`M`; age: 15–22 years. |
| `address`, `famsize`, `Pstatus` | Urban/rural: `U`/`R`; family size: `LE3`/`GT3`; parent cohabitation: `A`/`T`. |
| `Medu`, `Fedu` | Mother/father education, 0–4. |
| `Mjob`, `Fjob` | Parent job: `teacher`, `health`, `services`, `at_home`, or `other`. |
| `reason`, `guardian` | School choice: `home`, `reputation`, `course`, `other`; guardian: `mother`, `father`, `other`. |
| `traveltime`, `studytime` | Travel and weekly study-time ordinal bands, 1–4. |
| `failures` | Prior class failures, 0–4 (4 represents four or more). |
| `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic` | Binary survey responses: `yes` or `no`. |
| `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` | Ordinal survey scales, 1–5. |
| `absences` | Number of school absences, integer ≥ 0. |
| `G1`, `G2`, `G3` | First, second, and final period grades, each 0–20. |
| `average_grade` | Derived mean of `G1`, `G2`, and `G3`. |
| `performance_category` | Derived from `G3`: Low 0–9, Average 10–13, Good 14–16, Excellent 17–20. |
| `absence_category` | Derived from absences: Low 0–5, Moderate 6–10, High 11–20, Very High 21+. |

`source_row_number`, `validation_rule_failed`, and `rejection_reason` are audit fields present only in rejected-data outputs.
