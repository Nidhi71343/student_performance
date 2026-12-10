# Student Performance and Dropout-Risk Prediction System

## Project Report

**Course:** Data Engineering and MLOps  
**Project stage:** Part 1 pipeline plus separate academic-failure and dropout-outcome extensions  
**Datasets:** UCI Student Performance (Mathematics and Portuguese); UCI Predict Students' Dropout and Academic Success  
**Database:** SQLite  
**Dashboard:** Streamlit

---

## 1. Executive Summary

This project implements a repeatable data engineering workflow for the UCI Student Performance dataset. It processes the Mathematics and Portuguese subject files through source ingestion, staging, validation, cleaning, feature engineering, SQLite loading, and analytics generation. The Streamlit dashboard reads the resulting database tables and supports interactive exploration of academic results.

The project also includes an independent generic CSV cleaner for tabular files. A separate ingestion utility accepts CSV, XLSX, and XLSM sources, preserves a content-addressed copy, and records ingestion metadata. Dataset-specific transformation remains in the student pipeline because validation rules must reflect the meaning and allowed values of a particular source.

The project includes two separate Part 2 models: an academic-failure model trained on the Mathematics/Portuguese grade data, and a three-class dropout-outcome model trained on the UCI dataset with an observed `Target` label. The dropout model predicts `Dropout`, `Enrolled`, and `Graduate`; it is not a binary dropout/non-dropout classifier. Scheduled monitoring and Docker image validation remain future work; Docker was unavailable in the development environment.

## 2. Problem Context and Objectives

Academic information often arrives in files with inconsistent structures and quality. Before analysts can build useful summaries, the data must be copied safely, validated, cleaned, documented, and stored in a repeatable way. The assignment asks for a unified pipeline, data quality controls, an analytical data store, dashboard views, execution evidence, and a later MLOps extension.

The implemented objectives are:

- Preserve source files and record extraction metadata.
- Validate the known UCI student schema and value domains.
- Separate valid rows from rejected rows while retaining reasons.
- Create derived grade and absence categories without changing source facts.
- Load processed rows into a queryable database.
- Provide summary reports and a dashboard for users.
- Test core pipeline, ingestion, and validation behavior.
- Train and compare academic-failure models, register artifacts with MLflow, expose an optional API, and generate explicit batch-monitoring reports.

The work deliberately avoids fabricating unsupported fields. It does not create attendance percentages, assignment completion rates, semester labels, departments, or student identifiers that are absent from the source.

## 3. Dataset and Provenance

The grade-analysis dataset is the UCI Machine Learning Repository Student Performance dataset, DOI 10.24432/C5TG7T. The official repository provides Mathematics (`student-mat.csv`) and Portuguese (`student-por.csv`) files as a ZIP archive. The repository describes student grades, demographic, social, and school-related attributes collected from reports and questionnaires for two Portuguese schools. This dataset is licensed under Creative Commons Attribution 4.0 International; users should retain appropriate attribution when redistributing source or derived data.

Source page: https://archive.ics.uci.edu/dataset/320/student+performance  
DOI: https://doi.org/10.24432/C5TG7T  
Citation: Cortez, P. (2008). Student Performance. UCI Machine Learning Repository.

The grade source has 33 fields in the project files, including school and family characteristics, study time, past failures, absences, and grades `G1`, `G2`, and `G3`. The Mathematics file has 395 rows and the Portuguese file has 649 rows in the validated project run. The source documentation identifies `G3` as the final period grade and notes its strong relationship with `G1` and `G2`.

Important limitations are:

- `absences` is a count, not the number of sessions attended or an attendance percentage.
- There is no dropout or enrollment-status outcome label.
- There are no assignment records, LMS activity records, department values, or semester identifiers.
- There is no stable student ID. A CSV row number is not a person identifier and cannot safely link the two subject files.
- These limitations prevent actual dropout-risk, attendance-rate, assignment-completion, and cross-semester analyses using this source alone.

The separate [UCI Predict Students' Dropout and Academic Success dataset](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), DOI 10.24432/C5MC89 and CC BY 4.0, supplies the dropout outcome model. It contains 4,424 rows and a `Target` with `Dropout`, `Enrolled`, and `Graduate`; it remains a separate source and workflow.

## 4. System Architecture

The implemented data flow is:

```text
UCI source files
      |
      v
Ingestion and immutable raw snapshot
      |
      v
Staging schema/type check
      |
      v
Validation and cleaning -----> Rejected rows and validation report
      |
      v
Feature engineering
      |
      +----> Analytical CSV and summary reports
      |
      v
SQLite analytical tables
      |
      v
Streamlit dashboard
```

The local orchestrator is `scripts/run_pipeline.py`. It performs ingestion, staging, validation/cleaning, feature engineering, database loading, and analytics generation in order. Each stage is recorded in the run log. Errors stop subsequent stages and are recorded with traceback details. It can be rerun from the command line, but it does not run on a schedule. No Airflow service or DAG is configured in the current Windows environment.

The diagram in `ARCHITECTURE.md` shows the implemented Part 1 and local Part 2 paths. Scheduled orchestration and continuous monitoring are not implemented and must not be presented as operational.

## 5. Ingestion Design

`scripts/ingest_data.py` accepts CSV, XLSX, and XLSM inputs. It records source label, input path, format, UTC extraction timestamp, status, row and column counts, column names, SHA-256 checksum, raw snapshot path, and any exception. Each ingestion attempt writes a JSON audit record, including failures.

The raw copy filename is derived from the source name and content checksum. Repeating ingestion of unchanged content reuses the existing snapshot instead of creating another data copy. If the source content changes, a new hash produces a distinct raw snapshot. This preserves the original bytes and provides basic provenance. The implementation does not connect directly to ERP or LMS databases; a future adapter can fetch data and hand a file or table extract into the same raw-ingestion contract.

The student-specific pipeline ingests the already acquired UCI files and then uses the preserved CSV snapshot as the input to staging. It never asks users to manually edit the final analytical dataset.

## 6. ETL and Data Quality

### 6.1 Staging

The staging layer verifies that the source has the expected 33-column UCI schema and that configured numeric columns can be interpreted as numeric values. It writes a normalized comma-delimited copy for consistent downstream processing. The raw snapshot remains unchanged.

### 6.2 Validation and Cleaning

The validation layer checks required values, duplicate rows, numeric domains, integer-coded fields, categorical codes, grade ranges, and nonnegative absence counts. Invalid rows are written separately with source row number, failed rules, and a rejection reason. The validation report contains input, valid, rejected, and per-rule failure counts.

The validator reports problems rather than silently changing subject-specific values. It does not impute missing UCI data, and the observed source files contain no missing values in the validated runs. This is important because arbitrary fill values could misrepresent student records.

### 6.3 Feature Engineering and Analytics

The analytical output preserves source attributes and adds:

- `average_grade`: arithmetic mean of `G1`, `G2`, and `G3`.
- `performance_category`: a descriptive category derived from `G3`.
- `absence_category`: a descriptive group derived from the absence count.

The analytics step also writes machine-readable JSON metrics and a subject-specific Markdown report. These include record count, mean grades, mean absences, performance-category counts, and absence-category counts. Student-, subject-, and semester-level aggregation is only partially possible: the files are subject-specific, so subject comparison can be made at report/dashboard level, but the lack of student IDs and semester identifiers prevents safe student identity matching or semester aggregation. The dashboard compares independent subject populations and does not claim paired students.

## 7. Database Design

The current database is SQLite because it is lightweight, open-source, requires no external server, and is already used by the dashboard. It contains two subject-specific analytical tables: `student_performance_mat` and `student_performance_por`. Each table contains the original fields plus the three derived analytics fields. The loader recreates each subject table from the current analytical dataset and adds indexes for `G3`, `absences`, and `performance_category`.

This is a denormalized analytical mart design, not a normalized transactional schema or a PostgreSQL warehouse. It is appropriate for the current small, static public dataset and local demonstration. `databases/schema.sql` documents the table shape and indexes. `databases/sample_queries.sql` gives examples for category distributions, subject comparison, and a below-grade-threshold list. The below-threshold query is a descriptive rule and not a prediction.

SQLite does not require credentials. If a server database is introduced, secrets must be supplied through environment variables or a secret manager and must not be committed to source control. PostgreSQL migration is a future improvement if deployment scale, concurrency, or instructor requirements justify it.

## 8. Dashboard and User Views

The Streamlit dashboard reads the subject tables from SQLite and includes a Mathematics/Portuguese selector. Users can filter by performance category, gender, and study time. Current views and indicators include:

1. Total students.
2. Average final grade.
3. Average absence count.
4. Students below the descriptive grade threshold (`G3 < 10`).
5. Performance category distribution.
6. Average grade progression across `G1`, `G2`, and `G3`.
7. Study time versus average final grade.
8. Previous failures versus average final grade.
9. Absences versus final grade.
10. Filtered student-level profile table.
11. Cross-subject pass and below-threshold counts from SQLite.

These views exceed the assignment minimum of five views or indicators, while remaining limited to actual source fields. There is no attendance-versus-marks rate chart because no attendance denominator exists. There are no department- or semester-wise charts because those dimensions are absent. The current risk KPI uses a grade threshold and should be labeled as an academic support indicator, not as a trained model or dropout-risk score.

## 9. Testing and Execution Results

Automated tests cover CSV and Excel ingestion, repeated-content handling, failed-ingestion records, student schema/domain validation, duplicate rejection, analytics output, database loading, run failure logs, API payload validation, artifact checksum verification, example request generation, training split metadata, leakage exclusions, and batch monitoring. Run the full suite with `python -m pytest -q` in the configured environment.

The latest verified end-to-end runs processed both grade datasets through six pipeline stages. The separate dropout trainer also completed on 4,424 records and a live three-class API call returned all outcome probabilities. The test suite completed with 16 tests passing after dropout target and API coverage was added. Compilation of scripts, dashboard, tests, model training, API, and monitoring modules passed. A Docker image was not built because Docker is unavailable in the development environment. Dashboard screenshots and final demonstration captures still need to be produced for submission. Re-run checks before submission if code or source files change.

Execution commands from the project root:

```powershell
python scripts/run_pipeline.py --subject mat
python scripts/run_pipeline.py --subject por
python -m pytest -q
streamlit run dashboard/app.py
```

Optional Part 2 commands:

```powershell
python -m ml.train_model --subject mat
python -m ml.train_model --subject por
python -m ml.train_dropout_model --input data/dropout/source/data.csv
python -m scripts.create_api_example --subject mat
python -m scripts.create_api_example --subject por
python scripts/create_dropout_example.py
python -m scripts.start_api --host 127.0.0.1 --port 8001
python -m monitoring.run_monitor --subject mat --input data/cleaned/student-mat-cleaned.csv
```

While the API runs, interactive documentation is available at `http://127.0.0.1:8001/docs`. Example requests under `api/examples/` use aggregate median/mode values to demonstrate the schema; they are not individual student records and must not be used for decisions.

For a general CSV or Excel file, source capture is available with:

```powershell
python scripts/ingest_data.py --input path\to\file.csv --source-name "Approved source"
python scripts/ingest_data.py --input path\to\file.xlsx --sheet Results --source-name "Approved source"
```

The generic ingestion command preserves and registers a source file; it does not apply the UCI-specific student transformations to arbitrary schemas.

## 10. Academic-Failure Model, API, and Monitoring

The model target is `academic_failure = (G3 < 10)`. It is not a dropout target. All grade values and grade-derived fields (`G1`, `G2`, `G3`, average grade, and performance category) are excluded from model inputs. Eligible model features are demographic, family, school, behavioral, study-time, previous-failure, and absence fields. The dataset has no dated snapshots showing which features would be available at a real intervention point, so operational early-warning validity is uncertain.

Training creates stratified train, validation, and test partitions with deterministic random seeds. Logistic Regression and Random Forest are compared by validation F1 for the positive academic-failure class. The selected candidate is refit on training plus validation data, then evaluated once on the held-out test split. Numeric median imputation and scaling, categorical most-frequent imputation, and one-hot encoding are included in the saved scikit-learn pipeline. The target is imbalanced, so precision, recall, F1, confusion matrix, and ROC-AUC accompany accuracy.

Verified held-out results from the current model versions:

| Subject | Selected model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Mathematics | Logistic Regression | 0.696 | 0.529 | 0.692 | 0.600 | 0.727 |
| Portuguese | Logistic Regression | 0.769 | 0.353 | 0.600 | 0.444 | 0.776 |

These results depend on one fixed random split and small historical datasets; they do not establish generalization to other schools. The model must not be used for high-impact student decisions without representative evaluation, educator review, and human oversight.

MLflow uses a local SQLite tracking database and stores parameters, validation/test metrics, artifacts, and registered model versions. Model artifacts are stored in versioned directories with source and model SHA-256 metadata, training split, seed, estimator settings, and package versions. This is local artifact provenance; DVC and Git-based data/model versioning are not configured. FastAPI provides `/health`, `/predict`, and `/metrics`. It checks feature names and basic numeric/categorical types, returns target definition, probability, model version, and latency, and records status/latency without storing feature payloads. Streamlit is intentionally independent of the API.

The batch monitor checks schema, missing/duplicate values, prediction counts, numeric PSI, and categorical distribution distance against the training baseline. Labeled performance metrics are calculated only when `G3` is supplied. A smoke run on the same cleaned Mathematics source produced 395 rows with no missing model features or duplicate rows and low baseline distance; because this is the training source, it is not evidence of production drift or future-data stability. Drift flags are review signals, not automatic retraining decisions. The monitor is manually invoked; no scheduled worker or alerting service is configured. Retraining review criteria are documented in `monitoring/RETRAINING.md`.

## 11. Dropout Outcome Model

The dropout model uses the separate 2021 UCI Predict Students' Dropout and Academic Success dataset, DOI 10.24432/C5MC89. Unlike the Mathematics/Portuguese source, this dataset includes a real `Target` with three end-of-course values: `Dropout`, `Enrolled`, and `Graduate`. The model preserves all three classes; the dashboard reports the `Dropout` class probability rather than converting the task into an unsupported binary label.

The trainer excludes `Target` and all six second-semester curricular-unit fields. Its prediction point is after first-semester outcomes are available. It compares Logistic Regression and Random Forest using validation macro-F1 and evaluates the selected classifier on a held-out test set. The latest selected model was Logistic Regression; test accuracy was 0.698 and macro-F1 was 0.658. For the Dropout class, precision was 0.781, recall was 0.680, and F1 was 0.727; for Enrolled, F1 was 0.454. These are results on a single held-out split of the source data and should not be interpreted as guaranteed accuracy at another institution.

The `POST /predict/dropout` API returns the predicted class, probabilities for all three outcomes, and a dedicated `dropout_probability`. The Streamlit app has a separate risk panel. Its default payload uses dataset-wide medians and modes and therefore demonstrates the workflow only; it is not a real student's risk score. Meaningful individual scoring requires authorized student-specific first-semester values and careful human interpretation. The probability is a model estimate, not a guaranteed outcome or an automatic intervention decision.

## 12. Limitations, Ethics, and Future Work

The Mathematics/Portuguese grade data describes students from two Portuguese schools. The dropout dataset is also historical and institution-specific. Neither source alone establishes model validity across other institutions. Outputs should not be used for high-impact individual decisions without representative validation, context, consent, and human oversight. Demographic and family variables can encode sensitive social patterns. Dashboard filtering is intended for educational support and analysis, not automatic interventions.

The current system has no scheduled orchestrator or PostgreSQL deployment. The empty Airflow folder does not indicate a running scheduler. If scheduling is required, deploy Airflow in a supported Linux/container environment and make its DAG call the existing tested pipeline rather than duplicating transformation logic. A Dockerfile is present, but Docker was unavailable and no image build is claimed. The assignment asks for screenshots and an approximately 8–10-page report; this Markdown report documents the implementation, but its printed page count depends on formatting. Capture pipeline and dashboard screenshots and format/export this report to the instructor's requested page length before submission.

The academic-failure model remains separate from the dropout model: it uses the grade source and predicts `G3 < 10`, while the dropout model uses the labeled three-class source. The latter's semester-one feature boundary is explicit, but external validation and calibration remain necessary.

Potential follow-on work includes a rule-based generic schema configuration, ERP/LMS source adapters, approved real attendance and assignment data, stable pseudonymous identifiers, normalized warehouse dimensions, Airflow scheduling, Docker image validation, scheduled monitoring and alerts, retraining automation, external validation, and fairness analysis. Each should be added only when its data, deployment environment, and evaluation method are available.
