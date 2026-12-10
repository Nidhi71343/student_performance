# Student Performance ETL

A local, parameterized ETL pipeline for the UCI Student Performance mathematics (`mat`) and Portuguese (`por`) datasets. It stages raw CSV files, validates schema and domains, retains an auditable rejected-record file, creates analytical features, and loads SQLite tables for a small Streamlit dashboard.

## Setup and usage

Run these commands from the project root in PowerShell.

### One-time setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

### Build or refresh the dashboard data

```powershell
python scripts/run_pipeline.py --subject mat
python scripts/run_pipeline.py --subject por
```

> **Important:** The prediction API and Streamlit dashboard are separate servers. Start each in its own terminal and keep both terminals open while using the dropout estimate. The API defaults to `127.0.0.1:8001`, which matches the dashboard.

### Run the API and dashboard

In the first terminal, from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m scripts.start_api
```

Open a second terminal in the project root, then run:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

Open the dashboard URL printed by Streamlit, usually `http://localhost:8501`. The API root at `http://127.0.0.1:8001/` lists links to `/docs` and `/health`. The dropout estimate also requires a trained dropout model; see [Dropout Outcome Model](#dropout-outcome-model) for training instructions.

Run the test suite from the project root with:

```powershell
pytest -q
```

All script paths are resolved from each script's location, so they do not depend on the current working directory.

## Dataset Source and Ingestion

The grade-analysis sources are the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance), DOI [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T), licensed under CC BY 4.0. Download `student.zip` from the UCI page, extract `student-mat.csv` and `student-por.csv`, and place them under `data/raw/`. Cite Cortez (2008) and preserve attribution when redistributing source or derived materials.

The separate ingestion command accepts CSV and Excel files, creates a content-addressed raw copy, and records the source, extraction time, file status, row count, and SHA-256 checksum:

```powershell
python scripts/ingest_data.py --input path\to\source.csv --source-name "Approved source"
python scripts/ingest_data.py --input path\to\source.xlsx --sheet Results --source-name "Approved spreadsheet"
```

Raw snapshots are stored under `data/raw/ingested/`; each attempt has a JSON record under `data/reports/ingestion_history/`, including failures. Unchanged content reuses its raw copy. ERP/LMS database connectors are not implemented; future source adapters should produce the same preserved-file and metadata contract.

Dataset limitation: the UCI data contains three period grades and an absence count, but no dropout outcome, attendance percentage, assignment records, department, semester ID, or stable student ID. Absences must not be described as an attendance rate. The current at-risk indicator is a grade-based rule, not a dropout prediction.
The UCI grade dataset contains three period grades and an absence count, but no dropout outcome, attendance percentage, assignment records, department, semester ID, or stable student ID. Absences must not be described as an attendance rate; the separate dropout-labeled dataset described below is the source for dropout-outcome modeling.

## Generic CSV cleaner

The student-specific pipeline remains available. For another tabular CSV, use the separate schema-independent cleaner:

```powershell
python scripts/generic_clean.py --input path\to\source.csv
```

By default, it writes `source_cleaned.csv` and `source_cleaned.report.json` beside the input. You can choose destinations with `--output` and `--report`. The cleaner detects common CSV delimiters, trims surrounding text whitespace, treats blank text cells as missing, removes exact duplicate rows after normalization, and reports missing values and inferred column types. It does not fill missing values or guess domain-specific invalid values; those require explicit rules appropriate to the dataset.

## Outputs

- `data/staging/student-<subject>-staging.csv` — structurally checked input.
- `data/cleaned/student-<subject>-cleaned.csv` — valid records only.
- `data/rejected/student-<subject>-rejected.csv` — rejected source rows and failed validation rules.
- `data/reports/validation_report_<subject>.json` — validation totals per rule.
- `data/reports/analytics_summary_<subject>.json` — machine-readable analytical metrics and category counts.
- `data/reports/pipeline_run_log_<subject>.json` — stage status, timing, and traceback on failure.
- `data/reports/history/` — immutable JSON log for every pipeline run, including run ID and source checksum.
- `data/reports/ingestion_history/` — source, timestamp, status, row count, and checksum for each ingestion attempt.
- `data/raw/ingested/` — preserved content-addressed source snapshots.
- `data/analytical/student-<subject>-analytics.csv` — cleaned data plus derived fields.
- `report/student-performance-<subject>.md` — human-readable Markdown summary.
- `databases/student_performance.sqlite` — tables `student_performance_mat` and `student_performance_por`.
- `databases/schema.sql` — reference schema, indexes, and example SQL queries.
- `databases/sample_queries.sql` — subject comparison, grade distribution, and below-threshold sample queries.
- `ARCHITECTURE.md` — implemented Part 1 and local Part 2 architecture, with unconfigured scheduling/alerting marked clearly.
- `report/PROJECT_REPORT.md` — implementation report, results, limitations, and future scope.
- `ml/` — separate academic-failure training, MLflow tracking, and versioned model artifacts.
- `api/` — optional FastAPI health and prediction endpoints.
- `monitoring/` — batch quality/drift reports and observed API request metrics.

## Validation policy

The staging step requires the exact 33-column UCI schema and numeric fields that can be converted to numbers. The validation step rejects missing values, duplicate rows, unsupported categorical codes, and out-of-domain values (including ages, ordinal survey scales, absences, and grades). A rejected row may report several failed rules.

## Orchestration Status

The local Python CLI is the current orchestration option. It runs ingestion, staging, validation/cleaning, feature engineering, SQLite loading, and analytics generation in order, with failure logs and repeatable execution. It is not scheduled and Airflow is not configured or operational in this Windows workspace. The SQLite tables are subject-specific analytical marts, not a normalized PostgreSQL warehouse. See [databases/schema.sql](databases/schema.sql) and [ARCHITECTURE.md](ARCHITECTURE.md).

## Part 2 Status

Part 2 is implemented as a separate academic-failure experiment, not a dropout model. Train and compare Logistic Regression and Random Forest using a stratified train/validation/test split:

```powershell
python -m ml.train_model --subject mat
python -m ml.train_model --subject por
```

The target is `G3 < 10`; `G1`, `G2`, `G3`, average grade, and final-grade category are excluded from features. Candidate selection uses validation F1; the selected model is evaluated on the held-out test split. Versioned artifacts and source/model checksums are stored under `ml/artifacts/`, and MLflow parameters, metrics, artifacts, and registered model versions use the local SQLite store under `ml/mlruns/`. DVC and Git-based data/model versioning are not configured; hashes and versioned artifact directories provide local traceability only.

### Dropout Outcome Model

The downloaded [UCI Predict Students' Dropout and Academic Success dataset](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89), licensed CC BY 4.0, is maintained separately at `data/dropout/source/data.csv`; it does not replace the UCI Mathematics/Portuguese data. It has 4,424 records and a real three-class `Target`: `Dropout`, `Enrolled`, and `Graduate`. Train its separate model with:

```powershell
python -m ml.train_dropout_model --input data/dropout/source/data.csv
python scripts/create_dropout_example.py
```

After re-downloading the source, record a fresh raw snapshot and ingestion log with:

```powershell
python scripts/ingest_data.py --input data/dropout/source/data.csv --source-name "UCI Predict Students Dropout and Academic Success"
```

The model predicts all three outcomes and reports the `Dropout` class probability as the dropout-risk estimate. It uses baseline and first-semester fields, excludes `Target` and every second-semester curricular-unit field, and selects Logistic Regression or Random Forest using validation macro-F1. This is not a binary dropout/non-dropout model: `Enrolled` remains a distinct outcome. The selected model and metadata are versioned under `ml/dropout_artifacts/` and tracked in the separate MLflow experiment `student-dropout-outcome`.

Current held-out results for the selected Logistic Regression model: accuracy 0.698 and macro-F1 0.658. For the `Dropout` class, precision is 0.781, recall 0.680, and F1 0.727. The `Enrolled` class is harder (F1 0.454). These results are from one split of this historical dataset, not a guarantee of performance on future students or other institutions.

The API keeps the UCI academic-failure endpoint at `/predict` and adds `POST /predict/dropout` for this three-class model. Example request JSON is `api/examples/predict_dropout.json`. The dashboard has a separate Dropout Outcome Risk Estimate panel that calls this endpoint and displays all three probabilities. Its default request uses dataset median/mode values for demonstration, not an individual student record; edit it with authorized first-semester feature values to estimate a particular student's outcome. Treat the estimate as decision support, not a guaranteed outcome or an automatic intervention decision.

Install the project requirements before running model training and the API. Start the optional prediction API in a separate terminal using the guarded launcher (works on Windows and in the container):

```powershell
python -m scripts.start_api
```

The launcher defaults to `127.0.0.1:8001`, matching the dashboard. Open `/` for the API links, `/docs` for interactive documentation, or `/health` to check availability. The UCI analytics views remain available without the model API. Other API routes are `/predict`, `/predict/dropout`, and `/metrics`. API request examples are in `api/examples/`. Generate schema-correct aggregate examples with `python scripts/create_api_example.py --subject mat` or `--subject por`, and the dropout example with `python scripts/create_dropout_example.py`. Example payloads are demonstrations, not real student records.

Build the optional API container after training at least one model:

```powershell
docker build -f Dockerfile.api -t student-performance-api .
docker run --rm -p 8000:8000 student-performance-api
```

Run batch quality and drift monitoring against a CSV with the same feature columns:

```powershell
python -m monitoring.run_monitor --subject mat --input path\to\incoming.csv
```

Monitoring outputs and retraining review criteria are documented in [monitoring/RETRAINING.md](monitoring/RETRAINING.md). Monitoring is an explicit batch command, not a scheduled live service. The Mathematics/Portuguese grade data has no dated snapshots, so that dataset cannot prove predictor availability at an early intervention point and does not support dropout prediction. The separate three-class dropout model is trained from its own `Target` labels and uses first-semester features. Docker must be installed to build or run the container.

Install only the API runtime dependencies with `pip install -r requirements-api.txt`. The Docker build copies the already-trained academic-failure and dropout model artifacts. Docker was not installed in the development environment, so the Docker image has not been built or tested here.

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for fields and domains.
