# Project Architecture

## Implemented Part 1 Flow

```mermaid
flowchart LR
    A[UCI student-mat.csv / student-por.csv] --> B[Ingestion: snapshot, SHA-256, row count, status]
    B --> C[data/raw/ingested: immutable source copies]
    C --> D[Staging: schema and numeric type checks]
    D --> E[Validation and cleaning: domain rules]
    E -->|Valid rows| F[data/cleaned]
    E -->|Rejected rows and reasons| G[data/rejected]
    E --> H[Validation report]
    F --> I[Feature engineering: grades and absence categories]
    I --> J[data/analytical CSV]
    J --> L[SQLite subject tables and indexes]
    L --> M[Streamlit dashboard]
    L --> K[Analytics summaries and Markdown report]
    B --> N[Ingestion JSON history]
    B --> O[Pipeline run log and run history]
```

The local orchestrator is `scripts/run_pipeline.py`. It runs ingestion, staging, validation/cleaning, feature engineering, database loading, and analytics generation in sequence. A stage failure stops later work and is recorded in the run log. The command is repeatable; no schedule is configured.

## Separate Part 2 Extension

```mermaid
flowchart LR
    A[Validated analytical data] --> B[Leakage-safe training and evaluation]
    B --> C[MLflow experiment tracking]
    B --> D[Versioned model artifact and metadata]
    D --> E[FastAPI prediction service]
    E --> F[Optional external client]
    E --> G[Latency, errors, prediction counts]
    A --> H[Quality and feature-drift reports]
    G --> I[Retraining review criteria]
    H --> I
```

The UCI academic-failure path predicts `G3 < 10`; it is not a dropout model. A separate UCI dropout dataset at `data/dropout/source/data.csv` provides a real three-class `Target` (`Dropout`, `Enrolled`, `Graduate`). Its separate trainer uses baseline and first-semester fields, excludes the target and all second-semester fields, and tracks a separate three-class model in MLflow. The API exposes this model at `POST /predict/dropout`, and Streamlit displays all three probabilities plus the Dropout probability. The default dashboard request uses aggregate median/mode features and is illustrative, not an individual student's risk assessment. The two workflows retain separate models, datasets, and targets. Content-addressed raw snapshots and source/model checksums provide local provenance, but DVC and Git-based data/model versioning are not configured. Scheduled orchestration, live alerts, and Docker image validation are not configured/tested.

## Separate Dropout Outcome Workflow

```mermaid
flowchart LR
    A[Downloaded data.csv: 3, 794, 1421 classes] --> B[Target and duplicate checks]
    B --> C[First-semester feature set]
    C --> D[Stratified train/validation/test]
    D --> E[Logistic Regression vs Random Forest]
    E --> F[Versioned 3-class model and MLflow]
    F --> G[POST /predict/dropout]
    G --> H[Dropout / Enrolled / Graduate probabilities]
    G --> I[Streamlit risk estimate panel]
```

The workflow predicts the source's observed `Target` classes and exposes the `Dropout` probability. All second-semester fields are excluded to define a prediction point after first-semester results. The UI's default values are aggregate medians/modes for demonstration and must not be interpreted as a real student's estimate.