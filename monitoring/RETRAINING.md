# Monitoring and Retraining Policy

## Implemented measurements

- Ingestion records capture source status, timestamp, row and column counts, and source checksum. This applies to both the grade datasets and the separately ingested dropout dataset.
- `python -m monitoring.run_monitor` compares an incoming CSV with the selected model's training-split feature baseline. It reports duplicate rows, missing columns/values, unexpected columns, feature distributions, prediction counts, and labeled metrics only when the incoming file includes `G3`.
- The dropout outcome model trains against the separate UCI `Target` with three labels (`Dropout`, `Enrolled`, `Graduate`). It excludes all second-semester curricular-unit columns; the API's dropout probability is the model's probability for the `Dropout` class.
- Numeric drift uses PSI over stored training quantile bins. Categorical drift uses total-variation distance between category proportions. A value of 0.20 or higher is a review flag, not an automatic retraining trigger.
- The prediction API records request status, model version, prediction class, and latency, without storing the submitted feature values. This is collected on actual API requests. `GET /metrics` summarizes observed service requests, failures, latency, and predicted classes.
- Model artifacts are stored in versioned directories with source SHA-256 metadata; MLflow tracks parameters, validation/test metrics, artifacts, and registered model versions in a local SQLite tracking store.
- The separate dropout workflow tracks a three-class `Dropout`/`Enrolled`/`Graduate` outcome from first-semester features only; its `Dropout` probability is not trained from the UCI grade-only dataset.

## Not currently measured

There is no continuously running drift-monitoring worker, alert service, or scheduled batch job. Batch drift and input-quality monitoring runs only when `monitoring.run_monitor` is explicitly executed. No model-performance or drift result should be claimed until the monitor is run on a named, relevant incoming batch. Performance metrics require ground-truth labels to become available. API request metrics are collected live from requests; they do not evaluate predictive quality. No automatic retraining is configured.

## Review and retraining criteria

Review a model when any of these occurs:

1. A numeric PSI or categorical total-variation distance is at least 0.20 on a sufficiently sized incoming batch.
2. Required-field missingness or schema failures exceed the team's agreed tolerance; for this project, any missing required feature should trigger investigation before scoring.
3. Once ground truth is available, academic-failure recall or F1 falls below a threshold agreed with educators and validated on representative data.
4. The source dataset, feature definitions, target, or prediction-time assumptions change.

A drift flag alone does not automatically retrain. Confirm data quality and labels, create a new versioned training run, compare candidates on validation data, evaluate once on a held-out test set, obtain human review, then promote the selected version. Keep the previous model available for rollback. These are documented operational criteria, not automated retraining behavior.
