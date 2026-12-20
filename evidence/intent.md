## Problem Statement

Build a lightweight, locally deployable **Fraud Model Monitoring Service** that simulates
monitoring a trained fraud detection model in a financial institution.

The core objective is to demonstrate how an ML engineer detects changes in model inputs
or predictive behavior over time, investigates potential impact, and communicates whether
the model remains trustworthy.

## Intended Users

The service is designed for ML/MLOps engineers, data scientists, and AI engineers.

## Assumptions & Constraints

- **Local deployment:** Runs exclusively in a local environment, without cloud infrastructure.
- **Single API Server:** Wrap model inference and model monitoring into one backend server.
- **Limited batch capacity:** The service is not designed for very large batch volumes.
- **No database involved:** Output of monitoring are persisted in local file.

## Out-of-scope Items

- Model re-training pipeline.
- Deployment strategies such as blue-green deployment or canary release.
- Sending alert notifications (email or SMS).

## Success Criteria

- Monitoring runs can compute and return drift/quality metrics for incoming batches.
- Monitoring results can be persisted and retrieved for historical inspection.
