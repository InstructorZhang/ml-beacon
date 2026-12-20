# ml-beacon

`ml-beacon` is a local fraud model scoring and monitoring service. It serves prediction
endpoints for single/batch transactions and monitoring endpoints that calculate drift
and model-health metrics, for example PSI, CSI, and optional supervised metrics when
labels are provided.

## What this solution does

- Loads a trained fraud model and preprocessing artifacts.
- Exposes APIs for:
  - health checks (`/health`)
  - model info (`/model/info`)
  - single/batch predictions (`/predict`, `/predict/batch`)
  - monitoring runs and history (`/monitor/run`, `/monitor/history`, `/monitor/results/{batch_id}`)
- Computes monitoring metrics against a baseline dataset.
- Persists monitoring run results for later review.

## Prerequisites

- Python 3.12.X
- `pip`
- `make`
- (Optional) Docker, to run the containerized version

## Setup instructions

1. Clone the repository and move into the project directory.
2. Create the virtual environment and install dependencies:

```bash
make setup
```

## Command to run the solution

Run the API locally:

```bash
make run-server
```

Run the server in a Docker:

```bash
make build
make run-container
```

The service starts on `http://0.0.0.0:8000` (or `http://localhost:8000` locally).

## Command to run tests

```bash
make test
```

## Command to train the model

A trained model is already included in `artifacts` directory. Run the following command
to train another model on the baseline dataset.

```bash
make train-model
```

## Known limitations

- Designed for local deployment (no cloud deployment pipeline included).
- Focused on inference and monitoring only (not a full production MLOps platform).
- Not for very large batch inference workloads (no implementation using PySpark).
- Does not include built-in alert notification channels (for example email/SMS).

## Evidence pack

Project evidence and supporting documentation are in the [`evidence/`](./evidence/) folder, including intent, design, operations, verification, and decision notes.
