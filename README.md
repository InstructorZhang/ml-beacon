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

Run the API server locally:

```bash
make run-server
```

Alternatively, run the server in a Docker:

```bash
make build
make run-container
```

The service starts on `http://0.0.0.0:8000` (or `http://127.0.0.1:8000` locally).

## How to Run Demo

Either start a local server or a server in Docker container. Then in a new terminal, run

```bash
make run-normal

make run-drifted
```

Sample monitoring output response for normal data:

```
.venv/bin/python demo/send_normal_sample_request.py --base-url http://127.0.0.1:8000
Sending POST /predict/batch ...
Sample prediction response:
[
  {
    "score": 0.478505316694934,
    "is_fraud": false
  },
  {
    "score": 0.4708669521434435,
    "is_fraud": false
  },
  {
    "score": 0.45044538486944524,
    "is_fraud": false
  },
  {
    "score": 0.4507678312031274,
    "is_fraud": false
  },
  {
    "score": 0.4577835614375142,
    "is_fraud": false
  },
  {
    "score": 0.4708669521434435,
    "is_fraud": false
  },
  {
    "score": 0.46453617610326925,
    "is_fraud": false
  },
  {
    "score": 0.4944204245855198,
    "is_fraud": false
  },
  {
    "score": 0.48227854224012684,
    "is_fraud": false
  },
  {
    "score": 0.46453617610326925,
    "is_fraud": false
  }
]

Sending POST /monitor/run ...
{
  "batch_id": "demo-normal-f4837a64-8543-4b6e-9f2f-ee6b094a6d19",
  "created_at": "2026-12-20T12:15:08.642277+00:00",
  "sample_size": 180500,
  "csi": {
    "average_value": 0.001396601803392116,
    "max_feature": "type",
    "max_value": 0.002579551072400411,
    "level": "stable",
    "features": {
      "step": {
        "value": 0.0018332537879148594,
        "level": "stable"
      },
      "type": {
        "value": 0.002579551072400411,
        "level": "stable"
      },
      "amount": {
        "value": 0.0023996692642561414,
        "level": "stable"
      },
      "oldbalanceOrg": {
        "value": 0.0014142358035294943,
        "level": "stable"
      },
      "newbalanceOrig": {
        "value": 0.0011675512694384396,
        "level": "stable"
      },
      "oldbalanceDest": {
        "value": 0.0002584337835795467,
        "level": "stable"
      },
      "newbalanceDest": {
        "value": 0.00012351764262591905,
        "level": "stable"
      }
    }
  }
}

Drift summary: batch_id=demo-normal-f4837a64-8543-4b6e-9f2f-ee6b094a6d19 psi=0.04998705459001838 csi=0.001396601803392116 level=stable

```

Sample monitoring output response for drifted data:

```
.venv/bin/python demo/send_drifted_sample_request.py --base-url http://127.0.0.1:8000

Sending POST /monitor/run with drifted batch ...
{
  "batch_id": "demo-drifted-af323d56-5685-4aa2-8377-db3e2d44579e",
  "created_at": "2026-12-20T12:17:51.654134+00:00",
  "sample_size": 100000,
  "csi": {
    "average_value": 0.25780522542369894,
    "max_feature": "amount",
    "max_value": 1.7969341578743445,
    "level": "significant_drift",
    "features": {
      "step": {
        "value": 0.0020287677264363238,
        "level": "stable"
      },
      "type": {
        "value": 0.00249541442329524,
        "level": "stable"
      },
      "amount": {
        "value": 1.7969341578743445,
        "level": "significant_drift"
      },
      "oldbalanceOrg": {
        "value": 0.0018976039319800676,
        "level": "stable"
      },
      "newbalanceOrig": {
        "value": 0.0006539730091769879,
        "level": "stable"
      },
      "oldbalanceDest": {
        "value": 0.0002461775799690084,
        "level": "stable"
      },
      "newbalanceDest": {
        "value": 0.00038048342069060256,
        "level": "stable"
      }
    }
  }
}

Drift summary: batch_id=demo-drifted-af323d56-5685-4aa2-8377-db3e2d44579e psi=0.2735427603072558 csi=0.25780522542369894 level=significant_drift
```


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

Project evidence and supporting documentation are in the `evidence/` folder, including intent, design, operations, verification, and decision notes.
