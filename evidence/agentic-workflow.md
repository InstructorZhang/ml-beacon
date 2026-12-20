## AI Agent Tools Used

Github Copilot extension in VSCode with model `GPT-5.3-Codex` for code generation, and
model `MAI Code 2` for code review.

## Task Decomposation

- [x] Generate script for model training
- [x] Generate FastAPI backend code
- [x] Iteratively refine the backend codebase
- [x] Generate comprehensive tests code - including unit test and integration test
- [x] Generate scripts for demo (sample API requests)
- [x] Generate Dockerfile and Makefile


## Steering Prompts/Instructions

### 1. Model Training
Create a `train.py` file to train a random forest model with K-fold cross validation and
hyper-parameter tuning (with grid search).

### 2. Code for Core FastAPI App
You are an experienced ML Engineer who has productionised a lot of AI products. You are given a
task to build model monitoring capability for a fraud detection model. The model monitoring
service should answer the important questions:
1. Has the transaction data changed compared with the model's training baseline?
2. Has the distribution of fraud outcomes changed compared with model's training baseline,
or has predictive performance deteriorated?

**Backend design — FastAPI**:
Implement a FastAPI application as both the inference service and the monitoring service.
The backend should own the model, reference statistics, drift calculations, and monitoring state.
Implement input validation with Pydantic schemas; reject invalid feature values, and missing fields.
Implement structured logging using `structlog` Python library.

API contracts

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Service health and model readiness |
| `/model/info` | `GET` | Model version, training metadata, evaluation metrics |
| `/predict` | `POST` | Score a single transaction |
| `/predict/batch` | `POST` | Score a transaction batch |
| `/monitor/reference` | `GET` | Retrieve baseline monitoring summary |
| `/monitor/run` | `POST` | Run drift and performance monitoring on a batch |
| `/monitor/results/{batch_id}` | `GET` | Retrieve monitoring results |
| `/monitor/history` | `GET` | Retrieve persisted monitoring history |

Suggested backend modules

```
app/
    ├── main.py
    ├── api/
    │   ├── health.py
    │   ├── prediction.py
    │   └── monitoring.py
    ├── services/
    │   ├── inference_service.py
    │   ├── drift_service.py
    │   └── evaluation_service.py
    ├── monitoring/
    │   ├── psi.py
    │   ├── csi.py
    │   └── performance.py
    ├── schemas/
    │   ├── prediction.py
    │   └── monitoring.py
    └── core/
        ├── config.py
        └── model_loader.py
artifacts/
    ├── model.joblib                       # Trained model object
    └── preprocessor.joblib                # Data pre-processing pipeline object
sample-data/
    └── synthetic_financial_fraud_training.parquet   # The training baseline data
```

**Primary Drift Metrics**:
- Population Stability Index (PSI): track shifts in the overall score/prediction distribution.
- Characteristic Stability Index (CSI): track shifts in individual input feature.

### 3. Sample Request Script
Create two Python scripts under `./demo` to send sample API requests to `/predict/batch` and `/monitor/run`
endpoint: one script sending normal sample data, and a second script sending drifted sample data.

### 4. Additional Monitoring Metrics
Create a file `metric_stats.py` under the `schemas` folder to add new monitoring metric modules
for: AUC, F1 score, KS score, kurtosis, skweness, and data quality.
Then, update the whole codebase as follows:
- Under the `monitoring` folder, add `f1_score.py`, `auc.py`, `data_quality.py`, `ks_score.py`, 
`kurtosis.py`, and `skewness.py`.
- Include all the metrics in monitoring output.
- Make other changes when it's necessary.

### 5. Unit test
Implement comprehensive unit tests inside the folder `./tests` for all scripts in the `./monitoring`
and `./services` folders.

When running unit tests, I got error "ModuleNotFoundError: No module named 'app'". How can I fix this
import path issue?

### 6. API Integration Test
Add comprehensive integration tests for all API endpoints under `./tests/api/`, explicitly 
testing monitoring behavior rather than just endpoint availability. Cover these scenarios:
- Missing input features
- Unknown input feature/column
- Mocked invalid model artifact
- Empty monitoring batch data

### 7. Dockerfile and Makefile
Add a requirements.txt, Dockerfile, and Makefile in the project root.
`requirements.txt`: List all required Python dependencies with compatible versions to 
prevent conflicts and reduce known vulnerabilities.
`Dockerfile`: Use python:3.12.16 as the base image.
`Makefile`:
- Creating a Python virtual environment in the project root.
- `run-server` command: Start the FastAPI server using the local virtual env.
- `test` command: Run the test suite under `./tests`.
- `build` command: Build the Docker image from the Dockerfile.
- `run-container` command: Run the Docker container.
- `clean` command: Remove caches, build artifacts, and temporary files.

### 8. Prompts for the Reviewer Agent
As an independent code reviewer, review the <...> in terms of functional correctness,
business logic correctness, exception handling and fault tolerance, security 
vulnerabilities, and scalability.
