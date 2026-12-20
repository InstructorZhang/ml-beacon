# Operations Guide

## 1) Running the solution locally

### Prerequisites

- Python 3.12.x
- `make`
- Docker (optional)

### Setup and Run a Local Server

```bash
make setup
make run-server
```

Service endpoint:

- API base URL: `http://127.0.0.1:8000`

Quick verification:

```bash
curl -s http://127.0.0.1:8000/health
```

### Run a Server in Docker Container (Optional)

```bash
make build
make run-container
```

### Run Tests

```bash
make test
```

### Demo Runs

With the server running, execute in another terminal:

```bash
make run-normal
make run-drifted
```

---

## 2) Local-to-AWS cloud considerations via CI/CD

The current implementation is local-first. For cloud deployment, use CI/CD to keep build, test, and release repeatable and auditable.

### Recommended pipeline stages

1. **Source + PR checks**
   - Trigger on pull requests.
   - Run `make test`.
   - Enforce branch protection and required checks.

2. **Build stage**
   - Build Docker image from the Dockerfile.
   - Tag image with commit SHA and release tag.

3. **Security and quality gates**
   - Dependency and container vulnerability scans.
   - Reject builds on critical/high findings per policy.

4. **Artifact publish**
   - Push approved image to Amazon ECR.

5. **Deploy stage**
   - Deploy to AWS target environment (dev/stage/prod), for example:
     - ECS/Fargate for API hosting
   - Use environment-specific configuration and secrets.

6. **Post-deploy verification**
   - Run smoke tests (`/health`, `/model/info`, `/predict`, `/monitor/run`).

### Operational differences to plan for

- **Persistence:** local JSON history is single-node friendly; cloud multi-replica deployments typically need shared durable storage.
- **Scalability:** current Pandas/NumPy in-process flow is suitable for moderate workloads; massive datasets may require distributed processing architecture.
- **Observability:** centralize logs/metrics (e.g., CloudWatch), define alert thresholds for drift/quality metrics, and add on-call notification integration.

### Intentionally not built (current scope)

- AWS IaC templates (Terraform/CloudFormation/CDK).
- Fully automated retraining and promotion workflow.
- Built-in alerting integrations (email/SMS/ChatOps).