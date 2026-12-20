# Decision Records

## DR-001: Keep inference and monitoring in one FastAPI service

- **Decision:** Implement both scoring and monitoring in a single API process.
- **Trade-off:** Simpler local setup and fewer moving parts, but less independent
scaling and weaker fault isolation.
- **Intentionally not built:** Separate microservices for inference, monitoring,
and orchestration.

## DR-002: Use local file-based persistence for monitoring history

- **Decision:** Persist monitoring runs in a local JSON file.
- **Trade-off:** Easy to inspect and operate locally, but limited concurrency handling,
query flexibility, and long-term scalability.
- **Intentionally not built:** Database-backed storage, retention automation, 
and analytics indexing.

## DR-003: Do not use PySpark for massive-scale processing

- **Decision:** Keep the monitoring/inference data path on in-process 
Pandas/NumPy and do not introduce PySpark.
- **Trade-off:** Lower setup and operational complexity for local demonstration,
but limited throughput and memory scalability for massive datasets.
- **Intentionally not built:** Spark cluster setup, distributed batch pipelines,
and PySpark-based feature/monitoring computation.
