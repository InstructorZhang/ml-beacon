from typing import Optional, Set
from uuid import uuid4

import structlog
from fastapi import APIRouter, HTTPException, Request

from app.schemas.monitoring import (
    MonitoringHistoryResponse,
    MonitoringRunRequest,
    MonitoringRunResponse,
)

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/monitor", tags=["monitoring"])


def _as_dict(model: object, exclude: Optional[Set[str]] = None) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude=exclude)
    return model.dict(exclude=exclude)


@router.get("/reference")
def reference(request: Request) -> dict:
    return request.app.state.services["drift_service"].reference_summary()


@router.post("/run", response_model=MonitoringRunResponse)
def run_monitoring(
    request: Request, payload: MonitoringRunRequest
) -> MonitoringRunResponse:
    inference_service = request.app.state.services["inference_service"]
    drift_service = request.app.state.services["drift_service"]
    history_store = request.app.state.services["history_store"]

    transactions = [
        _as_dict(transaction, exclude={"actual_is_fraud"})
        for transaction in payload.transactions
    ]
    labels = [transaction.actual_is_fraud for transaction in payload.transactions]
    if any(label is not None for label in labels) and not all(
        label is not None for label in labels
    ):
        raise HTTPException(
            status_code=422,
            detail="Provide actual_is_fraud for all transactions or none.",
        )

    # Predict scores for the current batch of transactions
    scores = inference_service.predict_scores(transactions)
    monitoring_metrics = drift_service.run(
        batch_records=transactions,
        batch_scores=scores,
        actual_labels=[int(label) for label in labels]
        if all(label is not None for label in labels)
        else None,
        score_threshold=inference_service.score_threshold,
    )
    batch_id = payload.batch_id or str(uuid4())
    run_result = drift_service.build_run_result(batch_id, monitoring_metrics)
    persisted_result = history_store.save(run_result)

    logger.info(
        "monitoring_run_completed",
        batch_id=batch_id,
        sample_size=monitoring_metrics["sample_size"],
        psi=monitoring_metrics["psi"]["value"],
        csi=monitoring_metrics["csi"]["average_value"],
    )
    return MonitoringRunResponse(**persisted_result)


@router.get("/results/{batch_id}", response_model=MonitoringRunResponse)
def monitoring_result(batch_id: str, request: Request) -> MonitoringRunResponse:
    result = request.app.state.services["history_store"].get(batch_id)
    if result is None:
        raise HTTPException(
            status_code=404, detail=f"Monitoring batch {batch_id} not found."
        )
    return MonitoringRunResponse(**result)


@router.get("/history", response_model=MonitoringHistoryResponse)
def monitoring_history(request: Request) -> MonitoringHistoryResponse:
    return MonitoringHistoryResponse(
        runs=request.app.state.services["history_store"].list()
    )
