import structlog
from fastapi import APIRouter, Request

from app.schemas.prediction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["prediction"])


def _as_dict(model: object) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


@router.get("/model/info")
def model_info(request: Request) -> dict:
    return request.app.state.services["model_info"]


@router.post("/predict", response_model=PredictionResponse)
def predict(request: Request, payload: PredictionRequest) -> PredictionResponse:
    inference_service = request.app.state.services["inference_service"]
    transaction = _as_dict(payload.transaction)
    score = inference_service.predict_scores([transaction])[0]
    logger.info("transaction_scored", score=score)
    return PredictionResponse(
        prediction={
            "score": score,
            "is_fraud": score >= inference_service.score_threshold,
        }
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    request: Request, payload: BatchPredictionRequest
) -> BatchPredictionResponse:
    inference_service = request.app.state.services["inference_service"]
    records = [_as_dict(transaction) for transaction in payload.transactions]
    scores = inference_service.predict_scores(records)
    predictions = inference_service.classify_scores(scores)
    fraud_predictions = sum(1 for prediction in predictions if prediction["is_fraud"])

    logger.info(
        "batch_scored", batch_size=len(records), fraud_predictions=fraud_predictions
    )
    return BatchPredictionResponse(
        predictions=predictions,
        total_transactions=len(records),
        fraud_predictions=fraud_predictions,
    )
