import logging

import pandas as pd
import structlog
from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.monitoring import router as monitoring_router
from app.api.prediction import router as prediction_router
from app.core.config import get_settings
from app.core.model_loader import load_model
from app.services.drift_service import DriftService, MonitoringHistoryStore
from app.services.evaluation_service import EvaluationService
from app.services.inference_service import FEATURE_COLUMNS, InferenceService


def configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def create_app() -> FastAPI:
    configure_logging()
    app = FastAPI(title="Fraud Scoring and Monitoring API", version="0.1.0")

    settings = get_settings()
    baseline_df = pd.read_parquet(settings.baseline_data_path)
    model = load_model(settings.model_path)
    preprocessor = load_model(settings.preprocessor_path)

    inference_service = InferenceService(
        model=model,
        preprocessor=preprocessor,
        score_threshold=settings.score_threshold,
    )
    baseline_records = baseline_df[FEATURE_COLUMNS].to_dict(orient="records")
    baseline_scores = inference_service.predict_scores(baseline_records)

    drift_service = DriftService(
        reference_df=baseline_df,
        reference_scores=baseline_scores,
        psi_bins=settings.psi_bins,
    )
    evaluation_service = EvaluationService(
        model_name=type(model).__name__,
        feature_columns=FEATURE_COLUMNS,
        score_threshold=settings.score_threshold,
    )
    history_store = MonitoringHistoryStore(settings.monitoring_history_path)
    model_info = evaluation_service.build_model_info(baseline_df, baseline_scores)

    app.state.services = {
        "settings": settings,
        "inference_service": inference_service,
        "drift_service": drift_service,
        "history_store": history_store,
        "model_info": model_info,
    }

    app.include_router(health_router)
    app.include_router(prediction_router)
    app.include_router(monitoring_router)
    return app


app = create_app()
