from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    repo_root: Path = Path(__file__).resolve().parents[2]
    model_path: Path = repo_root / "artifacts" / "model.joblib"
    preprocessor_path: Path = repo_root / "artifacts" / "preprocessor.joblib"
    baseline_data_path: Path = (
        repo_root / "sample-data" / "synthetic_financial_fraud_training.parquet"
    )
    monitoring_history_path: Path = repo_root / "artifacts" / "monitoring_history.json"
    score_threshold: float = 0.5
    psi_bins: int = 10
    service_name: str = "ml-beacon-model-monitor"
    service_version: str = "0.1.0"


def get_settings() -> Settings:
    return Settings()
