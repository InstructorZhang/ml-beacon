import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.monitoring.auc import calculate_auc
from app.monitoring.csi import calculate_csi
from app.monitoring.data_quality import calculate_data_quality
from app.monitoring.f1_score import calculate_f1_score
from app.monitoring.ks_score import calculate_ks_score
from app.monitoring.kurtosis import calculate_kurtosis
from app.monitoring.performance import calculate_performance
from app.monitoring.psi import calculate_psi
from app.monitoring.skewness import calculate_skewness

FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
]

CSI_FEATURE_COLUMNS = [f for f in FEATURE_COLUMNS if f not in {"nameOrig", "nameDest"}]
NUMERIC_FEATURE_COLUMNS = [
    f for f in FEATURE_COLUMNS if f not in {"type", "nameOrig", "nameDest"}
]


@dataclass
class MonitoringHistoryStore:
    history_path: Path
    _history: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        if self.history_path.exists():
            with self.history_path.open("r", encoding="utf-8") as history_file:
                try:
                    data = json.load(history_file)
                except json.JSONDecodeError:
                    data = []
            self._history = {
                item["batch_id"]: item
                for item in data
                if isinstance(item, dict) and "batch_id" in item
            }

    def save(self, payload: dict[str, object]) -> dict[str, object]:
        self._history[payload["batch_id"]] = payload
        self._persist()
        return payload

    def get(self, batch_id: str) -> dict[str, object] | None:
        return self._history.get(batch_id)

    def list(self) -> list[dict[str, object]]:
        return sorted(
            self._history.values(), key=lambda item: item["created_at"], reverse=True
        )

    def _persist(self) -> None:
        with self.history_path.open("w", encoding="utf-8") as history_file:
            json.dump(self.list(), history_file, indent=2)


@dataclass
class DriftService:
    """
    Service for monitoring drift in transaction data.

    Attributes:
        reference_df: DataFrame containing baseline reference transaction data.
        reference_scores: List of predicted scores for the baseline reference data.
        psi_bins: Number of bins to use for PSI calculation.
    """

    reference_df: pd.DataFrame
    reference_scores: list[float]
    psi_bins: int

    def __post_init__(self) -> None:
        self.reference_features = self.reference_df[FEATURE_COLUMNS].copy()
        self.reference_labels = self.reference_df["isFraud"].to_numpy(dtype=int)
        self.reference_scores = [float(score) for score in self.reference_scores]

    def reference_summary(self) -> dict[str, object]:
        numeric_summary = (
            self.reference_features.select_dtypes(include=[np.number])
            .describe()
            .to_dict()
        )
        categorical_summary = {
            col: self.reference_features[col]
            .astype(str)
            .value_counts()
            .head(5)
            .to_dict()
            for col in self.reference_features.select_dtypes(
                exclude=[np.number]
            ).columns
        }
        return {
            "rows": len(self.reference_df),
            "fraud_rate": float(np.mean(self.reference_labels)),
            "feature_columns": FEATURE_COLUMNS,
            "numeric_summary": numeric_summary,
            "categorical_top_values": categorical_summary,
        }

    def run(
        self,
        batch_records: Iterable[dict[str, object]],
        batch_scores: list[float],
        actual_labels: list[int] | None = None,
        score_threshold: float = 0.5,
    ) -> dict[str, object]:
        """
        Run drift monitoring on a batch of transactions.

        Args:
            batch_records: List of transaction records.
            batch_scores: List of predicted scores for the transactions.
            actual_labels: Optional list of actual true labels for the transactions.
            score_threshold: Threshold for classifying transactions as fraud.

        Returns:
            Dictionary containing sample size, PSI, CSI, and performance metrics.
        """
        current_df = pd.DataFrame(batch_records, columns=FEATURE_COLUMNS)
        psi = calculate_psi(
            reference_scores=np.asarray(self.reference_scores, dtype=float),
            current_scores=np.asarray(batch_scores, dtype=float),
            bins=self.psi_bins,
        )
        csi = calculate_csi(self.reference_features, current_df, CSI_FEATURE_COLUMNS)

        payload: dict[str, object] = {
            "sample_size": len(current_df),
            "psi": psi,
            "csi": csi,
            "data_quality": calculate_data_quality(current_df, FEATURE_COLUMNS),
            "kurtosis": calculate_kurtosis(current_df, NUMERIC_FEATURE_COLUMNS),
            "skewness": calculate_skewness(current_df, NUMERIC_FEATURE_COLUMNS),
        }

        if actual_labels is not None:
            labels_array = np.asarray(actual_labels, dtype=int)
            scores_array = np.asarray(batch_scores, dtype=float)
            payload["auc"] = calculate_auc(
                labels_array,
                scores_array,
            )
            payload["f1_score"] = calculate_f1_score(
                labels_array,
                scores_array,
                threshold=score_threshold,
            )
            payload["ks_score"] = calculate_ks_score(
                labels_array,
                scores_array,
            )
            payload["performance"] = calculate_performance(
                labels_array,
                scores_array,
                threshold=score_threshold,
            )
        else:
            payload["auc"] = None
            payload["f1_score"] = None
            payload["ks_score"] = None
            payload["performance"] = None
        return payload

    @staticmethod
    def build_run_result(
        batch_id: str, metrics_payload: dict[str, object]
    ) -> dict[str, object]:
        return {
            "batch_id": batch_id,
            "created_at": datetime.now(tz=timezone.utc).isoformat(),
            "sample_size": metrics_payload["sample_size"],
            "psi": metrics_payload["psi"],
            "csi": metrics_payload["csi"],
            "auc": metrics_payload["auc"],
            "f1_score": metrics_payload["f1_score"],
            "data_quality": metrics_payload["data_quality"],
            "ks_score": metrics_payload["ks_score"],
            "kurtosis": metrics_payload["kurtosis"],
            "skewness": metrics_payload["skewness"],
            "performance": metrics_payload["performance"],
        }
