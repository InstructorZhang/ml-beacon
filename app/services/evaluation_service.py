from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class EvaluationService:
    model_name: str
    feature_columns: list[str]
    score_threshold: float

    def build_model_info(
        self,
        baseline_df: pd.DataFrame,
        baseline_scores: list[float],
    ) -> dict[str, object]:
        labels = baseline_df["isFraud"].to_numpy(dtype=int)
        scores = np.asarray(baseline_scores, dtype=float)
        info: dict[str, object] = {
            "model_name": self.model_name,
            "feature_columns": self.feature_columns,
            "training_rows": len(baseline_df),
            "fraud_rate": float(labels.mean()),
            "threshold": self.score_threshold,
        }

        if len(np.unique(labels)) > 1:
            info["evaluation_metrics"] = {
                "roc_auc": float(roc_auc_score(labels, scores)),
                "pr_auc": float(average_precision_score(labels, scores)),
            }
        else:
            info["evaluation_metrics"] = {"roc_auc": None, "pr_auc": None}

        return info
