from typing import Dict, Optional, Union

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def calculate_performance(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Union[float, Optional[float]]]:
    y_pred = (y_score >= threshold).astype(int)
    metrics: Dict[str, Union[float, Optional[float]]] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fraud_rate": float(np.mean(y_true)),
    }

    unique_classes = np.unique(y_true)
    if len(unique_classes) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics
