import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from app.schemas.metric_stats import AUCOutput


def calculate_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float | str | None]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))
    else:
        roc_auc = None
        pr_auc = None

    return AUCOutput(
        feature_name="isFraud",
        inference_type="output",
        roc_auc=roc_auc,
        pr_auc=pr_auc,
    ).to_dict()
