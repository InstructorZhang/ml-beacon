import numpy as np
from sklearn.metrics import f1_score

from app.schemas.metric_stats import F1ScoreOutput


def calculate_f1_score(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> dict[str, float | str | None]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) == 0:
        score = None
    else:
        y_pred = (y_score >= threshold).astype(int)
        score = float(f1_score(y_true, y_pred, zero_division=0))
    return F1ScoreOutput(
        feature_name="isFraud",
        inference_type="output",
        f1_score=score,
    ).to_dict()
