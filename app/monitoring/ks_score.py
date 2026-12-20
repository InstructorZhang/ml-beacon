import numpy as np

from app.schemas.metric_stats import KSScoreOutput


def _empirical_cdf(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    sorted_values = np.sort(values)
    return np.searchsorted(sorted_values, points, side="right") / max(
        len(sorted_values), 1
    )


def _ks_statistic(
    positive_scores: np.ndarray, negative_scores: np.ndarray
) -> float | None:
    if len(positive_scores) == 0 or len(negative_scores) == 0:
        return None

    all_points = np.sort(np.unique(np.concatenate([positive_scores, negative_scores])))
    positive_cdf = _empirical_cdf(positive_scores, all_points)
    negative_cdf = _empirical_cdf(negative_scores, all_points)
    return float(np.max(np.abs(positive_cdf - negative_cdf)))


def calculate_ks_score(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float | str | None]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    positive_scores = y_score[y_true == 1]
    negative_scores = y_score[y_true == 0]

    return KSScoreOutput(
        feature_name="isFraud",
        inference_type="output",
        ks_score=_ks_statistic(positive_scores, negative_scores),
    ).to_dict()
