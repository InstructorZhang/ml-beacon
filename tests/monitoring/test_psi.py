import numpy as np

from app.monitoring.psi import calculate_psi


def test_calculate_psi_stable_for_identical_scores() -> None:
    reference_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    current_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)

    metrics = calculate_psi(reference_scores, current_scores, bins=5)

    assert metrics["value"] == 0.0
    assert metrics["level"] == "stable"
    assert metrics["bins"] == 5


def test_calculate_psi_handles_single_bin_reference() -> None:
    reference_scores = np.array([0.5, 0.5, 0.5], dtype=float)
    current_scores = np.array([0.2, 0.5, 0.8], dtype=float)

    metrics = calculate_psi(reference_scores, current_scores, bins=5)

    assert metrics["value"] == 0.0
    assert metrics["level"] == "stable"
    assert metrics["bins"] == 1
