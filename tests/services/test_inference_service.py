import numpy as np
import pytest

from app.services.inference_service import FEATURE_COLUMNS, InferenceService


class PipelineModel:
    def __init__(self) -> None:
        self.named_steps = {"preprocessor": object(), "classifier": object()}
        self.last_input = None

    def predict_proba(self, frame):
        self.last_input = frame
        return np.array([[0.2, 0.8], [0.7, 0.3]], dtype=float)


class PlainModel:
    def __init__(self) -> None:
        self.last_input = None

    def predict_proba(self, data):
        self.last_input = data
        return np.array([[0.9, 0.1], [0.1, 0.9]], dtype=float)


class DummyPreprocessor:
    def __init__(self) -> None:
        self.last_input = None

    def transform(self, frame):
        self.last_input = frame
        return np.array([[1.0, 2.0], [3.0, 4.0]], dtype=float)


def _records() -> list[dict[str, object]]:
    base = {
        "step": 1,
        "type": "PAYMENT",
        "amount": 10.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 90.0,
        "nameDest": "M1",
        "oldbalanceDest": 50.0,
        "newbalanceDest": 60.0,
    }
    return [base, {**base, "step": 2, "amount": 25.0}]


def test_predict_scores_uses_pipeline_model_directly() -> None:
    model = PipelineModel()
    service = InferenceService(
        model=model, preprocessor=DummyPreprocessor(), score_threshold=0.5
    )

    scores = service.predict_scores(_records())

    assert scores == [0.8, 0.3]
    assert list(model.last_input.columns) == FEATURE_COLUMNS


def test_predict_scores_uses_external_preprocessor_when_provided() -> None:
    model = PlainModel()
    preprocessor = DummyPreprocessor()
    service = InferenceService(
        model=model, preprocessor=preprocessor, score_threshold=0.5
    )

    scores = service.predict_scores(_records())

    assert scores == [0.1, 0.9]
    assert list(preprocessor.last_input.columns) == FEATURE_COLUMNS
    assert model.last_input.shape == (2, 2)


def test_predict_scores_without_preprocessor_raises_attribute_error() -> None:
    model = PlainModel()
    service = InferenceService(model=model, preprocessor=None, score_threshold=0.5)

    with pytest.raises(
        AttributeError, match="'NoneType' object has no attribute 'transform'"
    ):
        service.predict_scores(_records())


def test_predict_scores_raises_when_model_is_not_set() -> None:
    service = InferenceService(
        model=None, preprocessor=DummyPreprocessor(), score_threshold=0.5
    )

    with pytest.raises(ValueError, match="Model is not set."):
        service.predict_scores(_records())


def test_classify_scores_uses_threshold() -> None:
    service = InferenceService(
        model=PlainModel(), preprocessor=None, score_threshold=0.7
    )

    predictions = service.classify_scores([0.2, 0.7, 0.9])

    assert predictions == [
        {"score": 0.2, "is_fraud": False},
        {"score": 0.7, "is_fraud": True},
        {"score": 0.9, "is_fraud": True},
    ]
