from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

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


@dataclass
class InferenceService:
    model: object
    preprocessor: object | None
    score_threshold: float

    def _frame_from_records(self, records: Iterable[dict[str, object]]) -> pd.DataFrame:
        return pd.DataFrame(records, columns=FEATURE_COLUMNS)

    def predict_scores(self, records: Iterable[dict[str, object]]) -> list[float]:
        frame = self._frame_from_records(records)

        if self.model is None:
            raise ValueError("Model is not set.")

        if (
            hasattr(self.model, "named_steps")
            and "preprocessor" in self.model.named_steps
            and "classifier" in self.model.named_steps
        ):
            # If the model is a pipeline with a preprocessor and classifier, use it directly
            probabilities = self.model.predict_proba(frame)[:, 1]
        else:
            # Transform the input frame using the preprocessor and get predicted probabilities
            transformed = self.preprocessor.transform(frame)
            probabilities = self.model.predict_proba(transformed)[:, 1]

        return [float(score) for score in probabilities]

    def classify_scores(self, scores: Iterable[float]) -> list[dict[str, object]]:
        return [
            {"score": float(score), "is_fraud": bool(score >= self.score_threshold)}
            for score in scores
        ]
