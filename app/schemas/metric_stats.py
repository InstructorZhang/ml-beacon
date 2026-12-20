from dataclasses import dataclass


@dataclass
class BaseMetricOutput:
    feature_name: str
    inference_type: str | None = None  # "output" or "input"

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class AUCOutput(BaseMetricOutput):
    roc_auc: float | None = None
    pr_auc: float | None = None
    roc_auc_threshold: float | None = None
    pr_auc_threshold: float | None = None


@dataclass
class CSIOutput(BaseMetricOutput):
    csi: float | None = None


@dataclass
class PSIOutput(BaseMetricOutput):
    psi: float | None = None


@dataclass
class KSScoreOutput(BaseMetricOutput):
    ks_score: float | None = None


@dataclass
class KurtosisOutput(BaseMetricOutput):
    kurtosis: float | None = None


@dataclass
class SkewnessOutput(BaseMetricOutput):
    skewness: float | None = None


@dataclass
class F1ScoreOutput(BaseMetricOutput):
    f1_score: float | None = None


@dataclass
class DQMetricOutput(BaseMetricOutput):
    missing_rate: float | None = None
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    std: float | None = None
    distinct_count: float | None = None
