from pydantic import BaseModel, ConfigDict, Field

from app.schemas.prediction import TransactionType


class MonitoringTransaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0)
    type: TransactionType
    amount: float = Field(ge=0)
    nameOrig: str = Field(min_length=1)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    nameDest: str = Field(min_length=1)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)
    actual_is_fraud: int | None = Field(default=None, ge=0, le=1)


class MonitoringRunRequest(BaseModel):
    transactions: list[MonitoringTransaction] = Field(min_length=1)
    batch_id: str | None = None


class MonitoringRunResponse(BaseModel):
    batch_id: str
    created_at: str
    sample_size: int
    psi: dict[str, object]
    csi: dict[str, object]
    auc: dict[str, object] | None = None
    f1_score: dict[str, object] | None = None
    data_quality: dict[str, object] | None = None
    ks_score: dict[str, object] | None = None
    kurtosis: dict[str, object] | None = None
    skewness: dict[str, object] | None = None
    performance: dict[str, object] | None = None


class MonitoringHistoryResponse(BaseModel):
    runs: list[MonitoringRunResponse]
