from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class TransactionType(str, Enum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class Transaction(BaseModel):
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


class PredictionRequest(BaseModel):
    transaction: Transaction


class BatchPredictionRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1)


class PredictionResult(BaseModel):
    score: float
    is_fraud: bool


class PredictionResponse(BaseModel):
    prediction: PredictionResult


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResult]
    total_transactions: int
    fraud_predictions: int
