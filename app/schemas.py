from pydantic import BaseModel, Field, field_validator
from typing import Optional

class TransactionInput(BaseModel):
    V1: float; V2: float; V3: float; V4: float
    V5: float; V6: float; V7: float; V8: float
    V9: float; V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(..., ge=0, description="Transaction amount in USD")
    Time: float   = Field(..., ge=0, description="Seconds elapsed since first transaction")

    @field_validator("Amount")
    @classmethod
    def amount_must_be_positive(cls, v):
        if v < 0:
            raise ValueError("Amount must be non-negative")
        return round(v, 2)

class ScoreResponse(BaseModel):
    transaction_id: int
    risk_score: float = Field(..., description="Fraud probability 0.0–1.0")
    is_fraud: bool
    risk_level: str  = Field(..., description="LOW | MEDIUM | HIGH")
    amount: float
    message: str

class TransactionRecord(BaseModel):
    id: int
    scored_at: str
    amount: float
    risk_score: float
    is_fraud: bool
    risk_level: str

class PaginatedTransactions(BaseModel):
    total: int
    page: int
    page_size: int
    results: list[TransactionRecord]

class ModelInfo(BaseModel):
    model_type: str
    roc_auc: float
    accuracy: float
    total_train_samples: int
    status: str

class UserCreate(BaseModel):
    username: str
    email: str
    password: str

class UserLogin(BaseModel):
    username: str
    password: str
