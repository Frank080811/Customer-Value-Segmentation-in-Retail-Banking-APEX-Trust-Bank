# src/api/schemas.py

from pydantic import BaseModel, Field, field_validator, ConfigDict


class CustomerInput(BaseModel):
    transaction_count: float = Field(..., gt=0, example=10)
    total_transaction_amount: float = Field(..., ge=0, example=2000)
    avg_account_balance: float = Field(..., ge=0, example=5000)
    recency_days: float = Field(..., ge=0, example=30)
    avg_transaction_amount: float = Field(..., ge=0, example=200)
    high_value_transaction_rate: float = Field(..., ge=0, le=1, example=0.3)

    # ==========================================
    # FIX Pydantic WARNING
    # ==========================================
    model_config = ConfigDict(
        protected_namespaces=()
    )

    # ==========================================
    # VALIDATORS
    # ==========================================
    @field_validator(
        "transaction_count",
        "total_transaction_amount",
        "avg_account_balance",
        "recency_days",
        "avg_transaction_amount"
    )
    @classmethod
    def no_negative_values(cls, v):
        if v < 0:
            raise ValueError("Value cannot be negative")
        return v

    @field_validator("high_value_transaction_rate")
    @classmethod
    def valid_ratio(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Must be between 0 and 1")
        return v

    # ==========================================
    # API DOC
    # ==========================================
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "transaction_count": 10,
                "total_transaction_amount": 2000,
                "avg_account_balance": 5000,
                "recency_days": 30,
                "avg_transaction_amount": 200,
                "high_value_transaction_rate": 0.3
            }
        }
    )