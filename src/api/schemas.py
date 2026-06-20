from pydantic import BaseModel

class CustomerInput(BaseModel):
    transaction_count: float
    total_transaction_amount: float
    avg_account_balance: float
    recency_days: float
    avg_transaction_amount: float
    high_value_transaction_rate: float