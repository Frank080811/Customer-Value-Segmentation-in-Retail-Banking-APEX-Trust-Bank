import pandas as pd
import numpy as np


def build_features(df):

    df["trxdate"] = pd.to_datetime(df["trxdate"])
    snapshot_date = df["trxdate"].max()

    # ==========================
    # CUSTOMER AGGREGATION
    # ==========================
    customer_df = df.groupby("CustomerID").agg(
        transaction_count=("TransactionID", "count"),
        total_transaction_amount=("amount", "sum"),
        avg_transaction_amount=("amount", "mean"),
        avg_account_balance=("balance", "mean"),
        max_transaction_amount=("amount", "max"),
        transaction_amount_std=("amount", "std"),
        first_transaction_date=("trxdate", "min"),
        last_transaction_date=("trxdate", "max"),
    ).reset_index()

    customer_df["transaction_amount_std"] = customer_df["transaction_amount_std"].fillna(0)

    # ==========================
    # TIME FEATURES
    # ==========================
    customer_df["recency_days"] = (
        snapshot_date - customer_df["last_transaction_date"]
    ).dt.days

    customer_df["tenure_days"] = (
        customer_df["last_transaction_date"] - customer_df["first_transaction_date"]
    ).dt.days + 1

    # ==========================
    # FEATURES
    # ==========================
    customer_df["transaction_frequency"] = (
        customer_df["transaction_count"] / customer_df["tenure_days"]
    )

    customer_df["spending_intensity"] = (
        customer_df["total_transaction_amount"] / (customer_df["transaction_count"] + 1)
    )

    customer_df["balance_to_spend_ratio"] = (
        customer_df["avg_account_balance"] / (customer_df["total_transaction_amount"] + 1)
    )

    customer_df["high_value_ratio"] = (
        customer_df["max_transaction_amount"] / (customer_df["avg_transaction_amount"] + 1)
    )

    customer_df["value_score"] = (
        customer_df["total_transaction_amount"] *
        customer_df["transaction_frequency"]
    )

    # Drop raw dates
    customer_df = customer_df.drop(
        columns=["first_transaction_date", "last_transaction_date"]
    )

    return customer_df


# ==========================
# ❌ REMOVE LOG TRANSFORM (FIX)
# ==========================
def log_transform(df):
    return df  # NO transformation


# ==========================
# ✅ FINAL FEATURE SET
# ==========================
def select_features(df):

    features = [
        "transaction_count",
        "total_transaction_amount",
        "avg_transaction_amount",
        "avg_account_balance",
        "recency_days",
        "transaction_frequency",
        "spending_intensity",
        "balance_to_spend_ratio",
        "high_value_ratio",
        "value_score"
    ]

    return df[features]