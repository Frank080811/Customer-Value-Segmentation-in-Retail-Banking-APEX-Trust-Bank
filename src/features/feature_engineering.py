import pandas as pd
import numpy as np


def build_features(df):

    df["trxdate"] = pd.to_datetime(df["trxdate"])

    snapshot_date = df["trxdate"].max()

    # ==========================
    # CORE CUSTOMER AGGREGATION
    # ==========================
    customer_df = df.groupby("CustomerID").agg(
        transaction_count=("TransactionID", "count"),
        total_transaction_amount=("amount", "sum"),
        avg_transaction_amount=("amount", "mean"),
        median_transaction_amount=("amount", "median"),
        max_transaction_amount=("amount", "max"),
        min_transaction_amount=("amount", "min"),
        transaction_amount_std=("amount", "std"),
        avg_account_balance=("balance", "mean"),
        max_account_balance=("balance", "max"),
        account_balance_std=("balance", "std"),
        first_transaction_date=("trxdate", "min"),
        last_transaction_date=("trxdate", "max"),
    ).reset_index()

    # Fill std NaNs
    customer_df["transaction_amount_std"] = customer_df["transaction_amount_std"].fillna(0)
    customer_df["account_balance_std"] = customer_df["account_balance_std"].fillna(0)

    # ==========================
    # TIME FEATURES
    # ==========================
    customer_df["customer_lifetime_days"] = (
        customer_df["last_transaction_date"] - customer_df["first_transaction_date"]
    ).dt.days

    customer_df["recency_days"] = (
        snapshot_date - customer_df["last_transaction_date"]
    ).dt.days

    customer_df["avg_days_between_transactions"] = np.where(
        customer_df["transaction_count"] > 1,
        customer_df["customer_lifetime_days"] / (customer_df["transaction_count"] - 1),
        customer_df["customer_lifetime_days"]
    )

    # ==========================
    # BEHAVIOR FEATURES
    # ==========================
    customer_df["spending_intensity"] = (
        customer_df["total_transaction_amount"] / (customer_df["transaction_count"] + 1)
    )

    customer_df["balance_utilization"] = (
        customer_df["total_transaction_amount"] / (customer_df["avg_account_balance"] + 1)
    )

    customer_df["high_value_ratio"] = (
        customer_df["max_transaction_amount"] / (customer_df["avg_transaction_amount"] + 1)
    )

    customer_df["transaction_frequency"] = customer_df["transaction_count"] / (customer_df["recency_days"] + 1)

    customer_df["avg_balance_to_spend_ratio"] = (
        customer_df["avg_account_balance"] / (customer_df["avg_transaction_amount"] + 1)
    )

    customer_df["spending_consistency"] = (
        customer_df["transaction_amount_std"] / (customer_df["avg_transaction_amount"] + 1)
    )

    # Drop dates
    customer_df = customer_df.drop(
        columns=["first_transaction_date", "last_transaction_date"]
    )

    return customer_df


# ==========================
# LOG TRANSFORM
# ==========================
def log_transform(df):

    for col in df.columns:
        if col != "CustomerID":
            df[col + "_log"] = np.log1p(df[col])

    return df


# ==========================
# FEATURE SELECTION
# ==========================
def select_features(df):

    features = [
        "transaction_count_log",
        "total_transaction_amount_log",
        "avg_account_balance_log",
        "recency_days_log",
        "avg_transaction_amount_log",
        "transaction_frequency_log",
        "avg_balance_to_spend_ratio_log",
        "spending_intensity_log",
        "high_value_ratio_log"
    ]


    return df[features]