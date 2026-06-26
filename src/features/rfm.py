import pandas as pd


def compute_rfm(df):

    rfm = df[[
        "CustomerID",
        "recency_days",
        "transaction_count",
        "total_transaction_amount"
    ]].copy()

    rfm.rename(columns={
        "recency_days": "Recency",
        "transaction_count": "Frequency",
        "total_transaction_amount": "Monetary"
    }, inplace=True)

    # ==========================
    # ROBUST SCORING (FIX EDGE CASES)
    # ==========================
    rfm["R_Score"] = pd.qcut(
        rfm["Recency"].rank(method="first"),
        5,
        labels=[5, 4, 3, 2, 1],
        duplicates="drop"
    )

    rfm["F_Score"] = pd.qcut(
        rfm["Frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5],
        duplicates="drop"
    )

    rfm["M_Score"] = pd.qcut(
        rfm["Monetary"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5],
        duplicates="drop"
    )

    rfm["RFM_Total"] = (
        rfm["R_Score"].astype(int) +
        rfm["F_Score"].astype(int) +
        rfm["M_Score"].astype(int)
    )

    return rfm