import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:

    logging.info("Starting preprocessing")

    df = df.drop(columns=["_id"], errors="ignore")
    df = df.drop_duplicates()

    # Rename columns to standard format
    df = df.rename(
        columns={
            "TransactionDate": "trxdate",
            "TransactionAmount": "amount",
            "CustAccountBalance": "balance",
        }
    )

    df = handle_missing(df)
    df = fix_dtypes(df)
    df = clip_outliers(df)

    logging.info(f"Final shape: {df.shape}")

    return df


def handle_missing(df):
    num_cols = df.select_dtypes(include=["float64", "int64"]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")

    return df


def fix_dtypes(df):
    if "trxdate" in df.columns:
        df["trxdate"] = pd.to_datetime(df["trxdate"], errors="coerce")
    return df


def clip_outliers(df):

    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns

    for col in numeric_cols:
        Q1 = df[col].quantile(0.01)
        Q3 = df[col].quantile(0.99)
        df[col] = df[col].clip(Q1, Q3)

    return df