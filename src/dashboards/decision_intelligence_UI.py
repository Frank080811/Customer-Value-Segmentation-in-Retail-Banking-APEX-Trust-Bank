import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import mlflow
import os
import logging
import time
import numpy as np
import signal
import sys


# ---------------------------
# CONFIG
# ---------------------------
API_URL = os.getenv("API_URL", "http://api:8000")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

st.set_page_config(page_title="ApexTrust Intelligence", layout="wide")
logging.basicConfig(level=logging.INFO)

def shutdown_handler(signum, frame):
    print("Shutting down Streamlit gracefully...")
    sys.exit(0)

signal.signal(signal.SIGTERM, shutdown_handler)
signal.signal(signal.SIGINT, shutdown_handler)

# ---------------------------
# API SAFE CALL
# ---------------------------
def safe_request(url, method="GET", payload=None):
    try:
        if method == "GET":
            res = requests.get(url, timeout=5)
        else:
            res = requests.post(url, json=payload, timeout=5)

        if res.status_code == 200:
            return res.json()
        else:
            return None
    except Exception as e:
        logging.error(f"API error: {str(e)}")
        return None


# ---------------------------
# LOAD DATA (POSTGRES VIA API)
# ---------------------------
@st.cache_data(ttl=30)
def fetch_data():
    data = safe_request(f"{API_URL}/data")
    if data and "data" in data:
        return pd.DataFrame(data["data"])
    return pd.DataFrame()

df = fetch_data()

# ---------------------------
# AUTO REFRESH
# ---------------------------
refresh = st.sidebar.checkbox("🔄 Auto Refresh (5s)")

if refresh:
    st.sidebar.write("Auto-refresh ON")
    st_autorefresh(interval=5000, key="datarefresh")


# ---------------------------
# EMPTY DATA
# ---------------------------
if df.empty:
    st.warning("⚠️ No data available from API")
    st.stop()

# ---------------------------
# SEGMENT LABELS
# ---------------------------
cluster_map = {
    0: "Dormant High Spenders",
    1: "Loyal Low Value",
    2: "High Value",
    3: "Inactive"
}
df["segment"] = df["cluster"].map(cluster_map).fillna("Unknown")

# ---------------------------
# CLV
# ---------------------------
if all(col in df.columns for col in ["avg_transaction_amount", "transaction_count", "recency_days"]):
    df["CLV"] = (
        df["avg_transaction_amount"]
        * df["transaction_count"]
        * (365 / (df["recency_days"] + 1))
    )

# ---------------------------
# TIME FEATURE
# ---------------------------
if "trxdate" in df.columns:
    df["trxdate"] = pd.to_datetime(df["trxdate"], errors="coerce")
    df["month"] = df["trxdate"].dt.to_period("M").astype(str)

# ---------------------------
# SIDEBAR FILTERS
# ---------------------------
st.sidebar.title("🔎 Filters")

segments = st.sidebar.multiselect(
    "Segment",
    options=df["segment"].unique(),
    default=df["segment"].unique()
)

recency_filter = st.sidebar.slider("Recency Days", 0, 600, (0, 300))

if "recency_days" in df.columns:
    df = df[
        (df["segment"].isin(segments)) &
        (df["recency_days"].between(*recency_filter))
    ]

# ---------------------------
# HEADER
# ---------------------------
st.title("🏦 ApexTrust Customer Intelligence Platform")

# ---------------------------
# KPI LAYER
# ---------------------------
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Customers", len(df))

col2.metric(
    "Revenue",
    f"{df['total_transaction_amount'].sum():,.0f}"
    if "total_transaction_amount" in df.columns else "N/A"
)

col3.metric(
    "Avg Balance",
    f"{df['avg_account_balance'].mean():,.0f}"
    if "avg_account_balance" in df.columns else "N/A"
)

col4.metric(
    "Churn Risk",
    len(df[df["recency_days"] > 300]) if "recency_days" in df.columns else "N/A"
)

col5.metric(
    "Avg CLV",
    f"{df['CLV'].mean():,.0f}" if "CLV" in df.columns else "N/A"
)

# ---------------------------
# DOWNLOAD
# ---------------------------
st.download_button(
    "⬇ Export Data",
    df.to_csv(index=False),
    "customer_segments.csv"
)

# ---------------------------
# SEGMENT DISTRIBUTION
# ---------------------------
st.subheader("🎯 Segment Distribution")

segment_counts = (
    df["segment"]
    .value_counts()
    .rename_axis("segment")
    .reset_index(name="count")
)

fig = px.bar(
    segment_counts,
    x="segment",
    y="count",
    color="segment",
    text="count"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# BEHAVIOR ANALYSIS
# ---------------------------
if all(col in df.columns for col in ["recency_days", "total_transaction_amount", "avg_account_balance"]):

    st.subheader("🧭 Customer Behavior Analysis")

    fig_scatter = px.scatter(
        df,
        x="recency_days",
        y="total_transaction_amount",
        color="segment",
        size="avg_account_balance",
        hover_data=["CustomerID"] if "CustomerID" in df.columns else None
    )

    st.plotly_chart(fig_scatter, use_container_width=True)

# ---------------------------
# TIME SERIES
# ---------------------------
if "month" in df.columns:

    st.subheader("📈 Revenue Trend")

    trend = df.groupby("month")["total_transaction_amount"].sum().reset_index()

    fig = px.line(trend, x="month", y="total_transaction_amount", markers=True)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# CLV DISTRIBUTION
# ---------------------------
if "CLV" in df.columns:
    st.subheader("💰 Customer Lifetime Value")

    fig = px.histogram(df, x="CLV", color="segment", nbins=50)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# REAL STREAMING FROM REDIS
# ---------------------------
st.subheader("📡 Live Streaming (Real Predictions)")

stream_data = safe_request(f"{API_URL}/stream")

if stream_data and "data" in stream_data:
    stream_df = pd.DataFrame(stream_data["data"])

    if not stream_df.empty:
        st.dataframe(stream_df.tail(20))
    else:
        st.info("No streaming data yet")
else:
    st.warning("Streaming unavailable")

# ---------------------------
# REAL-TIME PREDICTION
# ---------------------------
st.subheader("⚡ Real-Time Segmentation")

with st.form("predict"):
    input_data = {
        "transaction_count": st.number_input("Transactions", 1),
        "total_transaction_amount": st.number_input("Total Amount", 100.0),
        "avg_account_balance": st.number_input("Balance", 1000.0),
        "recency_days": st.number_input("Recency", 30),
        "avg_transaction_amount": st.number_input("Avg Amount", 100.0),
        "high_value_transaction_rate": st.slider("High Value Rate", 0.0, 1.0, 0.2)
    }

    submitted = st.form_submit_button("Predict")

if submitted:
    result = safe_request(f"{API_URL}/predict", "POST", input_data)

    if result:
        st.success(f"Segment: {result['data']['segment']}")
    else:
        st.error("Prediction failed")

# ---------------------------
# MLFLOW MONITORING
# ---------------------------
st.subheader("📊 Model Monitoring")

try:
    mlflow.set_tracking_uri(MLFLOW_URI)

    runs = mlflow.search_runs(order_by=["start_time DESC"])

    if not runs.empty:
        latest = runs.iloc[0]

        st.metric("Silhouette Score", round(latest["metrics.silhouette_score"], 3))

        if "params.n_clusters" in latest:
            st.metric("Clusters", int(latest["params.n_clusters"]))

except Exception as e:
    st.warning("MLflow not reachable")
    logging.error(str(e))