# src/dashboards/decision_intelligence_UI.py

import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import mlflow
import os
import logging
import numpy as np
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

# ---------------------------
# CONFIG
# ---------------------------
API_URL = os.getenv("API_URL", "http://localhost:8000")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

st.set_page_config(
    page_title="ApexTrust Intelligence",
    layout="wide",
    page_icon="🏦"
)

logging.basicConfig(level=logging.INFO)

# ---------------------------
# SAFE API CALL (RETRY)
# ---------------------------
def safe_request(url, method="GET", payload=None, retries=2):
    for _ in range(retries):
        try:
            if method == "GET":
                res = requests.get(url, timeout=4)
            else:
                res = requests.post(url, json=payload, timeout=4)

            if res.status_code == 200:
                return res.json()

        except Exception as e:
            logging.warning(f"API retry: {str(e)}")

    return None


# ---------------------------
# HEALTH CHECK
# ---------------------------
def check_api_health():
    res = safe_request(f"{API_URL}/health")
    return res if res else {"status": "down"}


# ---------------------------
# LOAD DATA
# ---------------------------
@st.cache_data(ttl=30)
def fetch_data():
    data = safe_request(f"{API_URL}/data")

    if data and "data" in data:
        df = pd.DataFrame(data["data"])
        df["last_updated"] = datetime.now()
        return df

    return pd.DataFrame()


df = fetch_data()

# ---------------------------
# SIDEBAR
# ---------------------------
st.sidebar.title("⚙️ Controls")

refresh = st.sidebar.toggle("Auto Refresh (5s)", False)

if refresh:
    st_autorefresh(interval=5000, key="refresh")

# ---------------------------
# SYSTEM STATUS
# ---------------------------
health = check_api_health()

st.sidebar.markdown("### 🟢 System Status")

st.sidebar.success(f"API: {health.get('status', 'down')}")
st.sidebar.info(f"DB: {health.get('database', 'unknown')}")
st.sidebar.info(f"Redis: {health.get('redis', 'unknown')}")

# ---------------------------
# EMPTY DATA HANDLING
# ---------------------------
if df.empty:
    st.error("🚫 No data available")
    st.stop()

# ---------------------------
# DATA CLEANING
# ---------------------------
df["segment"] = df.get("segment", "Unknown")

# CLV
if {"avg_transaction_amount", "transaction_count", "recency_days"}.issubset(df.columns):
    df["CLV"] = (
        df["avg_transaction_amount"]
        * df["transaction_count"]
        * (365 / (df["recency_days"] + 1))
    )

# ---------------------------
# FILTERS
# ---------------------------
segments = st.sidebar.multiselect(
    "Segment",
    options=df["segment"].unique(),
    default=df["segment"].unique()
)

if "recency_days" in df.columns:
    recency_filter = st.sidebar.slider("Recency", 0, 600, (0, 300))

    df = df[
        (df["segment"].isin(segments)) &
        (df["recency_days"].between(*recency_filter))
    ]

# ---------------------------
# HEADER
# ---------------------------
st.title("🏦 ApexTrust Customer Intelligence Platform")
st.caption(f"🚀 Live System | Updated: {datetime.now().strftime('%H:%M:%S')}")

# ---------------------------
# KPI LAYER
# ---------------------------
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Customers", f"{len(df):,}")
col2.metric("Revenue", f"{df['total_transaction_amount'].sum():,.0f}")
col3.metric("Avg Balance", f"{df['avg_account_balance'].mean():,.0f}")
col4.metric("Avg CLV", f"{df['CLV'].mean():,.0f}" if "CLV" in df else "N/A")
col5.metric("Churn Risk", len(df[df["recency_days"] > 300]))

# ---------------------------
# TABS
# ---------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "🧠 Intelligence", "⚡ Prediction", "📡 Monitoring"]
)

# ==========================
# OVERVIEW
# ==========================
with tab1:

    st.subheader("Segment Distribution")

    segment_counts = df["segment"].value_counts().reset_index()
    segment_counts.columns = ["segment", "count"]

    fig = px.bar(
        segment_counts,
        x="segment",
        y="count",
        color="segment",
        text="count"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Behavior")

    fig = px.scatter(
        df,
        x="recency_days",
        y="total_transaction_amount",
        color="segment",
        size="avg_account_balance",
        hover_data=df.columns
    )
    st.plotly_chart(fig, use_container_width=True)

    if "CLV" in df:
        st.subheader("CLV Distribution")
        fig = px.histogram(df, x="CLV", color="segment", nbins=50)
        st.plotly_chart(fig, use_container_width=True)

# ==========================
# INTELLIGENCE
# ==========================
with tab2:

    high_value = df[df["segment"].str.contains("High", case=False)]
    inactive = df[df["segment"].str.contains("Inactive", case=False)]

    colA, colB = st.columns(2)

    colA.success(f"High Value: {len(high_value)}")
    colB.warning(f"Inactive: {len(inactive)}")

    st.subheader("Revenue by Segment")

    rev = df.groupby("segment")["total_transaction_amount"].sum().reset_index()

    fig = px.pie(rev, names="segment", values="total_transaction_amount")
    st.plotly_chart(fig, use_container_width=True)

    if "CLV" in df:
        st.subheader("Top Customers")
        st.dataframe(df.nlargest(10, "CLV"))

# ==========================
# PREDICTION
# ==========================
with tab3:

    st.subheader("Real-Time Prediction")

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

# ==========================
# MONITORING
# ==========================
with tab4:

    st.subheader("Model Monitoring")

    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        runs = mlflow.search_runs(order_by=["start_time DESC"])

        if not runs.empty:
            latest = runs.iloc[0]

            st.metric("Silhouette Score", round(latest.get("metrics.silhouette_score", 0), 3))

    except Exception:
        st.warning("MLflow not available")

    st.subheader("Live Stream")

    stream_data = safe_request(f"{API_URL}/stream")

    if stream_data and "data" in stream_data:

        stream_df = pd.DataFrame(stream_data["data"])

        if not stream_df.empty:
            st.dataframe(stream_df.tail(20))

            if "prediction" in stream_df.columns:
                pred_df = pd.json_normalize(stream_df["prediction"])

                if "segment" in pred_df.columns:
                    live_counts = pred_df["segment"].value_counts().reset_index()
                    live_counts.columns = ["segment", "count"]

                    fig = px.bar(
                        live_counts,
                        x="segment",
                        y="count",
                        title="Live Segment Distribution"
                    )
                    st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No streaming data")