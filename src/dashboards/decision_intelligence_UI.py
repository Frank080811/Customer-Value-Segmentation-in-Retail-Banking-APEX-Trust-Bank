# src/dashboard/decision_intelligence_UI.py

import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import mlflow
import os
import logging
import numpy as np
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
# API SAFE CALL
# ---------------------------
def safe_request(url, method="GET", payload=None):
    try:
        if method == "GET":
            res = requests.get(url, timeout=5)
        else:
            res = requests.post(url, json=payload, timeout=5)

        return res.json() if res.status_code == 200 else None
    except Exception as e:
        logging.error(f"API error: {str(e)}")
        return None

# ---------------------------
# LOAD DATA
# ---------------------------
@st.cache_data(ttl=30)
def fetch_data():
    data = safe_request(f"{API_URL}/data")
    if data and "data" in data:
        return pd.DataFrame(data["data"])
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
# EMPTY DATA
# ---------------------------
if df.empty:
    st.error("🚫 No data available from API")
    st.stop()

# ---------------------------
# SEGMENT LABELS
# ---------------------------
df["segment"] = df.get("segment", "Unknown")

# ---------------------------
# CLV
# ---------------------------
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
st.caption("Production Decision Intelligence Dashboard")

# ---------------------------
# KPI LAYER
# ---------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Customers", f"{len(df):,}")
col2.metric("Revenue", f"{df['total_transaction_amount'].sum():,.0f}")
col3.metric("Avg Balance", f"{df['avg_account_balance'].mean():,.0f}")
col4.metric("Avg CLV", f"{df['CLV'].mean():,.0f}" if "CLV" in df else "N/A")

# ---------------------------
# TABS (MODERN UI)
# ---------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "🧠 Intelligence", "⚡ Prediction", "📡 Monitoring"]
)

# ==========================
# TAB 1: OVERVIEW
# ==========================
with tab1:

    st.subheader("Segment Distribution")

    fig = px.bar(
        df["segment"].value_counts().reset_index(),
        x="index",
        y="segment",
        color="index",
        text="segment"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Behavior")

    fig = px.scatter(
        df,
        x="recency_days",
        y="total_transaction_amount",
        color="segment",
        size="avg_account_balance",
        hover_data=["CustomerID"] if "CustomerID" in df else None
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================
# TAB 2: INTELLIGENCE
# ==========================
with tab2:

    st.subheader("🧠 Business Insights")

    high_value = df[df["segment"].str.contains("High")]
    inactive = df[df["segment"].str.contains("Inactive")]

    st.success(f"💰 High Value Customers: {len(high_value)}")
    st.warning(f"⚠️ Inactive Customers: {len(inactive)}")

    if not high_value.empty:
        st.info("👉 Focus on retention strategies for high-value customers")

    if not inactive.empty:
        st.error("👉 Reactivation campaign needed for inactive customers")

    st.subheader("Top Customers")

    if "CLV" in df:
        st.dataframe(df.nlargest(10, "CLV"))

# ==========================
# TAB 3: PREDICTION
# ==========================
with tab3:

    st.subheader("⚡ Real-Time Prediction")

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
            st.success(f"🎯 Segment: {result['data']['segment']}")
        else:
            st.error("Prediction failed")

# ==========================
# TAB 4: MONITORING
# ==========================
with tab4:

    st.subheader("📡 Model Monitoring")

    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        runs = mlflow.search_runs(order_by=["start_time DESC"])

        if not runs.empty:
            latest = runs.iloc[0]

            st.metric("Silhouette Score", round(latest["metrics.silhouette_score"], 3))

            if "params.n_clusters" in latest:
                st.metric("Clusters", int(latest["params.n_clusters"]))

    except:
        st.warning("MLflow not reachable")

    st.subheader("Live Streaming")

    stream_data = safe_request(f"{API_URL}/stream")

    if stream_data and "data" in stream_data:
        st.dataframe(pd.DataFrame(stream_data["data"]).tail(20))
    else:
        st.info("No streaming data")