# src/dashboards/decision_intelligence_UI.py

import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import mlflow
import numpy as np
import os
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

# ==========================
# CONFIG
# ==========================
API_URL = os.getenv("API_URL", "http://segmentation_api:8000")

MLFLOW_URIS = [
    os.getenv("MLFLOW_TRACKING_URI", "http://mlflow_server:5000"),
    "http://host.docker.internal:5000",
    "http://localhost:5000"
]

st.set_page_config(
    page_title="ApexTrust Intelligence",
    layout="wide",
    page_icon="🏦"
)

# ==========================
# UI STYLE (🔥 CLEAN + PRO)
# ==========================
st.markdown("""
<style>
.stApp {
    background: #0b0f19;
    color: #e5e7eb;
}

.header {
    font-size: 18px;
    font-weight: 600;
    margin-bottom: 4px;
}

.card {
    background: #111827;
    padding: 12px;
    border-radius: 10px;
    text-align: center;
    border: 1px solid #1f2937;
}

.section {
    font-size: 14px;
    margin-top: 18px;
    margin-bottom: 6px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ==========================
# SAFE API
# ==========================
def safe_request(url, method="GET", payload=None):
    try:
        if method == "GET":
            r = requests.get(url, timeout=5)
        else:
            r = requests.post(url, json=payload, timeout=5)

        if r.status_code == 200:
            return r.json()
    except:
        return None

# ==========================
# LOAD DATA
# ==========================
@st.cache_data(ttl=20)
def fetch_data():
    res = safe_request(f"{API_URL}/data")
    if res and "data" in res and len(res["data"]) > 0:
        return pd.DataFrame(res["data"])
    return pd.DataFrame()

df = fetch_data()

if df.empty:
    st.error("🚫 No data available")
    st.stop()

# ==========================
# DATA PREP
# ==========================
df["segment"] = df.get("segment", "Unknown")

df["CLV"] = (
    df["avg_transaction_amount"]
    * df["transaction_count"]
    * (365 / (df["recency_days"] + 1))
)

# ==========================
# EXECUTIVE KPIs
# ==========================
total_customers = len(df)
total_revenue = df["total_transaction_amount"].sum()
avg_balance = df["avg_account_balance"].mean()
avg_clv = df["CLV"].mean()
churn = len(df[df["recency_days"] > 300])

high_value_rev = df[df["segment"].str.contains("High", case=False)]["total_transaction_amount"].sum()
active_users = len(df[df["recency_days"] < 90])

# ==========================
# HEADER
# ==========================
st.markdown('<div class="header">🏦 ApexTrust Executive Intelligence</div>', unsafe_allow_html=True)
st.caption(f"Live • {datetime.now().strftime('%H:%M:%S')}")

# ==========================
# KPI CARDS
# ==========================
c1, c2, c3, c4, c5 = st.columns(5)

c1.markdown(f"<div class='card'>👥<br><b>{total_customers:,}</b><br>Customers</div>", unsafe_allow_html=True)
c2.markdown(f"<div class='card'>💰<br><b>{total_revenue:,.0f}</b><br>Revenue</div>", unsafe_allow_html=True)
c3.markdown(f"<div class='card'>🌟<br><b>{high_value_rev:,.0f}</b><br>High Value</div>", unsafe_allow_html=True)
c4.markdown(f"<div class='card'>🔥<br><b>{active_users}</b><br>Active</div>", unsafe_allow_html=True)
c5.markdown(f"<div class='card'>⚠️<br><b>{churn}</b><br>Churn Risk</div>", unsafe_allow_html=True)

# ==========================
# TABS
# ==========================
tab1, tab2, tab3 = st.tabs(["📊 Overview", "⚡ Prediction", "📡 Monitoring"])

# ==========================
# OVERVIEW (🔥 EXECUTIVE)
# ==========================
with tab1:

    col1, col2 = st.columns(2)

    seg = df["segment"].value_counts().reset_index()
    seg.columns = ["segment", "count"]

    fig1 = px.pie(seg, names="segment", values="count", hole=0.6)
    fig1.update_layout(height=320)
    col1.plotly_chart(fig1, use_container_width=True)

    rev = df.groupby("segment")["total_transaction_amount"].sum().reset_index()
    fig2 = px.bar(rev, x="segment", y="total_transaction_amount")
    fig2.update_layout(height=320)
    col2.plotly_chart(fig2, use_container_width=True)

    # Behavior
    fig3 = px.scatter(
        df,
        x="recency_days",
        y="total_transaction_amount",
        color="segment",
        size="avg_account_balance"
    )
    fig3.update_layout(height=320)
    st.plotly_chart(fig3, use_container_width=True)

    # ==========================
    # 🚨 ANOMALY DETECTION
    # ==========================
    st.markdown("### 🚨 Anomaly Detection")

    df["z_score"] = np.abs((df["CLV"] - df["CLV"].mean()) / df["CLV"].std())
    anomalies = df[df["z_score"] > 3]

    st.write(f"Detected anomalies: {len(anomalies)}")

    if not anomalies.empty:
        st.dataframe(anomalies.head(10))

        fig4 = px.scatter(
            anomalies,
            x="recency_days",
            y="total_transaction_amount",
            size="CLV",
            color="segment"
        )
        fig4.update_layout(height=300)
        st.plotly_chart(fig4, use_container_width=True)

# ==========================
# PREDICTION
# ==========================
with tab2:

    with st.form("predict"):
        input_data = {
            "transaction_count": st.number_input("Transactions", 1),
            "total_transaction_amount": st.number_input("Total Amount", 100.0),
            "avg_account_balance": st.number_input("Balance", 1000.0),
            "recency_days": st.number_input("Recency", 30),
            "avg_transaction_amount": st.number_input("Avg Amount", 100.0),
            "high_value_transaction_rate": st.slider("High Value Rate", 0.0, 1.0, 0.2)
        }

        submit = st.form_submit_button("Predict")

    if submit:
        res = safe_request(f"{API_URL}/predict", "POST", input_data)

        if res and res.get("status") == "success":
            st.success(f"🎯 {res['data']['segment']}")
        else:
            st.error("Prediction failed")

# ==========================
# MONITORING
# ==========================
with tab3:

    st.markdown("### 🔍 MLflow")

    connected = False
    for uri in MLFLOW_URIS:
        try:
            mlflow.set_tracking_uri(uri)
            runs = mlflow.search_runs()

            if not runs.empty:
                latest = runs.iloc[0]
                st.success(f"Connected → {uri}")
                st.metric("Silhouette Score", round(latest.get("metrics.silhouette_score", 0), 3))
                connected = True
                break
        except:
            continue

    if not connected:
        st.warning("MLflow not reachable")

    # Drift
    st.markdown("### 📉 Drift")

    drift = safe_request(f"{API_URL}/drift")

    if drift:
        drift_df = pd.DataFrame(drift).T.reset_index()
        drift_df.columns = ["Feature", "Details"]

        drift_df["p_value"] = drift_df["Details"].apply(lambda x: x["p_value"])
        drift_df["Drift"] = drift_df["Details"].apply(lambda x: x["drift_detected"])

        st.dataframe(drift_df)

        fig = px.bar(drift_df, x="Feature", y="p_value", color="Drift")
        fig.update_layout(height=280)
        st.plotly_chart(fig, use_container_width=True)

    # Stream
    st.markdown("### 📡 Live Predictions")

    stream = safe_request(f"{API_URL}/stream")

    if stream and "data" in stream:
        sdf = pd.DataFrame(stream["data"])
        st.dataframe(sdf.tail(10))