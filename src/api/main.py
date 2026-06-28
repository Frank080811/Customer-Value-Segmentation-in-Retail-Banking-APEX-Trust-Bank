from fastapi import FastAPI
from typing import List
import logging
from sqlalchemy import text
from fastapi.responses import JSONResponse
import pandas as pd
import os

from src.api.schemas import CustomerInput
from src.api.inference import predict_segment
from src.pipeline.retrain import retrain_if_needed
from src.config.database import engine
from src.utils.redis_client import publish_event, consume_events, redis_client

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="ApexTrust Customer Segmentation API",
    description="Real-time customer segmentation with streaming + PostgreSQL",
    version="2.0.0"
)

# ==========================================
# 🔥 GLOBAL ERROR HANDLER
# ==========================================
@app.middleware("http")
async def catch_exceptions(request, call_next):
    try:
        return await call_next(request)

    except Exception as e:
        logging.error(f"❌ Global error: {str(e)}")

        return JSONResponse(
            status_code=200,
            content={
                "status": "error",
                "message": "Internal server error",
                "data": []
            }
        )


# ==========================================
# HEALTH CHECK
# ==========================================
@app.get("/health")
def health():
    db_status = "down"

    try:
        if engine:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            db_status = "up"
    except:
        pass

    return {
        "status": "healthy",
        "database": db_status,
        "redis": "up" if redis_client else "down"
    }


# ==========================================
# DATA ENDPOINT (DB → CSV FALLBACK)
# ==========================================
CSV_PATH = "data/segmented/segmented_customers.csv"


@app.get("/data")
def get_data():
    try:
        if engine:
            query = "SELECT * FROM customer_segments LIMIT 10000"

            with engine.connect() as conn:
                result = conn.execute(text(query))
                data = [dict(row._mapping) for row in result]

            if len(data) > 0:
                logging.info("✅ Data loaded from PostgreSQL")
                return {"status": "success", "data": data}

        raise Exception("DB unavailable or empty")

    except Exception as e:
        logging.warning(f"⚠️ DB failed → CSV fallback: {str(e)}")

        if os.path.exists(CSV_PATH):
            df = pd.read_csv(CSV_PATH)

            return {
                "status": "fallback",
                "data": df.to_dict(orient="records")
            }

        return {"status": "error", "data": []}


# ==========================================
# REAL-TIME PREDICTION
# ==========================================
@app.post("/predict")
def predict(customer: CustomerInput):
    try:
        result = predict_segment(customer.dict())

        publish_event({
            "input": customer.dict(),
            "prediction": result
        })

        return {"status": "success", "data": result}

    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")

        return {
            "status": "error",
            "message": "Prediction failed",
            "data": {}
        }


# ==========================================
# BATCH PREDICTION
# ==========================================
@app.post("/batch_predict")
def batch_predict(customers: List[CustomerInput]):
    try:
        results = [predict_segment(c.dict()) for c in customers]

        return {
            "status": "success",
            "count": len(results),
            "data": results
        }

    except Exception as e:
        logging.error(f"Batch error: {str(e)}")

        return {
            "status": "error",
            "data": []
        }


# ==========================================
# REDIS STREAM
# ==========================================
@app.get("/stream")
def stream():
    try:
        return {"data": consume_events()}
    except:
        return {"data": []}


# ==========================================
# RETRAIN
# ==========================================
@app.post("/retrain")
def retrain():
    try:
        retrain_if_needed()
        return {"status": "success"}
    except Exception as e:
        logging.error(f"Retrain error: {str(e)}")

        return {"status": "error"}