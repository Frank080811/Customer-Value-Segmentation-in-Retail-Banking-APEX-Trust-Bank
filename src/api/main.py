# main.py

from fastapi import FastAPI, HTTPException
from typing import List
import logging
from sqlalchemy import text

from src.api.schemas import CustomerInput
from src.api.inference import predict_segment
from src.pipeline.retrain import retrain_if_needed

from src.config.database import engine
from src.utils.redis_client import publish_event, consume_events

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="ApexTrust Customer Segmentation API",
    description="Real-time customer segmentation with streaming + PostgreSQL",
    version="2.0.0"
)

# ---------------------------
# HEALTH CHECK
# ---------------------------
@app.get("/")
def home():
    return {"status": "running"}

@app.get("/health")
def health():
    return {"status": "healthy"}


# ---------------------------
# FETCH DATA FROM POSTGRES
# ---------------------------
@app.get("/data")
def get_data():
    try:
        query = "SELECT * FROM customer_segments LIMIT 10000"

        with engine.connect() as conn:
            result = conn.execute(text(query))
            data = [dict(row._mapping) for row in result]

        return {"status": "success", "data": data}

    except Exception as e:
        logging.error(str(e))
        raise HTTPException(status_code=500, detail="Failed to load data")


# ---------------------------
# REAL-TIME PREDICTION + STREAM
# ---------------------------
@app.post("/predict")
def predict(customer: CustomerInput):
    try:
        result = predict_segment(customer.dict())

        # SEND TO REDIS STREAM
        publish_event({
            "input": customer.dict(),
            "prediction": result
        })

        return {"status": "success", "data": result}

    except Exception as e:
        logging.error(str(e))
        raise HTTPException(status_code=500, detail="Prediction failed")


# ---------------------------
# BATCH PREDICTION
# ---------------------------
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
        logging.error(str(e))
        raise HTTPException(status_code=500, detail="Batch prediction failed")


# ---------------------------
# REDIS STREAM ENDPOINT
# ---------------------------
@app.get("/stream")
def stream():
    try:
        events = consume_events()
        return {"data": events}
    except Exception as e:
        logging.error(str(e))
        return {"data": []}


# ---------------------------
# RETRAIN
# ---------------------------
@app.post("/retrain")
def retrain():
    try:
        retrain_if_needed()
        return {"status": "success"}
    except Exception as e:
        logging.error(str(e))
        raise HTTPException(status_code=500, detail="Retraining failed")