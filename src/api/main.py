from fastapi import FastAPI
from typing import List
import logging
from sqlalchemy import text
from fastapi.responses import JSONResponse
import pandas as pd
import os
import uuid
from datetime import datetime
import time
import threading

from kafka.admin import KafkaAdminClient, NewTopic

from src.api.schemas import CustomerInput
from src.api.inference import predict_segment
from src.pipeline.retrain import retrain_if_needed
from src.config.database import get_engine
from src.utils.redis_client import publish_event, consume_events, redis_client
from src.config.db_init import create_tables
from src.api.monitoring import compute_drift

logging.basicConfig(level=logging.INFO)

# KAFKA CONFIG
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "predictions")

app = FastAPI(
    title="ApexTrust Customer Segmentation API",
    description="Real-time customer segmentation with streaming + PostgreSQL + Kafka",
    version="2.3.0"
)

# ==========================================
# GLOBAL ERROR HANDLER
# ==========================================
@app.middleware("http")
async def catch_exceptions(request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        logging.error(f"❌ Global error: {str(e)}")
        return JSONResponse(
            status_code=200,
            content={"status": "error", "message": "Internal server error", "data": []}
        )

# ==========================================
# KAFKA SAFE TOPIC CREATION
# ==========================================
def create_kafka_topic():

    for i in range(10):
        try:
            admin = KafkaAdminClient(bootstrap_servers=KAFKA_BROKER)

            topic = NewTopic(
                name=KAFKA_TOPIC,
                num_partitions=1,
                replication_factor=1
            )

            admin.create_topics([topic], validate_only=False)

            logging.info(f"✅ Kafka topic ready: {KAFKA_TOPIC}")
            return

        except Exception as e:
            logging.warning(f"⚠️ Kafka not ready (attempt {i+1}): {e}")
            time.sleep(5)

    logging.error("❌ Kafka topic creation failed after retries")

# ==========================================
# STARTUP
# ==========================================
@app.on_event("startup")
def startup_event():
    create_tables()

    # 🚀 RUN KAFKA INIT IN BACKGROUND (NON-BLOCKING)
    def kafka_init():
        try:
            create_kafka_topic()
        except Exception as e:
            logging.warning(f"⚠️ Kafka init skipped: {e}")

    threading.Thread(target=kafka_init, daemon=True).start()

# ==========================================
# HEALTH CHECK
# ==========================================
@app.get("/health")
def health():
    db_status = "down"

    try:
        engine = get_engine()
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
# DRIFT
# ==========================================
@app.get("/drift")
def drift():
    try:
        return compute_drift()
    except Exception as e:
        return {"status": "error", "message": str(e)}

# ==========================================
# DATA ENDPOINT
# ==========================================
CSV_PATH = "data/segmented/segmented_customers.csv"

@app.get("/data")
def get_data():
    try:
        engine = get_engine()

        if engine:
            with engine.connect() as conn:
                result = conn.execute(text("SELECT * FROM customer_segments LIMIT 10000"))
                data = [dict(row._mapping) for row in result]

            if data:
                logging.info("✅ Data loaded from PostgreSQL")
                return {"status": "success", "data": data}

        raise Exception("DB empty")

    except Exception as e:
        logging.warning(f"⚠️ DB fallback: {e}")

        if os.path.exists(CSV_PATH):
            df = pd.read_csv(CSV_PATH)
            return {"status": "fallback", "data": df.to_dict("records")}

        return {"status": "error", "data": []}

# ==========================================
# PREDICT
# ==========================================
@app.post("/predict")
def predict(customer: CustomerInput):

    try:
        data = customer.dict()

        result = predict_segment(data)

        request_id = str(uuid.uuid4())
        timestamp = datetime.utcnow()

        # REDIS STREAM
        publish_event({
            "request_id": request_id,
            "timestamp": str(timestamp),
            "input": data,
            "prediction": result
        })

        # KAFKA STREAM (SAFE)
        try:
            from src.utils.kafka_producer import send_event

            send_event({
                "request_id": request_id,
                "timestamp": str(timestamp),
                "input": data,
                "prediction": result
            })

        except Exception as e:
            logging.warning(f"⚠️ Kafka send failed: {e}")

        # POSTGRES LOGGING
        try:
            engine = get_engine()

            if engine:
                pd.DataFrame([{
                    "request_id": request_id,
                    "timestamp": timestamp,
                    "cluster": result["cluster"],
                    "segment": result["segment"],
                    **data
                }]).to_sql(
                    "prediction_logs",
                    engine,
                    if_exists="append",
                    index=False
                )

                logging.info(f"✅ Prediction logged: {request_id}")

        except Exception as e:
            logging.warning(f"⚠️ DB log failed: {e}")

        return {
            "status": "success",
            "request_id": request_id,
            "data": result
        }

    except Exception as e:
        logging.error(f"❌ Prediction error: {e}")
        return {"status": "error", "data": {}}

# ==========================================
# STREAM
# ==========================================
@app.get("/stream")
def stream():
    try:
        return {"data": consume_events()}
    except:
        return {"data": []}

# ==========================================
# BATCH
# ==========================================
@app.post("/batch_predict")
def batch_predict(customers: List[CustomerInput]):
    try:
        results = [predict_segment(c.dict()) for c in customers]
        return {"status": "success", "count": len(results), "data": results}
    except Exception as e:
        logging.error(f"Batch error: {e}")
        return {"status": "error", "data": []}

# ==========================================
# RETRAIN
# ==========================================
@app.post("/retrain")
def retrain():
    try:
        retrain_if_needed()
        return {"status": "success"}
    except Exception as e:
        logging.error(f"Retrain error: {e}")
        return {"status": "error"}