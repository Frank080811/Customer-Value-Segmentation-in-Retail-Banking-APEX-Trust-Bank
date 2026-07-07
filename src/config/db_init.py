# src/config/db_init.py

import logging
from sqlalchemy import text
from src.config.database import get_engine

logging.basicConfig(level=logging.INFO)


def create_tables():
    engine = get_engine()

    if engine is None:
        logging.error("❌ DB engine not available")
        return

    try:
        with engine.begin() as conn:  # ✅ auto commit transaction

            logging.info("📦 Creating tables if not exists...")

            # ==========================
            # PREDICTION LOGS TABLE
            # ==========================
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id SERIAL PRIMARY KEY,
                    request_id VARCHAR(50),
                    timestamp TIMESTAMP,
                    cluster INTEGER,
                    segment VARCHAR(50),

                    transaction_count FLOAT,
                    total_transaction_amount FLOAT,
                    avg_account_balance FLOAT,
                    recency_days FLOAT,
                    avg_transaction_amount FLOAT,
                    high_value_transaction_rate FLOAT
                );
            """))

            # ==========================
            # DRIFT LOGS TABLE
            # ==========================
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS drift_logs (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMP,
                    feature VARCHAR(50),
                    p_value FLOAT,
                    drift_detected BOOLEAN
                );
            """))

            logging.info("✅ Tables ready")

    except Exception as e:
        logging.error(f"❌ Table creation failed: {e}")