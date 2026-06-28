# src/config/database.py

from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
import os
import time
import logging

logging.basicConfig(level=logging.INFO)

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/customer_db"
)

MAX_RETRIES = 5
RETRY_DELAY = 3  # seconds


def create_db_engine():
    for attempt in range(MAX_RETRIES):
        try:
            engine = create_engine(
                DB_URL,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                pool_timeout=30,
                pool_recycle=1800
            )

            # test connection
            with engine.connect() as conn:
                conn.execute("SELECT 1")

            logging.info("✅ Database connected")
            return engine

        except OperationalError as e:
            logging.warning(f"⚠️ DB connection failed (attempt {attempt+1})")

            time.sleep(RETRY_DELAY)

    logging.error("❌ Could not connect to DB after retries")
    return None


engine = create_db_engine()