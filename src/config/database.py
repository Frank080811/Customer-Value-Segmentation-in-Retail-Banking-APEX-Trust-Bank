# src/config/database.py

from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
import os
import time
import logging

logging.basicConfig(level=logging.INFO)

# ==========================================
# CONFIG
# ==========================================
DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/customer_db"
)

MAX_RETRIES = int(os.getenv("DB_MAX_RETRIES", 5))
RETRY_DELAY = int(os.getenv("DB_RETRY_DELAY", 3))


# ==========================================
# CREATE ENGINE WITH RETRY
# ==========================================
def create_db_engine():

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logging.info(f"🔌 Attempting DB connection ({attempt}/{MAX_RETRIES})")

            engine = create_engine(
                DB_URL,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                pool_timeout=30,
                pool_recycle=1800
            )

            # ✅ SQLAlchemy
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            logging.info("✅ Database connected successfully")
            return engine

        except Exception as e:
            logging.warning(f"⚠️ DB connection failed (attempt {attempt}): {str(e)}")

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

    logging.error("❌ Could not connect to DB after retries")

    # 🔥 DO NOT CRASH APP → return None
    return None


# ==========================================
# HEALTH CHECK FUNCTION
# ==========================================
def check_db_connection(engine):
    try:
        if engine is None:
            return False

        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))

        return True

    except Exception:
        return False


# ==========================================
# AUTO RECONNECT (FOR RUNTIME FAILURES)
# ==========================================
def get_engine():
    global engine

    if engine is None or not check_db_connection(engine):
        logging.warning("⚠️ Reconnecting to database...")
        engine = create_db_engine()

    return engine


# ==========================================
# INIT ENGINE (SAFE)
# ==========================================
engine = create_db_engine()