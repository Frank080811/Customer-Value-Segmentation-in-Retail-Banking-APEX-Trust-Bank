from sqlalchemy import create_engine
import os

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@postgres:5432/customer_db"
)

engine = create_engine(DB_URL, pool_pre_ping=True)