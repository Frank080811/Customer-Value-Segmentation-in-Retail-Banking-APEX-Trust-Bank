import pandas as pd
from pymongo import MongoClient
from sqlalchemy import create_engine
import certifi
import logging
import os

from src.config.settings import (
    MONGO_URI,
    DATABASE_NAME,
    COLLECTION_NAME,
    DATA_PATH,
)

logging.basicConfig(level=logging.INFO)


# ---------------------------
# LOAD DATA FUNCTION
# ---------------------------
def load_data(source="csv"):

    try:
        # ==========================
        # MONGODB (TRAINING SOURCE)
        # ==========================
        if source == "mongo":

            if not MONGO_URI:
                raise ValueError("❌ MONGO_URI not set in environment")

            logging.info("📥 Loading data from MongoDB...")

            client = MongoClient(
                MONGO_URI,
                tls=True,
                tlsCAFile=certifi.where()
            )

            db = client[DATABASE_NAME]
            collection = db[COLLECTION_NAME]

            data = list(collection.find())

            if not data:
                raise ValueError("⚠️ No data found in MongoDB collection")

            df = pd.DataFrame(data)

            logging.info(f"✅ Loaded {len(df)} records from MongoDB")

            return df

        # ==========================
        # CSV (FALLBACK / LOCAL TEST)
        # ==========================
        elif source == "csv":

            if not DATA_PATH or not os.path.exists(DATA_PATH):
                raise ValueError("❌ DATA_PATH not found")

            logging.info("📥 Loading data from CSV...")

            df = pd.read_csv(DATA_PATH)

            logging.info(f"✅ Loaded {len(df)} records from CSV")

            return df

        else:
            raise ValueError("❌ Unsupported data source")

    except Exception as e:
        logging.error(f"❌ Data loading failed: {str(e)}")
        raise