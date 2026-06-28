import pandas as pd
import logging
from pymongo import MongoClient

logging.basicConfig(level=logging.INFO)

CSV_PATH = "data/segmented/segmented_customers.csv"


def load_data(source="mongo", limit=200000):

    # ==========================
    # TRY MONGO (NON-BLOCKING)
    # ==========================
    if source == "mongo":
        try:
            logging.info("📥 Connecting to MongoDB...")

            client = MongoClient(
                "mongodb://localhost:27017/",
                serverSelectionTimeoutMS=3000,  
                socketTimeoutMS=5000,  
                connectTimeoutMS=3000
            )

            # Force connection test
            client.admin.command("ping")

            db = client["customer_db"]
            collection = db["transactions"]

            logging.info("📊 Fetching data from Mongo (safe mode)...")

            # ==========================
            # SAFE STREAMING LOAD
            # ==========================
            cursor = collection.find({}, {"_id": 0}).batch_size(5000).limit(limit)

            data = []
            for i, doc in enumerate(cursor):
                data.append(doc)

                if i % 10000 == 0 and i > 0:
                    logging.info(f"Loaded {i} records from Mongo...")

            if len(data) == 0:
                raise Exception("Mongo returned empty dataset")

            df = pd.DataFrame(data)

            logging.info(f"✅ Mongo load complete: {df.shape}")

            return df

        except Exception as e:
            logging.warning(f"⚠️ Mongo failed → {str(e)}")

    # ==========================
    # CSV FALLBACK (INSTANT)
    # ==========================
    try:
        logging.info("📁 Loading from CSV fallback...")

        df = pd.read_csv(CSV_PATH)

        logging.info(f"✅ CSV loaded: {df.shape}")

        return df

    except Exception as e:
        logging.error(f"❌ CSV load failed: {str(e)}")
        raise ValueError("No valid data source available")