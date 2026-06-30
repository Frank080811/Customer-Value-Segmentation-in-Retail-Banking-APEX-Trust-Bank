import pandas as pd
import logging
from pymongo import MongoClient
import certifi

logging.basicConfig(level=logging.INFO)

CSV_PATH = "data/segmented/segmented_customers.csv"

# ==========================================
# CORRECT MONGO CONFIG
# ==========================================
MONGO_URI = "mongodb+srv://Amdari_March_2026:yerhiCe1GAcF11KF@cluster0.fxyfgqy.mongodb.net/?retryWrites=true&w=majority"

DATABASE_NAME = "Apex_trust_customer_transactions"
COLLECTION_NAME = "Apex_Customer"


def load_data(source="mongo", limit=200000):

    # ==========================
    # TRY MONGO (WITH SSL FIX)
    # ==========================
    if source == "mongo":
        try:
            logging.info("📥 Connecting to MongoDB Atlas (SSL fixed)...")

            client = MongoClient(
                MONGO_URI,
                tls=True,
                tlsCAFile=certifi.where(),  
                serverSelectionTimeoutMS=5000,
                socketTimeoutMS=10000,
                connectTimeoutMS=5000
            )

            # Force connection test
            client.admin.command("ping")

            logging.info("✅ MongoDB Atlas connected")

            db = client[DATABASE_NAME]
            collection = db[COLLECTION_NAME]

            logging.info("📊 Fetching data from Mongo (streaming)...")

            cursor = (
                collection.find({}, {"_id": 0})
                .batch_size(5000)
                .limit(limit)
            )

            data = []
            for i, doc in enumerate(cursor):
                data.append(doc)

                if i % 10000 == 0 and i > 0:
                    logging.info(f"Loaded {i} records...")

            if len(data) == 0:
                raise Exception("Mongo returned empty dataset")

            df = pd.DataFrame(data)

            logging.info(f"✅ Mongo load complete: {df.shape}")

            return df

        except Exception as e:
            logging.warning(f"⚠️ Mongo failed → {str(e)}")

    # ==========================
    # CSV FALLBACK
    # ==========================
    try:
        logging.info("📁 Loading from CSV fallback...")

        df = pd.read_csv(CSV_PATH)

        logging.info(f"✅ CSV loaded: {df.shape}")

        return df

    except Exception as e:
        logging.error(f"❌ CSV load failed: {str(e)}")
        raise ValueError("No valid data source available")