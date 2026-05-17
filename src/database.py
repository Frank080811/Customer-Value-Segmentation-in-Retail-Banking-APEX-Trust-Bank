# src/database.py

import logging
import certifi
import pandas as pd
from pymongo import MongoClient
from pymongo.errors import ServerSelectionTimeoutError, OperationFailure
from src.config import MONGODB_URI, MONGODB_DATABASE, MONGODB_COLLECTION


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


if not MONGODB_URI:
    raise ValueError("MONGODB_URI is missing. Please check your .env file.")

if not MONGODB_DATABASE:
    raise ValueError("MONGODB_DATABASE is missing. Please check your .env file.")

if not MONGODB_COLLECTION:
    raise ValueError("MONGODB_COLLECTION is missing. Please check your .env file.")


# MongoDB Client with SSL certificate fix for macOS / pyenv
client = MongoClient(
    MONGODB_URI,
    tls=True,
    tlsCAFile=certifi.where(),
    serverSelectionTimeoutMS=30000,
    connectTimeoutMS=30000,
    socketTimeoutMS=30000,
)

db = client[MONGODB_DATABASE]
collection = db[MONGODB_COLLECTION]


def test_database_connection():
    logger.info("Testing MongoDB connection...")
    logger.info("Database configured: %s", MONGODB_DATABASE)
    logger.info("Collection configured: %s", MONGODB_COLLECTION)

    try:
        client.admin.command("ping")

        logger.info("MongoDB connected successfully.")

        collections = db.list_collection_names()
        logger.info("Available collections: %s", collections)

        if MONGODB_COLLECTION in collections:
            logger.info("Collection '%s' exists.", MONGODB_COLLECTION)
        else:
            logger.warning(
                "Collection '%s' does not exist in database '%s'.",
                MONGODB_COLLECTION,
                MONGODB_DATABASE
            )

        document_count = collection.count_documents({})
        logger.info(
            "Total documents in collection '%s': %s",
            MONGODB_COLLECTION,
            document_count
        )

        sample_record = collection.find_one()

        if sample_record:
            sample_record["_id"] = str(sample_record["_id"])
            logger.info("Sample document found:")
            logger.info(sample_record)
        else:
            logger.warning("No documents found in this collection.")

        return True

    except ServerSelectionTimeoutError as error:
        logger.error("MongoDB server connection failed.")
        logger.error("Reason: %s", error)
        return False

    except OperationFailure as error:
        logger.error("MongoDB authentication or permission failed.")
        logger.error("Reason: %s", error)
        return False

    except Exception as error:
        logger.error("Unexpected MongoDB error.")
        logger.error("Reason: %s", error)
        return False


def load_collection(query=None, limit=0):
    query = query or {}

    logger.info("Loading data from MongoDB collection...")
    logger.info("Query: %s", query)
    logger.info("Limit: %s", limit)

    records = list(collection.find(query).limit(limit))
    df = pd.DataFrame(records)

    if "_id" in df.columns:
        df["_id"] = df["_id"].astype(str)

    logger.info("Loaded %s records.", len(df))

    return df


def run_query(query: dict, limit=0):
    logger.info("Running MongoDB query...")
    logger.info("Query: %s", query)
    logger.info("Limit: %s", limit)

    records = list(collection.find(query).limit(limit))
    df = pd.DataFrame(records)

    if "_id" in df.columns:
        df["_id"] = df["_id"].astype(str)

    logger.info("Query returned %s records.", len(df))

    return df


if __name__ == "__main__":
    test_database_connection()