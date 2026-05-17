# test_setup.py

import logging
from src.database import (
    test_database_connection,
    load_collection,
    MONGODB_DATABASE,
    MONGODB_COLLECTION,
)
from src.config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME


# -----------------------------
# Logging Configuration
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


def test_mongodb_setup():
    """
    Test MongoDB connection and confirm collection access.
    """

    logger.info("=" * 60)
    logger.info("STARTING MONGODB SETUP TEST")
    logger.info("=" * 60)

    logger.info("Configured MongoDB database: %s", MONGODB_DATABASE)
    logger.info("Configured MongoDB collection: %s", MONGODB_COLLECTION)

    connection_status = test_database_connection()

    if not connection_status:
        logger.error("MongoDB setup test failed.")
        return False

    try:
        df = load_collection(limit=5)

        logger.info("MongoDB data loading test successful.")
        logger.info("Rows loaded: %s", len(df))
        logger.info("Columns found: %s", list(df.columns))

        if not df.empty:
            logger.info("Sample data preview:")
            logger.info("\n%s", df.head().to_string())
        else:
            logger.warning("Collection is connected but contains no records.")

        return True

    except Exception as error:
        logger.error("MongoDB data loading test failed.")
        logger.error("Reason: %s", error)
        return False


def test_mlflow_config():
    """
    Test MLflow configuration values from config.py.
    This does not require running a model.
    """

    logger.info("=" * 60)
    logger.info("STARTING MLFLOW CONFIG TEST")
    logger.info("=" * 60)

    if not MLFLOW_TRACKING_URI:
        logger.error("MLFLOW_TRACKING_URI is missing.")
        return False

    if not MLFLOW_EXPERIMENT_NAME:
        logger.error("MLFLOW_EXPERIMENT_NAME is missing.")
        return False

    logger.info("MLflow tracking URI: %s", MLFLOW_TRACKING_URI)
    logger.info("MLflow experiment name: %s", MLFLOW_EXPERIMENT_NAME)
    logger.info("MLflow config values loaded successfully.")

    return True


def run_all_tests():
    """
    Run all project setup tests.
    """

    logger.info("=" * 60)
    logger.info("RUNNING PROJECT SETUP TESTS")
    logger.info("=" * 60)

    mongodb_ok = test_mongodb_setup()
    mlflow_ok = test_mlflow_config()

    logger.info("=" * 60)
    logger.info("SETUP TEST SUMMARY")
    logger.info("=" * 60)

    if mongodb_ok:
        logger.info("MongoDB: PASSED")
    else:
        logger.error("MongoDB: FAILED")

    if mlflow_ok:
        logger.info("MLflow Config: PASSED")
    else:
        logger.error("MLflow Config: FAILED")

    if mongodb_ok and mlflow_ok:
        logger.info("All setup tests passed successfully.")
        return True

    logger.error("Some setup tests failed. Please review the logs above.")
    return False


if __name__ == "__main__":
    run_all_tests()