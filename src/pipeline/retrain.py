import logging
import os
from datetime import datetime

from src.data.data_loader import load_data

logging.basicConfig(level=logging.INFO)


# ---------------------------
# RETRAIN CONDITION
# ---------------------------
def should_retrain(new_data_size, old_data_size, threshold=0.2):
    if old_data_size == 0:
        return True
    return new_data_size > threshold * old_data_size


# ---------------------------
# RETRAIN CONTROLLER
# ---------------------------
def retrain_if_needed():

    logging.info("🔍 Checking if retraining is required...")

    try:
        # ---------------------------
        # Load current data (Mongo)
        # ---------------------------
        new_df = load_data(source="mongo")
        new_size = len(new_df)

        # ---------------------------
        # Metadata path
        # ---------------------------
        metadata_path = "data/metadata.txt"
        os.makedirs("data", exist_ok=True)

        # ---------------------------
        # Load previous metadata
        # ---------------------------
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                old_size = int(f.read().strip())
        else:
            old_size = 0

        logging.info(f"Old size: {old_size}, New size: {new_size}")

        # ---------------------------
        # Check retrain condition
        # ---------------------------
        if should_retrain(new_size, old_size):

            logging.info("✅ Retraining triggered...")

            start_time = datetime.now()

            # LAZY IMPORT (CRITICAL FIX)
            from src.pipeline.train_pipeline import run_pipeline
            run_pipeline()

            # ---------------------------
            # Update metadata
            # ---------------------------
            with open(metadata_path, "w") as f:
                f.write(str(new_size))

            duration = (datetime.now() - start_time).seconds

            logging.info(f"⏱ Retraining completed in {duration} seconds")

        else:
            logging.info("⏸ No retraining needed.")

    except Exception as e:
        logging.error(f"❌ Retraining failed: {str(e)}")


# ---------------------------
# ENTRY POINT
# ---------------------------
if __name__ == "__main__":
    retrain_if_needed()