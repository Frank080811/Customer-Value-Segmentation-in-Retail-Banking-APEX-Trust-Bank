# src/config.py

import os
from dotenv import load_dotenv

# ==========================================
# Load variables from .env file
# ==========================================
load_dotenv()

# ==========================================
# MongoDB Configuration
# ==========================================
MONGODB_URI = os.getenv("MONGO_URI")
MONGODB_DATABASE = os.getenv("MONGO_DATABASE")
MONGODB_COLLECTION = os.getenv("MONGO_COLLECTION")

# ==========================================
# MLflow Configuration
# ==========================================
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "ApexTrust_Customer_Segmentation"
)