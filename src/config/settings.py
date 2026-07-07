import os
from dotenv import load_dotenv

# ---------------------------
# LOAD ENV
# ---------------------------
load_dotenv()

# ---------------------------
# BASE DIRECTORY
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

ENV = os.getenv("ENV", "dev")

DATABASE_URL = os.getenv("DATABASE_URL")
MONGO_URI = os.getenv("MONGO_URI")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")

# ---------------------------
# DATABASE
# ---------------------------
MONGO_URI = os.getenv("MONGO_URI", "")
DATABASE_NAME = os.getenv("DATABASE_NAME", "")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "")

# ---------------------------
# MODEL PATHS
# ---------------------------
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "models", "kmeans.pkl")
)

SCALER_PATH = os.getenv(
    "SCALER_PATH",
    os.path.join(BASE_DIR, "models", "scaler.pkl")
)

# ---------------------------
# DATA PATHS
# ---------------------------
DATA_PATH = os.getenv(
    "DATA_PATH",
    os.path.join(BASE_DIR, "data")
)

OUTPUT_PATH = os.getenv(
    "OUTPUT_PATH",
    os.path.join(BASE_DIR, "data", "output.csv")
)

# ---------------------------
# MLFLOW
# ---------------------------
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "customer_segmentation"
)

# ---------------------------
# DEBUG
# ---------------------------
print("BASE_DIR:", BASE_DIR)
print("MODEL_PATH:", MODEL_PATH)
print("SCALER_PATH:", SCALER_PATH)
print("MODEL EXISTS:", os.path.exists(MODEL_PATH))
print("SCALER EXISTS:", os.path.exists(SCALER_PATH))