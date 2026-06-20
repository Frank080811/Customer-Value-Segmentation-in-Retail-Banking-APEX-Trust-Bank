import pandas as pd
from pymongo import MongoClient
from src.config.settings import MONGO_URI, DATABASE_NAME, COLLECTION_NAME, DATA_PATH
import certifi

def load_data(source="csv"):
    
    if source == "mongo":
        client = MongoClient(
            MONGO_URI,
            tls=True,
            tlsCAFile=certifi.where()
            )
        db = client[DATABASE_NAME]
        collection = db[COLLECTION_NAME]
        df = pd.DataFrame(list(collection.find()))
    
    else:
        df = pd.read_csv(DATA_PATH)
    
    return df