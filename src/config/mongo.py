# src/config/mongo.py

from pymongo import MongoClient
import os

MONGO_URI = os.getenv("MONGO_URI")

client = MongoClient(MONGO_URI)

db = client["apextrust_db"]
collection = db["stream_data"]