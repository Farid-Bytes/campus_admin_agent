# backend/db.py
import os
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
from bson import ObjectId

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "campus_agent")

client = AsyncIOMotorClient(MONGO_URI)
db = client[MONGO_DB]

# collections
students_coll = db["students"]
conversations_coll = db["conversations"]
activity_logs_coll = db["activity_logs"]
embeddings_coll = db["embeddings"]  # cache embeddings for docs (RAG)
notifications_coll = db["notifications"]


def fix_mongo_ids(doc):
    """Convert ObjectId to string so it can be serialized to JSON."""
    if not doc:
        return doc
    doc = dict(doc)
    if "_id" in doc and isinstance(doc["_id"], ObjectId):
        doc["_id"] = str(doc["_id"])
    return doc
