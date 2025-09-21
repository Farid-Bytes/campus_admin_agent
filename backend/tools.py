# backend/tools.py
import datetime
from backend.db import (
    students_coll,
    activity_logs_coll,
    notifications_coll,
    fix_mongo_ids,
)

# STUDENT MANAGEMENT TOOLS
async def add_student(name: str, student_id: str, department: str, email: str):
    doc = {
        "name": name,
        "student_id": student_id,
        "department": department,
        "email": email,
        "created_at": datetime.datetime.utcnow(),
        "last_active": datetime.datetime.utcnow(),
    }
    res = await students_coll.insert_one(doc)
    doc["_id"] = str(res.inserted_id)  # fix ObjectId
    return doc

async def get_student(student_id: str):
    doc = await students_coll.find_one({"student_id": student_id})
    return fix_mongo_ids(doc)

async def update_student(student_id: str, field: str, new_value):
    update = {"$set": {field: new_value}}
    await students_coll.update_one({"student_id": student_id}, update)
    doc = await get_student(student_id)
    return fix_mongo_ids(doc)

async def delete_student(student_id: str):
    await students_coll.delete_one({"student_id": student_id})
    return {"deleted_student_id": student_id}

async def list_students(limit: int = 100):
    cursor = students_coll.find().sort("created_at", -1).limit(limit)
    docs = []
    async for d in cursor:
        docs.append(fix_mongo_ids(d))
    return docs

# ANALYTICS
async def get_total_students():
    return await students_coll.count_documents({})

async def get_students_by_department():
    pipeline = [
        {"$group": {"_id": "$department", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    cursor = students_coll.aggregate(pipeline)
    out = []
    async for row in cursor:
        out.append({"department": row["_id"], "count": row["count"]})
    return out

async def get_recent_onboarded_students(limit: int = 5):
    cursor = students_coll.find().sort("created_at", -1).limit(limit)
    out = []
    async for d in cursor:
        out.append(fix_mongo_ids(d))
    return out

async def get_active_students_last_7_days():
    cutoff = datetime.datetime.utcnow() - datetime.timedelta(days=7)
    count = await students_coll.count_documents({"last_active": {"$gte": cutoff}})
    return {"active_last_7_days": count}

# NOTIFICATIONS (mock)
async def send_email(student_id: str, message: str):
    doc = {
        "student_id": student_id,
        "message": message,
        "sent_at": datetime.datetime.utcnow(),
        "status": "mocked",
    }
    res = await notifications_coll.insert_one(doc)
    doc["_id"] = str(res.inserted_id)
    return doc
