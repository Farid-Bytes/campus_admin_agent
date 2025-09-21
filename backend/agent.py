# agent.py
import os
import json
from datetime import datetime
from dotenv import load_dotenv
from backend.db import conversations_coll
from backend.models import ChatRequest
from backend.tools import (
    add_student, get_student, update_student, delete_student, list_students,
    get_total_students, get_students_by_department, get_recent_onboarded_students,
    get_active_students_last_7_days, send_email
)
from backend.rag import get_relevant_docs

# LangChain LLMs
from langchain_groq import ChatGroq

load_dotenv()

# ---------------------------
# ENV CONFIG
# ---------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

# ---------------------------
# Function Descriptions
# ---------------------------
FUNCTIONS = [
    {
        "name": "add_student",
        "description": "Add a student to the database",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "student_id": {"type": "string"},
                "department": {"type": "string"},
                "email": {"type": "string"}
            },
            "required": ["name", "student_id", "department", "email"]
        }
    },
    {
        "name": "get_student",
        "description": "Get student info by id",
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {"type": "string"}
            },
            "required": ["student_id"]
        }
    },
    {
        "name": "update_student",
        "description": "Update student field",
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {"type": "string"},
                "field": {"type": "string"},
                "new_value": {}
            },
            "required": ["student_id", "field", "new_value"]
        }
    },
    {
        "name": "delete_student",
        "description": "Delete student by id",
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {"type": "string"}
            },
            "required": ["student_id"]
        }
    },
    {
        "name": "list_students",
        "description": "List students (up to a limit).",
        "parameters": {
            "type": "object",
            "properties": {"limit": {"type": "integer"}}
        }
    },
    {
        "name": "get_total_students",
        "description": "Return total student count",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "name": "get_students_by_department",
        "description": "Return student counts grouped by department",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "name": "get_recent_onboarded_students",
        "description": "Return recent onboarded students",
        "parameters": {
            "type": "object",
            "properties": {"limit": {"type": "integer"}}
        }
    },
    {
        "name": "get_active_students_last_7_days",
        "description": "Return active students count in last 7 days",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "name": "send_email",
        "description": "Mock send email to a student",
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {"type": "string"},
                "message": {"type": "string"}
            },
            "required": ["student_id", "message"]
        }
    }
]

FUNCTION_MAP = {
    "add_student": add_student,
    "get_student": get_student,
    "update_student": update_student,
    "delete_student": delete_student,
    "list_students": list_students,
    "get_total_students": get_total_students,
    "get_students_by_department": get_students_by_department,
    "get_recent_onboarded_students": get_recent_onboarded_students,
    "get_active_students_last_7_days": get_active_students_last_7_days,
    "send_email": send_email,
}

# ---------------------------
# Memory Helpers
# ---------------------------
async def append_message(conversation_id: str, role: str, content: str):
    await conversations_coll.update_one(
        {"conversation_id": conversation_id},
        {"$push": {"messages": {"role": role, "content": content, "ts": datetime.utcnow()}}},
        upsert=True
    )

async def get_recent_messages(conversation_id: str, limit: int = 20):
    doc = await conversations_coll.find_one({"conversation_id": conversation_id})
    if not doc:
        return []
    msgs = doc.get("messages", [])[-limit:]
    return [{"role": m["role"], "content": m["content"]} for m in msgs]

# ---------------------------
# LLM Helper
# ---------------------------
def get_llm(stream: bool = False):
    if LLM_PROVIDER == "groq":
        return ChatGroq(
            model=GROQ_MODEL,
            api_key=GROQ_API_KEY,
            streaming=stream
        )
    else:
        return ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            streaming=stream
        )

async def call_llm(messages, temperature=0.2):
    """Invoke LLM (non-streaming) and return assistant message string."""
    llm = get_llm(stream=False)
    resp = llm.invoke(messages)
    # LangChain returns BaseMessage, normalize it
    if hasattr(resp, "content"):
        return resp.content
    return str(resp)

async def stream_llm(messages, temperature=0.2):
    """Stream responses from LLM."""
    llm = get_llm(stream=True)
    async for chunk in llm.astream(messages):
        if hasattr(chunk, "content") and chunk.content:
            yield chunk.content

# ---------------------------
# Agent Runner
# ---------------------------
async def run_agent_once(conversation_id: str, user_message: str, system_prompt: str = None):
    await append_message(conversation_id, "user", user_message)

    # RAG context
    try:
        docs = await get_relevant_docs(user_message)
    except Exception:
        docs = []

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for r in docs:
        ctx = f"RAG_DOC (score={r['score']:.4f}):\n{r['text']}"
        messages.append({"role": "system", "content": ctx})
    recent = await get_recent_messages(conversation_id)
    messages.extend(recent)
    messages.append({"role": "user", "content": user_message})

    assistant_reply = await call_llm(messages, temperature=0.2)
    await append_message(conversation_id, "assistant", assistant_reply)
    return assistant_reply

async def run_agent_stream(conversation_id: str, user_message: str, system_prompt: str = None):
    """Stream agent responses (for SSE)."""
    await append_message(conversation_id, "user", user_message)

    # RAG context
    try:
        docs = await get_relevant_docs(user_message)
    except Exception:
        docs = []

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for r in docs:
        ctx = f"RAG_DOC (score={r['score']:.4f}):\n{r['text']}"
        messages.append({"role": "system", "content": ctx})
    recent = await get_recent_messages(conversation_id)
    messages.extend(recent)
    messages.append({"role": "user", "content": user_message})

    async for chunk in stream_llm(messages, temperature=0.2):
        yield chunk
