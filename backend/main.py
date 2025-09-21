# main.py
import os
import uvicorn
import json
import httpx
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from backend.rag import get_relevant_docs
from backend.models import StudentIn, UpdateStudentRequest
from backend import tools
from backend.agent import run_agent_once, append_message
from backend.db import students_coll, conversations_coll


# ---------------------------
# Load ENV
# ---------------------------
load_dotenv()
app = FastAPI(title="AI Campus Admin Agent")

PROVIDER = os.getenv("LLM_PROVIDER", "groq")  # default → groq
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

OPENAI_HEADERS = {
    "Authorization": f"Bearer {OPENAI_API_KEY}",
    "Content-Type": "application/json",
}
GROQ_HEADERS = {
    "Authorization": f"Bearer {GROQ_API_KEY}",
    "Content-Type": "application/json",
}


# ---------------------------
# Allow frontend access
# ---------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ⚠️ tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------
# Request models
# ---------------------------
class ChatRequest(BaseModel):
    conversation_id: str
    message: str
    system_prompt: str | None = None


# ---------------------------
# Students CRUD
# ---------------------------
@app.post("/students", response_model=dict)
async def create_student(payload: StudentIn):
    res = await tools.add_student(
        payload.name, payload.student_id, payload.department, payload.email
    )
    return {"success": True, "student": res}


@app.get("/students/{student_id}")
async def read_student(student_id: str):
    doc = await tools.get_student(student_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Student not found")
    return doc


@app.put("/students/{student_id}")
async def update_student(student_id: str, payload: UpdateStudentRequest):
    doc = await tools.update_student(student_id, payload.field, payload.new_value)
    return {"success": True, "student": doc}


@app.delete("/students/{student_id}")
async def delete_student(student_id: str):
    res = await tools.delete_student(student_id)
    return res


@app.get("/students")
async def list_students(limit: int = 100):
    docs = await tools.list_students(limit)
    return {"students": docs}


@app.get("/rag")
async def rag_search(query: str):
    """
    Run a RAG search against Sanity docs with embeddings.
    Example: /rag?query=campus rules
    """
    try:
        results = await get_relevant_docs(query)
        return {"query": query, "results": results}
    except Exception as e:
        return {"error": str(e)}

# ---------------------------
# Analytics
# ---------------------------
@app.get("/analytics")
async def analytics():
    total = await tools.get_total_students()
    by_dept = await tools.get_students_by_department()
    recent = await tools.get_recent_onboarded_students(limit=5)
    active = await tools.get_active_students_last_7_days()
    return {
        "total_students": total,
        "by_department": by_dept,
        "recent_onboarded": recent,
        "active_last_7_days": active,
    }


# ---------------------------
# Chat (non-stream, single reply)
# ---------------------------
@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        reply = await run_agent_once(
            req.conversation_id, req.message, system_prompt=req.system_prompt
        )
        return {"conversation_id": req.conversation_id, "reply": reply}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ---------------------------
# Chat (streaming SSE)
# ---------------------------
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    # Save user message
    await append_message(req.conversation_id, "user", req.message)

    # Build messages with memory
    recent = await conversations_coll.find_one(
        {"conversation_id": req.conversation_id}
    ) or {}
    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    msgs = recent.get("messages", [])[-20:]
    for m in msgs:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": req.message})

    # Choose provider
    if PROVIDER == "openai":
        url = OPENAI_CHAT_URL
        headers = OPENAI_HEADERS
        model = OPENAI_MODEL
    else:
        url = GROQ_CHAT_URL
        headers = GROQ_HEADERS
        model = GROQ_MODEL

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": 0.2,
    }

    async def event_generator():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as stream:
                async for line in stream.aiter_lines():
                    if not line:
                        continue

                    if line.startswith("data:"):
                        chunk = line.split("data:", 1)[1].strip()
                    else:
                        continue

                    if chunk == "[DONE]":
                        yield "event: done\ndata: [DONE]\n\n"
                        break

                    try:
                        obj = json.loads(chunk)
                    except Exception:
                        continue

                    choices = obj.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        token = delta.get("content")
                        if token:
                            yield f"data: {token}\n\n"

                    await asyncio.sleep(0.01)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------------------------
# Run app
# ---------------------------
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
