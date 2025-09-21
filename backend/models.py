# backend/models.py
from pydantic import BaseModel, Field, EmailStr
from typing import Optional, Any
from datetime import datetime

class StudentIn(BaseModel):
    name: str
    student_id: str = Field(..., alias="id")
    department: str
    email: EmailStr

class StudentOut(StudentIn):
    _id: Optional[str]
    created_at: Optional[datetime]

class UpdateStudentRequest(BaseModel):
    field: str
    new_value: Any

class ChatRequest(BaseModel):
    conversation_id: str
    message: str
    system_prompt: Optional[str] = None

class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
