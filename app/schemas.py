"""Pydantic request and response schemas for AI Customer Support Chatbot."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.config import PROJECT_ID


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=4, max_length=128)


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=120)
    name: str = Field(..., min_length=2, max_length=80)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="customer")


class ModuleActionRequest(BaseModel):
    action: str = Field(..., min_length=1, max_length=64)
    data: dict[str, Any] = Field(default_factory=dict)
    projectId: str = Field(default=PROJECT_ID)


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None)
    projectId: str = Field(default=PROJECT_ID)
    attachment_name: str | None = Field(default=None)
    attachment_mime: str | None = Field(default=None)


class ChatSessionCreateRequest(BaseModel):
    title: str = Field(default="Support Conversation", max_length=120)
    projectId: str = Field(default=PROJECT_ID)
