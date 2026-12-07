"""End-to-end conversational support chat, orders, and compliance audit log routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.config import PROJECT_ID
from app.schemas import ChatMessageRequest, ChatSessionCreateRequest
from app.security import get_current_user, require_roles, sanitize_text, validate_attachment_mime

router = APIRouter(prefix="/api", tags=["Chat & Operations"])


@router.post("/chat/sessions")
def create_session(
    payload: ChatSessionCreateRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_roles("admin", "operator", "customer")),
) -> dict[str, Any]:
    if payload.projectId != PROJECT_ID:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid projectId.")
    db = request.app.state.db
    session = db.create_chat_session(user["user_id"], sanitize_text(payload.title) or "Support Conversation")
    db.insert_module_record(
        "chat_interface",
        status="active",
        details={"session_id": session["session_id"], "channel": "web_widget", "pii_scrubbed": True},
    )
    db.log_audit(
        user["user_id"], user["role"], "chat_interface", "create_session", "success",
        {"session_id": session["session_id"]},
    )
    return {"success": True, "session": session}


@router.get("/chat/sessions")
def list_sessions(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    target_uid = user["user_id"] if user["role"] == "customer" else None
    sessions = db.list_chat_sessions(user_id=target_uid)
    return {"success": True, "sessions": sessions}


@router.get("/chat/sessions/{session_id}/messages")
def get_session_messages(
    session_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    session = db.get_chat_session(session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
    if user["role"] == "customer" and session["user_id"] != user["user_id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot view another user's session.")
    return {"success": True, "session": session, "messages": db.list_chat_messages(session_id)}


@router.post("/chat/message")
def send_chat_message(
    payload: ChatMessageRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_roles("admin", "operator", "customer")),
) -> dict[str, Any]:
    """Run full conversational pipeline: PII mask -> NLP -> Intent Classifier -> Vector KB / Action / Handover."""
    if payload.projectId != PROJECT_ID:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid projectId.")

    try:
        validate_attachment_mime(payload.attachment_mime, payload.attachment_name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    db = request.app.state.db
    nlp = request.app.state.nlp
    classifier = request.app.state.classifier
    actions = request.app.state.actions

    session_id = payload.session_id
    if session_id:
        session = db.get_chat_session(session_id)
        if session is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
        if user["role"] == "customer" and session["user_id"] != user["user_id"]:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to chat session.")
    else:
        title_preview = sanitize_text(payload.message)[:50] or "Support Conversation"
        session = db.create_chat_session(user["user_id"], title=title_preview)
        session_id = session["session_id"]

    # 1. NLP Pipeline (includes PII masking on ingestion)
    nlp_result = nlp.analyze_text(payload.message)
    scrubbed_message = nlp_result["scrubbed_text"]
    if not scrubbed_message:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Message cannot be empty after sanitization.")

    nlp_record = db.insert_module_record(
        "nlp_pipeline",
        status="completed",
        details={
            "session_id": session_id,
            "keywords": nlp_result["keywords"],
            "entities": nlp_result["entities"],
            "sentiment": nlp_result["sentiment"],
            "latency_ms": nlp_result["latency_ms"],
            "pii_masked_count": nlp_result["pii_redacted_total"],
        },
    )

    # 2. Intent Classifier (Scikit-learn)
    threshold = float(db.get_setting("confidence_threshold", "0.45"))
    intent_result = classifier.classify_intent(scrubbed_message, threshold=threshold)
    intent_record = db.insert_module_record(
        "intent_classifier",
        status="completed",
        details={**intent_result, "session_id": session_id},
    )

    total_latency_ms = round(nlp_result["latency_ms"] + intent_result["latency_ms"], 3)

    user_msg = db.add_chat_message(
        session_id=session_id,
        sender="user",
        content=scrubbed_message,
        intent=intent_result["predicted_intent"],
        confidence=intent_result["confidence"],
        latency_ms=total_latency_ms,
        pii_redacted=nlp_result["pii_redacted_total"],
        metadata={"keywords": nlp_result["keywords"], "sentiment": nlp_result["sentiment"]},
    )

    # 3. Action Server (+ Vector Store KB) or Handover System
    execution = actions.execute_for_intent(
        intent=intent_result["predicted_intent"],
        confidence=intent_result["confidence"],
        above_threshold=intent_result["above_threshold"],
        nlp_result=nlp_result,
        user=user,
        session_id=session_id,
    )

    bot_msg = db.add_chat_message(
        session_id=session_id,
        sender="assistant",
        content=execution["reply"],
        intent=intent_result["predicted_intent"],
        confidence=intent_result["confidence"],
        latency_ms=total_latency_ms,
        pii_redacted=0,
        metadata={"handled_by": execution["handled_by"]},
    )

    db.insert_module_record(
        "chat_interface",
        status="escalated" if execution["handled_by"] == "handover_system" else "active",
        details={
            "session_id": session_id,
            "channel": "web_widget",
            "pii_scrubbed": True,
            "pii_redacted_count": nlp_result["pii_redacted_total"],
            "last_intent": intent_result["predicted_intent"],
            "handled_by": execution["handled_by"],
        },
    )

    db.log_audit(
        user["user_id"],
        user["role"],
        "chat_interface",
        "process_message",
        "success",
        {
            "session_id": session_id,
            "intent": intent_result["predicted_intent"],
            "confidence": intent_result["confidence"],
            "latency_ms": total_latency_ms,
            "pii_redacted": nlp_result["pii_redacted_total"],
            "handled_by": execution["handled_by"],
        },
    )

    return {
        "success": True,
        "session_id": session_id,
        "user_message": user_msg,
        "assistant_message": bot_msg,
        "pipeline_trace": {
            "nlp_pipeline": nlp_result,
            "nlp_record_id": nlp_record["nlp_pipeline_id"],
            "intent_classifier": intent_result,
            "intent_record_id": intent_record["intent_classifier_id"],
            "kb_matches": execution["kb_matches"],
            "handled_by": execution["handled_by"],
            "action_record": execution["action_record"],
            "handover_record": execution["handover_record"],
            "total_latency_ms": total_latency_ms,
        },
    }


@router.get("/orders")
def list_orders(
    request: Request,
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    return {"success": True, "orders": request.app.state.db.list_orders()}


@router.get("/audit-logs")
def list_audit_logs(
    request: Request,
    module: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=500),
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    logs = request.app.state.db.list_audit_logs(module=module, limit=limit)
    return {"success": True, "count": len(logs), "logs": logs}
