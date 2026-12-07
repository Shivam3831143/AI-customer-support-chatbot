"""Routes for the 6 core AI Customer Support Chatbot modules."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from app.config import MODULE_DISPLAY_NAMES, PROJECT_ID, VALID_STATUSES
from app.schemas import ModuleActionRequest
from app.security import get_current_user, require_roles, sanitize_payload, validate_attachment_mime

router = APIRouter(prefix="/api", tags=["Modules"])


def _validation_error(module_key: str, detail: str) -> JSONResponse:
    display = MODULE_DISPLAY_NAMES[module_key]
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "success": False,
            "error": f"Validation failed for AI Customer Support Chatbot {display}",
            "detail": detail,
        },
    )


def _success_response(
    module_key: str,
    record: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    display = MODULE_DISPLAY_NAMES[module_key]
    payload: dict[str, Any] = {
        "success": True,
        "message": f"{display} updated successfully in AI Customer Support Chatbot",
    }
    if record is not None:
        payload["record"] = record
    if result is not None:
        payload["result"] = result
    return payload


def _handle_common_crud(
    module_key: str,
    action: str,
    data: dict[str, Any],
    user: dict[str, Any],
    request: Request,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    db = request.app.state.db
    record_id = data.get("id") or data.get(f"{module_key}_id")

    if action == "update_status":
        new_status = str(data.get("status", "")).strip()
        if not record_id or new_status not in VALID_STATUSES:
            raise ValueError(f"Valid record id and status ({', '.join(sorted(VALID_STATUSES))}) are required.")
        updated = db.update_module_record(
            module_key, str(record_id), status=new_status, details_patch=data.get("details")
        )
        if updated is None:
            raise ValueError(f"Record '{record_id}' not found in {module_key}.")
        return updated, None

    if action == "delete":
        if user["role"] != "admin":
            raise PermissionError("Only admins can delete module records.")
        if not record_id:
            raise ValueError("Record id is required for delete.")
        deleted = db.delete_module_record(module_key, str(record_id))
        if not deleted:
            raise ValueError(f"Record '{record_id}' not found in {module_key}.")
        return None, {"deleted_id": str(record_id)}

    desired_status = str(data.get("status", "active"))
    if desired_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{desired_status}'.")
    details = {k: v for k, v in data.items() if k not in {"status", "id"}}
    if not details:
        details = {"executed_by": user["email"], "mode": "standard_validation"}
    created = db.insert_module_record(module_key, status=desired_status, details=details)
    return created, None


def _execute_module_action(
    module_key: str,
    payload: ModuleActionRequest,
    user: dict[str, Any],
    request: Request,
) -> JSONResponse | dict[str, Any]:
    db = request.app.state.db
    nlp = request.app.state.nlp
    classifier = request.app.state.classifier
    actions = request.app.state.actions
    handover = request.app.state.handover
    analytics = request.app.state.analytics

    if payload.projectId != PROJECT_ID:
        db.log_audit(
            user["user_id"], user["role"], module_key, payload.action, "rejected",
            {"reason": f"Invalid projectId '{payload.projectId}'"},
        )
        return _validation_error(module_key, f"projectId must be '{PROJECT_ID}'.")

    clean_data = sanitize_payload(payload.data, scrub_pii=True)
    action = payload.action.strip()

    try:
        validate_attachment_mime(clean_data.get("mime_type"), clean_data.get("filename"))
    except ValueError as exc:
        db.log_audit(user["user_id"], user["role"], module_key, action, "rejected", {"reason": str(exc)})
        return _validation_error(module_key, str(exc))

    try:
        record: dict[str, Any] | None = None
        result: dict[str, Any] | None = None

        if module_key == "chat_interface":
            if action == "send_message":
                text = str(clean_data.get("message", "")).strip()
                if not text:
                    raise ValueError("message is required for send_message.")
                record = db.insert_module_record(
                    "chat_interface",
                    status="active",
                    details={"channel": clean_data.get("channel", "api"), "message_preview": text[:160], "pii_scrubbed": True},
                )
            else:
                record, result = _handle_common_crud(module_key, action, clean_data, user, request)

        elif module_key == "nlp_pipeline":
            if action in {"analyze", "execute"} and clean_data.get("text"):
                analysis = nlp.analyze_text(str(clean_data["text"]))
                record = db.insert_module_record(
                    "nlp_pipeline",
                    status="completed",
                    details={
                        "keywords": analysis["keywords"],
                        "entities": analysis["entities"],
                        "sentiment": analysis["sentiment"],
                        "latency_ms": analysis["latency_ms"],
                        "pii_masked_count": analysis["pii_redacted_total"],
                        "scrubbed_text": analysis["scrubbed_text"],
                    },
                )
                result = analysis
            else:
                record, result = _handle_common_crud(module_key, action, clean_data, user, request)

        elif module_key == "intent_classifier":
            if action == "evaluate_model":
                bench = classifier.evaluate_benchmark()
                record = db.insert_module_record(
                    "intent_classifier",
                    status="completed",
                    details={"benchmark": bench, "model": classifier.model_name},
                )
                result = bench
            elif action == "set_threshold":
                if user["role"] != "admin":
                    raise PermissionError("Only admins can modify classifier threshold.")
                val = float(clean_data.get("threshold", -1))
                if not 0.05 <= val <= 0.99:
                    raise ValueError("Threshold must be between 0.05 and 0.99.")
                db.set_setting("confidence_threshold", str(val))
                record = db.insert_module_record(
                    "intent_classifier",
                    status="active",
                    details={"confidence_threshold": val, "updated_by": user["email"]},
                )
                result = {"confidence_threshold": val}
            elif action in {"classify", "execute"} and clean_data.get("text"):
                threshold = float(db.get_setting("confidence_threshold", "0.45"))
                clf = classifier.classify_intent(str(clean_data["text"]), threshold=threshold)
                record = db.insert_module_record("intent_classifier", status="completed", details=clf)
                result = clf
            else:
                record, result = _handle_common_crud(module_key, action, clean_data, user, request)

        elif module_key == "action_server":
            if action in {"lookup_order_status", "issue_refund", "send_password_reset", "run_diagnostics"}:
                record = actions.run_manual_action(action, clean_data, user)
            else:
                record, result = _handle_common_crud(module_key, action, clean_data, user, request)

        elif module_key == "handover_system":
            if action == "escalate":
                reason = str(clean_data.get("reason", "Manual escalation by operator")).strip()
                priority = str(clean_data.get("priority", "high"))
                record = handover.escalate(
                    session_id=str(clean_data.get("session_id", "manual")),
                    user=user,
                    reason=reason,
                    sentiment="negative",
                    transcript_preview=reason,
                    intent="manual_escalation",
                    priority=priority,
                    assigned_agent=str(clean_data.get("assigned_agent", user["email"])),
                )
            elif action == "resolve":
                rec_id = str(clean_data.get("id", "")).strip()
                if not rec_id:
                    raise ValueError("Handover record id is required to resolve.")
                record = handover.resolve(rec_id, user, note=str(clean_data.get("note", "Resolved")))
            else:
                record, result = _handle_common_crud(module_key, action, clean_data, user, request)

        elif module_key == "analytics":
            if action in {"execute", "compute_kpis"}:
                kpis = analytics.compute_kpis()
                record = db.insert_module_record("analytics", status="completed", details=kpis)
                result = kpis
            else:
                record, result = _handle_common_crud(module_key, action, clean_data, user, request)

        db.log_audit(
            user["user_id"],
            user["role"],
            module_key,
            action,
            "success",
            {"record_id": record["id"] if record else None},
        )
        return _success_response(module_key, record=record, result=result)

    except PermissionError as exc:
        db.log_audit(user["user_id"], user["role"], module_key, action, "forbidden", {"reason": str(exc)})
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        db.log_audit(user["user_id"], user["role"], module_key, action, "validation_failed", {"reason": str(exc)})
        return _validation_error(module_key, str(exc))


def _list_module(
    module_key: str,
    request: Request,
    search: str,
    status_filter: str,
    sort_by: str,
    sort_dir: str,
) -> dict[str, Any]:
    db = request.app.state.db
    records = db.list_module_records(
        module_key,
        search=search,
        status_filter=status_filter,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )
    return {"success": True, "module": module_key, "count": len(records), "records": records}


@router.post("/chat-interface")
def post_chat_interface(
    payload: ModuleActionRequest,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
):
    if user["role"] == "analyst":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Analysts have read-only dashboard access.")
    if user["role"] == "customer" and payload.action not in {"execute", "send_message"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Customers can only execute chat actions on chat-interface.",
        )
    return _execute_module_action("chat_interface", payload, user, request)


@router.get("/chat-interface")
def get_chat_interface(
    request: Request,
    search: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    sort_by: str = Query(default="createdAt"),
    sort_dir: str = Query(default="desc"),
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    return _list_module("chat_interface", request, search, status_filter, sort_by, sort_dir)


@router.post("/nlp-pipeline")
def post_nlp_pipeline(
    payload: ModuleActionRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_roles("admin", "operator")),
):
    return _execute_module_action("nlp_pipeline", payload, user, request)


@router.get("/nlp-pipeline")
def get_nlp_pipeline(
    request: Request,
    search: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    sort_by: str = Query(default="createdAt"),
    sort_dir: str = Query(default="desc"),
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    return _list_module("nlp_pipeline", request, search, status_filter, sort_by, sort_dir)


@router.post("/intent-classifier")
def post_intent_classifier(
    payload: ModuleActionRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_roles("admin", "operator")),
):
    return _execute_module_action("intent_classifier", payload, user, request)


@router.get("/intent-classifier")
def get_intent_classifier(
    request: Request,
    search: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    sort_by: str = Query(default="createdAt"),
    sort_dir: str = Query(default="desc"),
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    return _list_module("intent_classifier", request, search, status_filter, sort_by, sort_dir)


@router.post("/action-server")
def post_action_server(
    payload: ModuleActionRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_roles("admin", "operator")),
):
    return _execute_module_action("action_server", payload, user, request)


@router.get("/action-server")
def get_action_server(
    request: Request,
    search: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    sort_by: str = Query(default="createdAt"),
    sort_dir: str = Query(default="desc"),
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    return _list_module("action_server", request, search, status_filter, sort_by, sort_dir)


@router.post("/handover-system")
def post_handover_system(
    payload: ModuleActionRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_roles("admin", "operator")),
):
    return _execute_module_action("handover_system", payload, user, request)


@router.get("/handover-system")
def get_handover_system(
    request: Request,
    search: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    sort_by: str = Query(default="createdAt"),
    sort_dir: str = Query(default="desc"),
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    return _list_module("handover_system", request, search, status_filter, sort_by, sort_dir)


@router.post("/analytics")
def post_analytics(
    payload: ModuleActionRequest,
    request: Request,
    user: dict[str, Any] = Depends(require_roles("admin", "operator")),
):
    return _execute_module_action("analytics", payload, user, request)


@router.get("/analytics")
def get_analytics(
    request: Request,
    search: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    sort_by: str = Query(default="createdAt"),
    sort_dir: str = Query(default="desc"),
    _user: dict[str, Any] = Depends(require_roles("admin", "operator", "analyst")),
) -> dict[str, Any]:
    data = _list_module("analytics", request, search, status_filter, sort_by, sort_dir)
    data["live_kpis"] = request.app.state.analytics.compute_kpis()
    return data
