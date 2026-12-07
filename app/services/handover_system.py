"""Handover System service for escalating complex or low-confidence tickets to human agents."""

from __future__ import annotations

from typing import Any

from app.db.mongo import MongoRepository


class HandoverSystemService:
    """Routes escalations to human agents and tracks resolution state."""

    def __init__(self, db: MongoRepository) -> None:
        self.db = db

    def escalate(
        self,
        session_id: str,
        user: dict[str, Any],
        reason: str,
        sentiment: str,
        transcript_preview: str,
        intent: str,
        priority: str | None = None,
        assigned_agent: str = "operator@supportai.local",
    ) -> dict[str, Any]:
        computed_priority = priority or ("high" if sentiment in {"urgent", "negative"} else "medium")
        if computed_priority not in {"low", "medium", "high", "critical"}:
            raise ValueError("priority must be low, medium, high, or critical.")

        handover = self.db.insert_module_record(
            "handover_system",
            status="pending",
            details={
                "session_id": session_id,
                "customer_id": user["user_id"],
                "reason": reason,
                "priority": computed_priority,
                "sentiment": sentiment,
                "assigned_agent": assigned_agent,
                "transcript_preview": transcript_preview[:240],
            },
        )
        self.db.update_chat_session(
            session_id,
            status="escalated",
            last_intent=intent,
            handover_id=handover["handover_system_id"],
        )
        self.db.log_audit(
            user["user_id"],
            user["role"],
            "handover_system",
            "auto_escalate",
            "escalated",
            {
                "handover_id": handover["handover_system_id"],
                "reason": reason,
                "priority": computed_priority,
            },
        )
        return handover

    def resolve(self, handover_id: str, user: dict[str, Any], note: str = "Resolved") -> dict[str, Any]:
        updated = self.db.update_module_record(
            "handover_system",
            handover_id,
            status="completed",
            details_patch={"resolved_by": user["email"], "resolution_note": note},
        )
        if updated is None:
            raise ValueError(f"Handover record '{handover_id}' not found.")
        return updated
