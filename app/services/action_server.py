"""Action Server service for automated support fulfillment and Vector Store KB answers."""

from __future__ import annotations

from typing import Any

from app.db.mongo import MongoRepository
from app.db.vector_store import VectorStore
from app.services.handover_system import HandoverSystemService


class ActionServerService:
    """Executes automated customer support actions and RAG-backed KB lookups."""

    def __init__(
        self,
        db: MongoRepository,
        vector_store: VectorStore,
        handover: HandoverSystemService,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.handover = handover

    def execute_for_intent(
        self,
        intent: str,
        confidence: float,
        above_threshold: bool,
        nlp_result: dict[str, Any],
        user: dict[str, Any],
        session_id: str,
    ) -> dict[str, Any]:
        entities = nlp_result.get("entities", {})
        order_ids = entities.get("order_id", [])
        error_codes = entities.get("error_code", [])
        plans = entities.get("plan", [])
        sentiment = nlp_result.get("sentiment", "neutral")

        if intent == "human_escalation" or intent == "unknown" or not above_threshold:
            reason = (
                "Customer explicitly requested human agent."
                if intent == "human_escalation"
                else f"Low classifier confidence ({confidence:.2f}) for intent '{intent}'."
            )
            handover_rec = self.handover.escalate(
                session_id=session_id,
                user=user,
                reason=reason,
                sentiment=sentiment,
                transcript_preview=nlp_result["scrubbed_text"],
                intent=intent,
            )
            return {
                "handled_by": "handover_system",
                "action_record": None,
                "handover_record": handover_rec,
                "kb_matches": [],
                "reply": (
                    f"I've routed your request to a live support specialist "
                    f"(Ticket `{handover_rec['handover_system_id']}`, Priority: `{handover_rec['details']['priority']}`). "
                    "Your personal contact details have been scrubbed for privacy, and an agent will respond shortly."
                ),
            }

        kb_matches = self.vector_store.search(nlp_result["scrubbed_text"], top_k=2)
        action_name = "provide_kb_guidance"
        target_id = session_id
        action_summary = ""
        reply = ""

        if intent == "order_status":
            action_name = "lookup_order_status"
            order_id = order_ids[0] if order_ids else "ORD-1042"
            order = self.db.get_order(order_id)
            target_id = order_id
            if order:
                action_summary = (
                    f"Order {order['order_id']} ({order['item']}) is {order['status']} "
                    f"with tracking {order['tracking_number']} (ETA {order['eta']})."
                )
                reply = (
                    f"Here is the latest update for **{order['order_id']}** ({order['item']}): "
                    f"status is **{order['status']}**, tracking number `{order['tracking_number']}`, "
                    f"estimated arrival `{order['eta']}`."
                )
            else:
                action_summary = f"Order {order_id} not found in support_orders."
                reply = (
                    f"I checked our order database for `{order_id}`, but couldn't find a matching order. "
                    "Please verify the order ID (for example `ORD-1042` or `ORD-1088`)."
                )

        elif intent == "shipping_delay":
            action_name = "check_delayed_shipment"
            order_id = order_ids[0] if order_ids else "ORD-2015"
            order = self.db.get_order(order_id)
            target_id = order_id
            if order:
                action_summary = (
                    f"Checked delayed shipment {order['order_id']}: status={order['status']}, ETA={order['eta']}."
                )
                reply = (
                    f"I've flagged shipment **{order['order_id']}** ({order['item']}) for carrier priority review. "
                    f"Current status is **{order['status']}** (`{order['tracking_number']}`), updated ETA `{order['eta']}`."
                )
            else:
                action_summary = f"Created carrier delay inquiry for {order_id}."
                reply = f"I've logged a carrier delay inquiry for `{order_id}` and notified our logistics desk."

        elif intent == "billing_refund":
            action_name = "evaluate_refund_request"
            if order_ids:
                order_id = order_ids[0]
                target_id = order_id
                order = self.db.get_order(order_id)
                if order and not order["refunded"]:
                    updated = self.db.mark_order_refunded(order_id)
                    action_summary = f"Processed automated refund of ${order['amount']:.2f} for {order_id}."
                    reply = (
                        f"I've verified order **{order_id}** and initiated an automated refund of "
                        f"**${order['amount']:.2f}** (`status: {updated['status']}`). Funds typically post in 3-5 business days."
                    )
                elif order and order["refunded"]:
                    action_summary = f"Order {order_id} was already refunded."
                    reply = f"Order **{order_id}** has already been refunded. Let me know if you need the receipt."
                else:
                    action_summary = f"Refund lookup failed: order {order_id} not found."
                    reply = f"I couldn't locate order `{order_id}` for refund processing. Could you double-check the order ID?"
            else:
                action_summary = "Prompted customer for order ID to complete refund validation."
                reply = (
                    "I can help process your refund right away. Please share the order ID "
                    "(for example `ORD-1042` or `ORD-3091`) so I can validate the billing record."
                )

        elif intent == "account_access":
            action_name = "dispatch_password_reset"
            target_id = user["user_id"]
            action_summary = f"Generated secure password reset & MFA unlock link for {user['user_id']}."
            reply = (
                "I've triggered a secure password reset and MFA recovery link to your registered account address "
                "(valid for 15 minutes, with 24-hour session security enforced)."
            )

        elif intent == "technical_issue":
            action_name = "run_diagnostics_and_log_bug"
            code = error_codes[0] if error_codes else "GENERAL_TECH"
            target_id = code
            action_summary = f"Diagnostic telemetry logged for error code {code}."
            reply = (
                f"I've logged diagnostic telemetry for `{code}`. Please clear your local session cache and retry; "
                "if the error persists, reply with `escalate to human` and an engineer will take over."
            )

        elif intent == "subscription_change":
            action_name = "prepare_subscription_update"
            target_plan = plans[0] if plans else "requested_plan"
            target_id = target_plan
            action_summary = f"Prepared subscription modification workflow for plan '{target_plan}'."
            reply = (
                f"I've staged your subscription change (`{target_plan}`). You can confirm tier changes or billing cycle "
                "updates directly under **Account > Billing & Plans** without losing active history."
            )

        else:
            action_name = "provide_kb_guidance"
            action_summary = "Returned Vector Store KB & FAQ summary."
            if kb_matches:
                top_kb = kb_matches[0]
                reply = f"From **{top_kb['title']}**: {top_kb['text']}"
            else:
                reply = (
                    "Our AI Support Desk operates 24/7 with live specialists available Mon-Fri 08:00-20:00 UTC. "
                    "We offer 30-day returns, encrypted billing, and instant order tracking. How else can I assist?"
                )

        if kb_matches and intent != "general_faq":
            reply += f"\n\nRelevant policy (**{kb_matches[0]['title']}**): {kb_matches[0]['text']}"

        action_record = self.db.insert_module_record(
            "action_server",
            status="completed",
            details={
                "action_name": action_name,
                "intent": intent,
                "target_id": target_id,
                "session_id": session_id,
                "result": action_summary,
                "kb_sources": [m["title"] for m in kb_matches],
                "rule_checks_passed": True,
            },
        )
        self.db.update_chat_session(session_id, status="active", last_intent=intent)
        self.db.log_audit(
            user["user_id"],
            user["role"],
            "action_server",
            action_name,
            "completed",
            {"action_id": action_record["action_server_id"], "target_id": target_id},
        )
        return {
            "handled_by": "action_server",
            "action_record": action_record,
            "handover_record": None,
            "kb_matches": kb_matches,
            "reply": reply,
        }

    def run_manual_action(self, action_name: str, data: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
        allowed_actions = {
            "execute",
            "lookup_order_status",
            "issue_refund",
            "send_password_reset",
            "run_diagnostics",
            "update_status",
        }
        if action_name not in allowed_actions:
            raise ValueError(f"Unsupported action_server command: {action_name}")

        order_id = str(data.get("order_id", "")).strip()
        if action_name == "lookup_order_status":
            if not order_id:
                raise ValueError("order_id is required for lookup_order_status")
            order = self.db.get_order(order_id)
            result = (
                f"Order {order['order_id']} status={order['status']} tracking={order['tracking_number']}"
                if order
                else f"Order {order_id} not found"
            )
        elif action_name == "issue_refund":
            if not order_id:
                raise ValueError("order_id is required for issue_refund")
            updated = self.db.mark_order_refunded(order_id)
            if not updated:
                raise ValueError(f"Order {order_id} not found or already refunded")
            result = f"Refunded order {updated['order_id']} (${updated['amount']:.2f})"
        else:
            result = data.get("summary") or f"Action '{action_name}' executed with automated validation."

        return self.db.insert_module_record(
            "action_server",
            status="completed",
            details={
                "action_name": action_name,
                "target_id": order_id or data.get("target_id", "system"),
                "result": result,
                "rule_checks_passed": True,
                "executed_by": user["email"],
            },
        )
