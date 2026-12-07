"""Pandas/NumPy analytics engine across MongoDB collections and Vector Store."""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.config import MODULE_COLLECTIONS
from app.db.mongo import MongoRepository
from app.db.vector_store import VectorStore


class AnalyticsEngineService:
    """Computes real-time KPIs across conversations, NLP latency, intents, handovers, and KB docs."""

    def __init__(self, db: MongoRepository, vector_store: VectorStore) -> None:
        self.db = db
        self.vector_store = vector_store

    def compute_kpis(self) -> dict[str, Any]:
        sessions = self.db.list_chat_sessions()
        messages = self.db.get_all_chat_messages()
        handovers = self.db.list_module_records("handover_system", limit=500)
        actions = self.db.list_module_records("action_server", limit=500)
        nlp_records = self.db.list_module_records("nlp_pipeline", limit=500)
        intent_records = self.db.list_module_records("intent_classifier", limit=500)
        audit_logs = self.db.list_audit_logs(limit=500)
        kb_docs = self.db.list_kb_documents()

        collection_counts = {
            name: len(self.db.list_module_records(name, limit=1000))
            for name in MODULE_COLLECTIONS
        }

        latencies: list[float] = []
        for rec in nlp_records + intent_records:
            lat = rec["details"].get("latency_ms")
            if isinstance(lat, (int, float)):
                latencies.append(float(lat))
        for msg in messages:
            if isinstance(msg.get("latency_ms"), (int, float)):
                latencies.append(float(msg["latency_ms"]))
        lat_series = pd.Series(latencies, dtype="float64") if latencies else pd.Series([0.0])

        confidences: list[float] = []
        intents_list: list[str] = []
        for rec in intent_records:
            conf = rec["details"].get("confidence")
            pred = rec["details"].get("predicted_intent")
            if isinstance(conf, (int, float)):
                confidences.append(float(conf))
            if isinstance(pred, str) and pred:
                intents_list.append(pred)
        for msg in messages:
            if msg.get("sender") == "user" and msg.get("intent"):
                intents_list.append(str(msg["intent"]))
            if isinstance(msg.get("confidence"), (int, float)):
                confidences.append(float(msg["confidence"]))

        conf_series = pd.Series(confidences, dtype="float64") if confidences else pd.Series([0.0])
        intent_counts = pd.Series(intents_list).value_counts().to_dict() if intents_list else {}

        total_sessions = max(len(sessions), collection_counts["chat_interface"])
        pending_handovers = sum(1 for h in handovers if h["status"] in {"pending", "active", "escalated"})
        resolved_handovers = sum(1 for h in handovers if h["status"] == "completed")
        escalated_sessions = sum(1 for s in sessions if s["status"] == "escalated")

        auto_resolved = max(0, total_sessions - escalated_sessions)
        automation_rate = round(auto_resolved / total_sessions, 4) if total_sessions > 0 else 1.0
        pii_scrubbed_messages = sum(int(m.get("pii_redacted", 0)) for m in messages)
        pii_scrubbed_nlp = sum(int(r["details"].get("pii_masked_count", 0)) for r in nlp_records)
        pii_scrubbed_docs = sum(int(d.get("pii_redacted", 0)) for d in kb_docs)

        return {
            "db_backend": self.db.backend_mode,
            "vector_store": self.vector_store.stats(),
            "kb_documents_uploaded": len(kb_docs),
            "total_sessions": total_sessions,
            "total_messages": len(messages),
            "automated_actions": len(actions),
            "pending_handovers": pending_handovers,
            "resolved_handovers": resolved_handovers,
            "automation_resolution_rate": automation_rate,
            "avg_inference_latency_ms": round(float(lat_series.mean()), 3),
            "p95_inference_latency_ms": round(float(lat_series.quantile(0.95)), 3),
            "avg_confidence": round(float(conf_series.mean()), 4),
            "pii_redacted_total": pii_scrubbed_messages + pii_scrubbed_nlp + pii_scrubbed_docs,
            "audit_log_count": len(audit_logs),
            "intent_distribution": intent_counts,
            "collection_counts": collection_counts,
        }
