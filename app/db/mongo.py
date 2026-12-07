"""MongoDB persistence layer (PyMongo with disk-persisted Mongomock fallback)."""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any

import mongomock
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError

from app.config import (
    MODULE_COLLECTIONS,
    MONGO_DB_NAME,
    MONGO_SNAPSHOT_PATH,
    MONGO_URI,
)
from app.security import hash_password, mask_pii, utc_iso


def _clean_doc(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if doc is None:
        return None
    out = dict(doc)
    out.pop("_id", None)
    return out


class MongoRepository:
    """Thread-safe MongoDB repository for all AI Customer Support Chatbot collections."""

    def __init__(
        self,
        mongo_uri: str = MONGO_URI,
        db_name: str = MONGO_DB_NAME,
        snapshot_path: Path | str | None = MONGO_SNAPSHOT_PATH,
        force_mock: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.snapshot_path = Path(snapshot_path) if snapshot_path else None
        self.backend_mode = "mongodb"

        client = None
        if not force_mock:
            try:
                candidate = MongoClient(mongo_uri, serverSelectionTimeoutMS=800)
                candidate.admin.command("ping")
                client = candidate
            except PyMongoError:
                client = None

        if client is None:
            self.backend_mode = "mongomock"
            client = mongomock.MongoClient()

        self.client = client
        self.db = self.client[db_name]

        if self.backend_mode == "mongomock":
            self._load_snapshot()

        self._ensure_indexes()
        self._seed_initial_data()

    def _load_snapshot(self) -> None:
        if not self.snapshot_path or not self.snapshot_path.exists():
            return
        try:
            raw = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
            for col_name, docs in raw.items():
                if docs:
                    self.db[col_name].insert_many(docs)
        except Exception:
            pass

    def _save_snapshot(self) -> None:
        if self.backend_mode != "mongomock" or not self.snapshot_path:
            return
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, list[dict[str, Any]]] = {}
        for col_name in self.db.list_collection_names():
            docs = [_clean_doc(d) for d in self.db[col_name].find({})]
            payload[col_name] = [d for d in docs if d is not None]
        self.snapshot_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _ensure_indexes(self) -> None:
        with self._lock:
            for collection, pk in MODULE_COLLECTIONS.items():
                self.db[collection].create_index([(pk, ASCENDING)], unique=True)
                self.db[collection].create_index([("createdAt", DESCENDING)])

            self.db["users"].create_index([("email", ASCENDING)], unique=True)
            self.db["users"].create_index([("user_id", ASCENDING)], unique=True)
            self.db["auth_sessions"].create_index([("jti", ASCENDING)], unique=True)
            self.db["chat_sessions"].create_index([("session_id", ASCENDING)], unique=True)
            self.db["chat_messages"].create_index([("session_id", ASCENDING), ("createdAt", ASCENDING)])
            self.db["support_orders"].create_index([("order_id", ASCENDING)], unique=True)
            self.db["kb_documents"].create_index([("doc_id", ASCENDING)], unique=True)
            self.db["audit_logs"].create_index([("createdAt", DESCENDING)])
            self.db["app_settings"].create_index([("key", ASCENDING)], unique=True)

    def _seed_initial_data(self) -> None:
        now = utc_iso()
        with self._lock:
            if self.db["users"].count_documents({}) == 0:
                demo_users = [
                    ("usr-admin-01", "admin@supportai.local", "System Admin", "admin", "Admin@123"),
                    ("usr-op-01", "operator@supportai.local", "Support Operator", "operator", "Operator@123"),
                    ("usr-an-01", "analyst@supportai.local", "Support Analyst", "analyst", "Analyst@123"),
                    ("usr-cust-01", "customer@supportai.local", "Alex Customer", "customer", "Customer@123"),
                ]
                for uid, email, name, role, pwd in demo_users:
                    self.db["users"].insert_one(
                        {
                            "user_id": uid,
                            "email": email,
                            "name": name,
                            "role": role,
                            "password_hash": hash_password(pwd),
                            "is_active": 1,
                            "createdAt": now,
                        }
                    )

            if self.db["support_orders"].count_documents({}) == 0:
                orders = [
                    ("ORD-1042", "Alex Customer", "Pro Wireless Headset", 149.99, "in_transit", "TRK-998812", "2026-12-08"),
                    ("ORD-1088", "Jordan Lee", "Mechanical Keyboard RGB", 119.00, "delivered", "TRK-774421", "2026-12-03"),
                    ("ORD-2015", "Sam Patel", "4K USB-C Dock", 89.50, "delayed", "TRK-551109", "2026-12-10"),
                    ("ORD-3091", "Taylor Kim", "Ergonomic Mouse", 59.00, "processing", "TRK-330044", "2026-12-09"),
                ]
                for oid, cname, item, amt, status, trk, eta in orders:
                    self.db["support_orders"].insert_one(
                        {
                            "order_id": oid,
                            "customer_name": cname,
                            "item": item,
                            "amount": amt,
                            "status": status,
                            "tracking_number": trk,
                            "eta": eta,
                            "refunded": 0,
                            "updatedAt": now,
                        }
                    )

            if self.db["app_settings"].count_documents({"key": "confidence_threshold"}) == 0:
                self.db["app_settings"].insert_one(
                    {"key": "confidence_threshold", "value": "0.45", "updatedAt": now}
                )

            seed_records = {
                "chat_interface": [
                    (
                        "uuid-chat-001",
                        "active",
                        {
                            "session_id": "sess-demo-001",
                            "channel": "web_widget",
                            "language": "en",
                            "pii_scrubbed": True,
                            "summary": "Customer inquired about order ORD-1042 shipment tracking.",
                        },
                    ),
                    (
                        "uuid-chat-002",
                        "completed",
                        {
                            "session_id": "sess-demo-002",
                            "channel": "web_widget",
                            "language": "en",
                            "pii_scrubbed": True,
                            "summary": "Automated password reset flow completed.",
                        },
                    ),
                ],
                "nlp_pipeline": [
                    (
                        "uuid-nlp-001",
                        "completed",
                        {
                            "keywords": ["order", "tracking", "delivery", "ORD-1042"],
                            "entities": {"order_id": ["ORD-1042"]},
                            "sentiment": "neutral",
                            "latency_ms": 3.4,
                            "pii_masked_count": 0,
                        },
                    ),
                    (
                        "uuid-nlp-002",
                        "completed",
                        {
                            "keywords": ["refund", "duplicate", "charge", "invoice"],
                            "entities": {"amount": ["$49.00"]},
                            "sentiment": "negative",
                            "latency_ms": 3.1,
                            "pii_masked_count": 1,
                        },
                    ),
                ],
                "intent_classifier": [
                    (
                        "uuid-intent-001",
                        "completed",
                        {
                            "predicted_intent": "order_status",
                            "confidence": 0.94,
                            "threshold": 0.45,
                            "model": "sklearn-tfidf-logreg-v2",
                            "latency_ms": 1.8,
                        },
                    ),
                    (
                        "uuid-intent-002",
                        "completed",
                        {
                            "predicted_intent": "billing_refund",
                            "confidence": 0.89,
                            "threshold": 0.45,
                            "model": "sklearn-tfidf-logreg-v2",
                            "latency_ms": 1.6,
                        },
                    ),
                ],
                "action_server": [
                    (
                        "uuid-action-001",
                        "completed",
                        {
                            "action_name": "lookup_order_status",
                            "target_id": "ORD-1042",
                            "result": "Order ORD-1042 is in_transit (TRK-998812)",
                            "rule_checks_passed": True,
                        },
                    ),
                ],
                "handover_system": [
                    (
                        "uuid-handover-001",
                        "pending",
                        {
                            "session_id": "sess-demo-003",
                            "reason": "Negative sentiment on delayed shipment ORD-2015",
                            "priority": "high",
                            "assigned_agent": "operator@supportai.local",
                            "transcript_preview": "Customer reported delayed package [EMAIL_REDACTED] needs urgent callback.",
                        },
                    ),
                ],
                "analytics": [
                    (
                        "uuid-analytics-001",
                        "active",
                        {
                            "snapshot_type": "daily_kpi",
                            "total_conversations": 2,
                            "automated_resolution_rate": 0.85,
                            "avg_latency_ms": 2.5,
                            "classifier_accuracy_target": 0.85,
                        },
                    ),
                ],
            }

            for collection, items in seed_records.items():
                pk = MODULE_COLLECTIONS[collection]
                if self.db[collection].count_documents({}) == 0:
                    for rec_id, status, details in items:
                        self.db[collection].insert_one(
                            {
                                pk: rec_id,
                                "id": rec_id,
                                "status": status,
                                "details": details,
                                "createdAt": now,
                                "updatedAt": now,
                            }
                        )

            if self.db["audit_logs"].count_documents({}) == 0:
                self.db["audit_logs"].insert_one(
                    {
                        "audit_id": f"aud-{uuid.uuid4().hex[:12]}",
                        "actor_id": "system",
                        "actor_role": "admin",
                        "module": "system",
                        "action": "initialize_database",
                        "outcome": "success",
                        "details": {"backend": self.backend_mode, "message": "MongoDB repository initialized"},
                        "createdAt": now,
                    }
                )
            self._save_snapshot()

    # ---- User & Auth Sessions ----
    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self._lock:
            doc = self.db["users"].find_one({"email": email.lower().strip()})
            return _clean_doc(doc)

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            return _clean_doc(self.db["users"].find_one({"user_id": user_id}))

    def create_user(self, email: str, name: str, role: str, password: str) -> dict[str, Any]:
        now = utc_iso()
        user_id = f"usr-{uuid.uuid4().hex[:10]}"
        doc = {
            "user_id": user_id,
            "email": email.lower().strip(),
            "name": name.strip(),
            "role": role,
            "password_hash": hash_password(password),
            "is_active": 1,
            "createdAt": now,
        }
        with self._lock:
            self.db["users"].insert_one(dict(doc))
            self._save_snapshot()
        doc.pop("password_hash", None)
        return doc

    def create_auth_session(self, jti: str, user_id: str, expires_at: str) -> None:
        now = utc_iso()
        with self._lock:
            self.db["auth_sessions"].insert_one(
                {
                    "jti": jti,
                    "user_id": user_id,
                    "created_at": now,
                    "last_active_at": now,
                    "expires_at": expires_at,
                    "revoked": 0,
                }
            )
            self._save_snapshot()

    def get_auth_session(self, jti: str) -> dict[str, Any] | None:
        with self._lock:
            return _clean_doc(self.db["auth_sessions"].find_one({"jti": jti}))

    def touch_auth_session(self, jti: str) -> None:
        with self._lock:
            self.db["auth_sessions"].update_one({"jti": jti}, {"$set": {"last_active_at": utc_iso()}})
            self._save_snapshot()

    def revoke_auth_session(self, jti: str) -> None:
        with self._lock:
            self.db["auth_sessions"].update_one({"jti": jti}, {"$set": {"revoked": 1}})
            self._save_snapshot()

    # ---- Settings ----
    def get_setting(self, key: str, default: str = "") -> str:
        with self._lock:
            doc = self.db["app_settings"].find_one({"key": key})
            return str(doc["value"]) if doc else default

    def set_setting(self, key: str, value: str) -> None:
        with self._lock:
            self.db["app_settings"].update_one(
                {"key": key},
                {"$set": {"key": key, "value": value, "updatedAt": utc_iso()}},
                upsert=True,
            )
            self._save_snapshot()

    # ---- 6 Module Collections CRUD ----
    def insert_module_record(
        self,
        collection: str,
        status: str,
        details: dict[str, Any],
        record_id: str | None = None,
    ) -> dict[str, Any]:
        if collection not in MODULE_COLLECTIONS:
            raise ValueError(f"Unknown collection: {collection}")
        pk = MODULE_COLLECTIONS[collection]
        rec_id = record_id or f"uuid-{uuid.uuid4().hex[:12]}"
        now = utc_iso()
        doc = {
            pk: rec_id,
            "id": rec_id,
            "status": status,
            "details": details,
            "createdAt": now,
            "updatedAt": now,
        }
        with self._lock:
            self.db[collection].insert_one(dict(doc))
            self._save_snapshot()
        return doc

    def update_module_record(
        self,
        collection: str,
        record_id: str,
        status: str | None = None,
        details_patch: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if collection not in MODULE_COLLECTIONS:
            raise ValueError(f"Unknown collection: {collection}")
        pk = MODULE_COLLECTIONS[collection]
        with self._lock:
            existing = _clean_doc(self.db[collection].find_one({pk: record_id}))
            if existing is None:
                return None
            new_details = dict(existing.get("details", {}))
            if details_patch:
                new_details.update(details_patch)
            new_status = status or existing["status"]
            now = utc_iso()
            self.db[collection].update_one(
                {pk: record_id},
                {"$set": {"status": new_status, "details": new_details, "updatedAt": now}},
            )
            self._save_snapshot()
            existing["status"] = new_status
            existing["details"] = new_details
            existing["updatedAt"] = now
            return existing

    def list_module_records(
        self,
        collection: str,
        search: str = "",
        status_filter: str = "",
        sort_by: str = "createdAt",
        sort_dir: str = "desc",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if collection not in MODULE_COLLECTIONS:
            raise ValueError(f"Unknown collection: {collection}")
        pk = MODULE_COLLECTIONS[collection]
        allowed_sort = {pk, "status", "createdAt", "updatedAt"}
        sort_field = sort_by if sort_by in allowed_sort else "createdAt"
        direction = ASCENDING if sort_dir.lower() == "asc" else DESCENDING

        query: dict[str, Any] = {}
        if status_filter:
            query["status"] = status_filter

        with self._lock:
            docs = [
                _clean_doc(d)
                for d in self.db[collection].find(query).sort(sort_field, direction).limit(limit * 3)
            ]
        cleaned = [d for d in docs if d is not None]
        if search:
            term = search.lower()
            cleaned = [
                d
                for d in cleaned
                if term in str(d.get(pk, "")).lower()
                or term in str(d.get("status", "")).lower()
                or term in json.dumps(d.get("details", {})).lower()
            ]
        return cleaned[:limit]

    def delete_module_record(self, collection: str, record_id: str) -> bool:
        if collection not in MODULE_COLLECTIONS:
            raise ValueError(f"Unknown collection: {collection}")
        pk = MODULE_COLLECTIONS[collection]
        with self._lock:
            res = self.db[collection].delete_one({pk: record_id})
            self._save_snapshot()
            return res.deleted_count > 0

    # ---- Chat Sessions & Messages ----
    def create_chat_session(self, user_id: str, title: str = "Support Conversation") -> dict[str, Any]:
        now = utc_iso()
        session_id = f"sess-{uuid.uuid4().hex[:10]}"
        safe_title, _ = mask_pii(title)
        doc = {
            "session_id": session_id,
            "user_id": user_id,
            "title": safe_title[:120],
            "status": "active",
            "last_intent": None,
            "handover_id": None,
            "createdAt": now,
            "updatedAt": now,
        }
        with self._lock:
            self.db["chat_sessions"].insert_one(dict(doc))
            self._save_snapshot()
        return doc

    def get_chat_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return _clean_doc(self.db["chat_sessions"].find_one({"session_id": session_id}))

    def list_chat_sessions(self, user_id: str | None = None) -> list[dict[str, Any]]:
        query = {"user_id": user_id} if user_id else {}
        with self._lock:
            docs = [_clean_doc(d) for d in self.db["chat_sessions"].find(query).sort("updatedAt", DESCENDING)]
            return [d for d in docs if d is not None]

    def update_chat_session(
        self,
        session_id: str,
        status: str | None = None,
        last_intent: str | None = None,
        handover_id: str | None = None,
    ) -> None:
        updates: dict[str, Any] = {"updatedAt": utc_iso()}
        if status is not None:
            updates["status"] = status
        if last_intent is not None:
            updates["last_intent"] = last_intent
        if handover_id is not None:
            updates["handover_id"] = handover_id
        with self._lock:
            self.db["chat_sessions"].update_one({"session_id": session_id}, {"$set": updates})
            self._save_snapshot()

    def add_chat_message(
        self,
        session_id: str,
        sender: str,
        content: str,
        intent: str | None = None,
        confidence: float | None = None,
        latency_ms: float | None = None,
        pii_redacted: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        doc = {
            "message_id": f"msg-{uuid.uuid4().hex[:12]}",
            "session_id": session_id,
            "sender": sender,
            "content": content,
            "intent": intent,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "pii_redacted": pii_redacted,
            "metadata": metadata or {},
            "createdAt": utc_iso(),
        }
        with self._lock:
            self.db["chat_messages"].insert_one(dict(doc))
            self._save_snapshot()
        return doc

    def list_chat_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            docs = [
                _clean_doc(d)
                for d in self.db["chat_messages"].find({"session_id": session_id}).sort("createdAt", ASCENDING)
            ]
            return [d for d in docs if d is not None]

    def get_all_chat_messages(self) -> list[dict[str, Any]]:
        with self._lock:
            docs = [_clean_doc(d) for d in self.db["chat_messages"].find({}).sort("createdAt", DESCENDING)]
            return [d for d in docs if d is not None]

    # ---- Orders ----
    def get_order(self, order_id: str) -> dict[str, Any] | None:
        pattern = re.compile(f"^{re.escape(order_id.strip())}$", re.IGNORECASE)
        with self._lock:
            return _clean_doc(self.db["support_orders"].find_one({"order_id": pattern}))

    def list_orders(self) -> list[dict[str, Any]]:
        with self._lock:
            docs = [_clean_doc(d) for d in self.db["support_orders"].find({}).sort("order_id", ASCENDING)]
            return [d for d in docs if d is not None]

    def mark_order_refunded(self, order_id: str) -> dict[str, Any] | None:
        pattern = re.compile(f"^{re.escape(order_id.strip())}$", re.IGNORECASE)
        with self._lock:
            existing = _clean_doc(self.db["support_orders"].find_one({"order_id": pattern}))
            if existing is None or existing.get("refunded", 0) == 1:
                return None
            now = utc_iso()
            self.db["support_orders"].update_one(
                {"order_id": existing["order_id"]},
                {"$set": {"status": "refunded", "refunded": 1, "updatedAt": now}},
            )
            self._save_snapshot()
            existing["status"] = "refunded"
            existing["refunded"] = 1
            existing["updatedAt"] = now
            return existing

    # ---- Knowledge Base Documents ----
    def insert_kb_document(
        self,
        title: str,
        filename: str,
        mime_type: str,
        chunk_count: int,
        pii_redacted: int,
        uploaded_by: str,
        preview: str,
        doc_id: str | None = None,
    ) -> dict[str, Any]:
        doc = {
            "doc_id": doc_id or f"doc-{uuid.uuid4().hex[:10]}",
            "title": title,
            "filename": filename,
            "mime_type": mime_type,
            "chunk_count": chunk_count,
            "pii_redacted": pii_redacted,
            "uploaded_by": uploaded_by,
            "preview": preview[:240],
            "createdAt": utc_iso(),
        }
        with self._lock:
            self.db["kb_documents"].insert_one(dict(doc))
            self._save_snapshot()
        return doc

    def list_kb_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            docs = [_clean_doc(d) for d in self.db["kb_documents"].find({}).sort("createdAt", DESCENDING)]
            return [d for d in docs if d is not None]

    # ---- Compliance Audit Logs ----
    def log_audit(
        self,
        actor_id: str,
        actor_role: str,
        module: str,
        action: str,
        outcome: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        doc = {
            "audit_id": f"aud-{uuid.uuid4().hex[:12]}",
            "actor_id": actor_id,
            "actor_role": actor_role,
            "module": module,
            "action": action,
            "outcome": outcome,
            "details": details or {},
            "createdAt": utc_iso(),
        }
        with self._lock:
            self.db["audit_logs"].insert_one(dict(doc))
            self._save_snapshot()
        return doc

    def list_audit_logs(self, module: str = "", limit: int = 100) -> list[dict[str, Any]]:
        query = {"module": module} if module else {}
        with self._lock:
            docs = [
                _clean_doc(d)
                for d in self.db["audit_logs"].find(query).sort("createdAt", DESCENDING).limit(limit)
            ]
            return [d for d in docs if d is not None]
