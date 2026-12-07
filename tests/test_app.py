"""Comprehensive test suite for MongoDB + Vector Store + Scikit-learn AI Customer Support Chatbot."""

from __future__ import annotations

import io
from datetime import timedelta
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.config import PROJECT_ID
from app.main import create_app
from app.security import mask_pii, utc_iso, utc_now


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        mongo_db_name="test_ai_support_chatbot",
        snapshot_path=tmp_path / "mongo_snapshot.json",
        vector_index_path=tmp_path / "vector_index.pkl",
        force_mock_db=True,
    )
    return TestClient(app)


def _login(client: TestClient, email: str, password: str) -> str:
    res = client.post("/api/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def test_health_and_frontend(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"
    assert res.json()["db_backend"] in {"mongodb", "mongomock"}

    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "AI Customer Support Chatbot" in index_res.text


def test_pii_masking() -> None:
    sample = "Contact me at john.doe@example.com or 555-867-5309, SSN 123-45-6789."
    scrubbed, counts = mask_pii(sample)
    assert "john.doe@example.com" not in scrubbed
    assert "555-867-5309" not in scrubbed
    assert "123-45-6789" not in scrubbed
    assert counts["emails"] == 1
    assert counts["phones"] == 1
    assert counts["ssns"] == 1


def test_four_role_rbac_and_inactivity_expiry(client: TestClient) -> None:
    # Unauthenticated request rejected
    unauth = client.post(
        "/api/chat-interface",
        json={"action": "execute", "data": {}, "projectId": PROJECT_ID},
    )
    assert unauth.status_code == 401

    # Customer cannot access operator/admin/analyst dashboards
    cust_token = _login(client, "customer@supportai.local", "Customer@123")
    assert (
        client.get("/api/nlp-pipeline", headers={"Authorization": f"Bearer {cust_token}"}).status_code
        == 403
    )

    # Analyst has read-only access to dashboards & analytics, blocked from mutations
    analyst_token = _login(client, "analyst@supportai.local", "Analyst@123")
    assert (
        client.get("/api/analytics", headers={"Authorization": f"Bearer {analyst_token}"}).status_code
        == 200
    )
    assert (
        client.get("/api/audit-logs", headers={"Authorization": f"Bearer {analyst_token}"}).status_code
        == 200
    )
    assert (
        client.post(
            "/api/nlp-pipeline",
            headers={"Authorization": f"Bearer {analyst_token}"},
            json={"action": "execute", "data": {}, "projectId": PROJECT_ID},
        ).status_code
        == 403
    )

    # Operator can mutate modules, but cannot delete (admin-only)
    op_token = _login(client, "operator@supportai.local", "Operator@123")
    assert (
        client.get("/api/nlp-pipeline", headers={"Authorization": f"Bearer {op_token}"}).status_code
        == 200
    )
    assert (
        client.post(
            "/api/chat-interface",
            headers={"Authorization": f"Bearer {op_token}"},
            json={"action": "delete", "data": {"id": "uuid-chat-001"}, "projectId": PROJECT_ID},
        ).status_code
        == 403
    )

    # Simulate 25-hour inactivity expiry
    db = client.app.state.db
    stale_ts = utc_iso(utc_now() - timedelta(hours=25))
    db.db["auth_sessions"].update_many({}, {"$set": {"last_active_at": stale_ts}})
    expired = client.get("/api/auth/me", headers={"Authorization": f"Bearer {op_token}"})
    assert expired.status_code == 401


def test_sklearn_nlp_latency_and_accuracy(client: TestClient) -> None:
    admin_token = _login(client, "admin@supportai.local", "Admin@123")
    res = client.post(
        "/api/intent-classifier",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"action": "evaluate_model", "data": {}, "projectId": PROJECT_ID},
    )
    assert res.status_code == 200
    bench = res.json()["result"]
    assert bench["accuracy"] >= 0.85, f"Accuracy too low: {bench}"
    assert bench["max_latency_ms"] < 1500.0, f"Latency exceeded 1.5s: {bench}"


def test_docx_upload_pii_scrubbing_and_vector_search(client: TestClient) -> None:
    op_token = _login(client, "operator@supportai.local", "Operator@123")
    headers = {"Authorization": f"Bearer {op_token}"}

    # Generate an in-memory DOCX containing support guidance + PII
    doc = Document()
    doc.add_paragraph(
        "Enterprise SLA Guarantee: Priority warranty replacements ship within 24 hours. "
        "For escalation contact supervisor@company.local or 800-555-0199."
    )
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    upload_res = client.post(
        "/api/documents/upload",
        headers=headers,
        data={"title": "Enterprise Warranty SLA"},
        files={
            "file": (
                "sla_policy.docx",
                buf.read(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload_res.status_code == 200, upload_res.text
    up_body = upload_res.json()
    assert up_body["document"]["chunk_count"] >= 1
    assert up_body["document"]["pii_redacted"] >= 2
    assert "supervisor@company.local" not in up_body["document"]["preview"]

    # Search Vector Store
    search_res = client.post(
        "/api/documents/search",
        headers=headers,
        json={"query": "priority warranty replacement shipping SLA", "top_k": 3},
    )
    assert search_res.status_code == 200
    matches = search_res.json()["matches"]
    assert any(m["title"] == "Enterprise Warranty SLA" for m in matches)

    # Executable upload rejected
    bad_res = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": ("payload.exe", b"MZ...", "application/x-msdownload")},
    )
    assert bad_res.status_code == 400


@pytest.mark.parametrize(
    "endpoint,expected_phrase",
    [
        ("/api/chat-interface", "Chat Interface updated successfully"),
        ("/api/nlp-pipeline", "NLP Pipeline updated successfully"),
        ("/api/intent-classifier", "Intent Classifier updated successfully"),
        ("/api/action-server", "Action Server updated successfully"),
        ("/api/handover-system", "Handover System updated successfully"),
        ("/api/analytics", "Analytics updated successfully"),
    ],
)
def test_all_six_module_routes_and_validation(
    client: TestClient, endpoint: str, expected_phrase: str
) -> None:
    op_token = _login(client, "operator@supportai.local", "Operator@123")
    headers = {"Authorization": f"Bearer {op_token}"}

    res = client.post(
        endpoint,
        headers=headers,
        json={"action": "execute", "data": {}, "projectId": PROJECT_ID},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["success"] is True
    assert expected_phrase in body["message"]

    bad = client.post(
        endpoint,
        headers=headers,
        json={"action": "execute", "data": {}, "projectId": "wrong-project"},
    )
    assert bad.status_code == 400
    assert bad.json()["success"] is False

    bad_mime = client.post(
        endpoint,
        headers=headers,
        json={
            "action": "execute",
            "data": {"filename": "malware.exe", "mime_type": "application/x-msdownload"},
            "projectId": PROJECT_ID,
        },
    )
    assert bad_mime.status_code == 400

    listed = client.get(endpoint, headers=headers)
    assert listed.status_code == 200
    assert listed.json()["count"] >= 1


def test_end_to_end_chat_vector_kb_action_and_handover(client: TestClient) -> None:
    cust_token = _login(client, "customer@supportai.local", "Customer@123")
    cust_headers = {"Authorization": f"Bearer {cust_token}"}

    # 1. Order lookup
    r1 = client.post(
        "/api/chat/message",
        headers=cust_headers,
        json={"message": "Where is my order ORD-1042?", "projectId": PROJECT_ID},
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["pipeline_trace"]["intent_classifier"]["predicted_intent"] == "order_status"
    assert d1["pipeline_trace"]["handled_by"] == "action_server"
    assert "TRK-998812" in d1["assistant_message"]["content"]

    # 2. Refund with PII scrubbing
    r2 = client.post(
        "/api/chat/message",
        headers=cust_headers,
        json={
            "message": "My email is alice@example.com, please refund order ORD-3091",
            "session_id": d1["session_id"],
            "projectId": PROJECT_ID,
        },
    )
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert "alice@example.com" not in d2["user_message"]["content"]
    assert "[EMAIL_REDACTED]" in d2["user_message"]["content"]
    assert d2["user_message"]["pii_redacted"] >= 1

    # 3. Human escalation
    r3 = client.post(
        "/api/chat/message",
        headers=cust_headers,
        json={
            "message": "Let me speak to a human agent right now",
            "session_id": d1["session_id"],
            "projectId": PROJECT_ID,
        },
    )
    assert r3.status_code == 200, r3.text
    d3 = r3.json()
    assert d3["pipeline_trace"]["handled_by"] == "handover_system"
    handover_id = d3["pipeline_trace"]["handover_record"]["handover_system_id"]

    # 4. Operator resolves handover & Analyst reads analytics
    op_token = _login(client, "operator@supportai.local", "Operator@123")
    resolve_res = client.post(
        "/api/handover-system",
        headers={"Authorization": f"Bearer {op_token}"},
        json={"action": "resolve", "data": {"id": handover_id}, "projectId": PROJECT_ID},
    )
    assert resolve_res.status_code == 200
    assert resolve_res.json()["record"]["status"] == "completed"

    analyst_token = _login(client, "analyst@supportai.local", "Analyst@123")
    analytics_res = client.get(
        "/api/analytics", headers={"Authorization": f"Bearer {analyst_token}"}
    )
    assert analytics_res.status_code == 200
    kpis = analytics_res.json()["live_kpis"]
    assert kpis["vector_store"]["total_chunks"] >= 4
    assert kpis["pii_redacted_total"] >= 1
    assert kpis["audit_log_count"] >= 1
