"""Application configuration and constants for AI Customer Support Chatbot."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CHATBOT_DATA_DIR", BASE_DIR / "data"))
STATIC_DIR = BASE_DIR / "static"

# MongoDB & Vector Store configuration
MONGO_URI = os.environ.get("CHATBOT_MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.environ.get("CHATBOT_MONGO_DB", "ai_support_chatbot")
MONGO_SNAPSHOT_PATH = Path(
    os.environ.get("CHATBOT_MONGO_SNAPSHOT", DATA_DIR / "mongo_snapshot.json")
)
VECTOR_INDEX_PATH = Path(
    os.environ.get("CHATBOT_VECTOR_INDEX", DATA_DIR / "vector_index.pkl")
)
USE_HF_EMBEDDINGS = os.environ.get("CHATBOT_USE_HF", "false").lower() == "true"

PROJECT_ID = "ai-support-chatbot"
APP_TITLE = "AI Customer Support Chatbot"
APP_VERSION = "2.0.0"

JWT_SECRET = os.environ.get(
    "CHATBOT_JWT_SECRET",
    "ai-customer-support-chatbot-dev-secret-change-in-prod-2026",
)
SESSION_INACTIVITY_HOURS = 24
PBKDF2_ITERATIONS = 120_000

MAX_INFERENCE_LATENCY_SECONDS = 1.5
DEFAULT_CONFIDENCE_THRESHOLD = 0.45

ALLOWED_ATTACHMENT_MIME_TYPES = frozenset(
    {
        "text/plain",
        "application/pdf",
        "application/json",
        "text/csv",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
)
ALLOWED_DOCUMENT_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".csv", ".json"})

MODULE_COLLECTIONS = {
    "chat_interface": "chat_interface_id",
    "nlp_pipeline": "nlp_pipeline_id",
    "intent_classifier": "intent_classifier_id",
    "action_server": "action_server_id",
    "handover_system": "handover_system_id",
    "analytics": "analytics_id",
}

MODULE_DISPLAY_NAMES = {
    "chat_interface": "Chat Interface",
    "nlp_pipeline": "NLP Pipeline",
    "intent_classifier": "Intent Classifier",
    "action_server": "Action Server",
    "handover_system": "Handover System",
    "analytics": "Analytics",
}

VALID_ROLES = frozenset({"admin", "operator", "analyst", "customer"})
VALID_STATUSES = frozenset({"active", "pending", "completed", "escalated", "archived", "failed"})
