# AI Customer Support Chatbot

An intelligent, full-stack **AI Customer Support Chatbot** and operations portal built with **FastAPI**, **Scikit-learn** (with optional Hugging Face embeddings/transformers), **Pandas**, **MongoDB** (with disk-persisted `mongomock` fallback), and a semantic **Vector Store**. It understands customer queries via NLU, automates common support tasks (order tracking, refunds, password resets, diagnostics, knowledge base Q&A), and escalates complex or urgent issues to human agents with full compliance audit trails.

---

## Key Features

- **6 Core Modules & Dashboards:**
  - **Chat Interface** (`chat_interface`): Live conversational assistant, session history, and real-time pipeline inspection.
  - **NLP Pipeline** (`nlp_pipeline`): Text sanitization, keyword & entity extraction (`order_id`, `amount`, `error_code`, `plan`), sentiment/urgency scoring, and automatic PII masking.
  - **Intent Classifier** (`intent_classifier`): Scikit-learn `TfidfVectorizer` + `LogisticRegression` classifier across 8 support intents (`order_status`, `billing_refund`, `technical_issue`, `account_access`, `subscription_change`, `shipping_delay`, `human_escalation`, `general_faq`), with confidence thresholding and built-in accuracy/latency benchmarking.
  - **Action Server** (`action_server`): Rule-validated automated fulfillment (order lookup, refund processing, MFA/password reset dispatch, diagnostics, and Vector Store KB responses).
  - **Handover System** (`handover_system`): Priority escalation queue (`low`, `medium`, `high`, `critical`) for low-confidence, unknown, or explicit human-agent requests, with operator resolution tracking.
  - **Analytics & Audit** (`analytics`): Real-time Pandas KPIs (automation rate, average/P95 latency, confidence, PII masked, intent distribution, collection volumes) and immutable compliance audit logs.
- **PDF / DOCX / TXT Knowledge Base Ingestion & Vector Store:**
  - Upload `.pdf` (`pypdf`), `.docx` (`python-docx`), `.txt`, `.csv`, or `.json` support documents.
  - Strict MIME-type & file-extension validation blocks executables (`.exe`, `.bat`, `.sh`, `.js`, etc.).
  - Automatic PII scrubbing before chunking and indexing into the Scikit-learn TF-IDF Vector Store (`data/vector_index.pkl`).
- **Security & 4-Role RBAC:**
  - Salted PBKDF2-HMAC-SHA256 password hashing and HMAC-SHA256 JWT tokens with **24-hour inactivity expiry**.
  - Automatic PII redaction (`[EMAIL_REDACTED]`, `[PHONE_REDACTED]`, `[SSN_REDACTED]`, `[CARD_REDACTED]`) on ingestion.
  - Role boundaries across **`admin`**, **`operator`**, **`analyst`** (read-only dashboards & analytics), and **`customer`**.

---

## Project Structure

```text
shivamapar/
├── app/
│   ├── __init__.py
│   ├── config.py                    # Environment config, constants, RBAC roles, MIME allowlists
│   ├── main.py                      # FastAPI entry point, exception handlers, static SPA mount
│   ├── schemas.py                   # Pydantic request/response schemas
│   ├── security.py                  # PBKDF2, JWT (24h expiry), RBAC guards, PII masking, MIME checks
│   ├── db/
│   │   ├── __init__.py
│   │   ├── mongo.py                 # PyMongo repository with disk-persisted mongomock fallback
│   │   └── vector_store.py          # Semantic Vector Store for KB chunks & RAG retrieval
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_parser.py       # PDF/DOCX/TXT text extraction, chunking & PII scrubbing
│   │   ├── nlp_pipeline.py          # Keywords, entities, sentiment & latency tracking
│   │   ├── intent_classifier.py     # Scikit-learn TF-IDF + LogisticRegression classifier
│   │   ├── action_server.py         # Automated fulfillment + Vector KB answers
│   │   ├── handover_system.py       # Escalation routing & resolution workflow
│   │   └── analytics_engine.py      # Pandas KPI & compliance metrics aggregator
│   └── routes/
│       ├── __init__.py
│       ├── auth.py                  # /api/auth/login, /register, /me, /logout
│       ├── chat.py                  # /api/chat/sessions, /api/chat/message, /orders, /audit-logs
│       ├── documents.py             # /api/documents/upload, /api/documents, /api/documents/search
│       └── modules.py               # POST & GET endpoints for all 6 modules
├── static/
│   ├── index.html                   # Responsive Single Page App (SPA)
│   ├── styles.css                   # UI styles & responsive layout
│   └── app.js                       # Role-aware SPA controller
├── tests/
│   └── test_app.py                  # End-to-end pytest suite
├── pyproject.toml                   # Pytest configuration
├── requirements.txt                 # Python dependencies
└── shiva.py                         # Uvicorn server launcher
```

---

## Quickstart

### 1. Install Dependencies
*(If `pip.exe` is blocked by Windows Application Control, invoke `pip` via `python -m pip`.)*

```powershell
python -m pip install -r requirements.txt
```

### 2. Run the Server
```powershell
python shiva.py
```
*(Or with explicit Python 3.12 path: `C:\Users\Shivam\AppData\Local\Programs\Python\Python312\python.exe shiva.py`)*

Open **`http://127.0.0.1:8000`** in your browser.

> **MongoDB Behavior:** If a MongoDB instance is reachable at `CHATBOT_MONGO_URI` (default `mongodb://localhost:27017`), the app connects directly with `pymongo`. If no MongoDB server is running locally, it automatically falls back to `mongomock` and persists state to `data/mongo_snapshot.json`.

---

## Demo Accounts & Role Permissions

You can sign in via the login form or use the **Quick Demo Role Access** buttons on the Sign-In page:

| Role | Email | Password | Access Scope |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin@supportai.local` | `Admin@123` | Full access: live chat, KB upload, all 6 module dashboards, threshold updates, record deletion |
| **Operator** | `operator@supportai.local` | `Operator@123` | Live chat, KB upload, execute actions across all 6 modules, resolve handovers, view analytics & audit logs |
| **Analyst** | `analyst@supportai.local` | `Analyst@123` | Read-only access to all 6 module dashboards, Knowledge Base list, Analytics KPIs, and Compliance Audit Trail |
| **Customer** | `customer@supportai.local` | `Customer@123` | Live Chat Assistant, own conversation history, Vector Store search, and ticket attachment upload |

### Seeded Demo Orders (for Action Server Testing)
- `ORD-1042` — *Pro Wireless Headset* (`in_transit`, `TRK-998812`)
- `ORD-1088` — *Mechanical Keyboard RGB* (`delivered`, `TRK-774421`)
- `ORD-2015` — *4K USB-C Dock* (`delayed`, `TRK-551109`)
- `ORD-3091` — *Ergonomic Mouse* (`processing`, `TRK-330044`)

---

## API Overview

Interactive Swagger docs are available at **`http://127.0.0.1:8000/docs`** when running.

- **Health:** `GET /health`
- **Auth:** `POST /api/auth/login`, `POST /api/auth/register`, `GET /api/auth/me`, `POST /api/auth/logout`
- **Live Chat & Operations:**
  - `POST /api/chat/sessions`, `GET /api/chat/sessions`, `GET /api/chat/sessions/{session_id}/messages`
  - `POST /api/chat/message`
  - `GET /api/orders`, `GET /api/audit-logs`
- **Documents & Vector Store:**
  - `POST /api/documents/upload` (multipart `.pdf`, `.docx`, `.txt`, `.csv`, `.json`)
  - `GET /api/documents`
  - `POST /api/documents/search`
- **Module Endpoints (`POST` & `GET`, Bearer token required):**
  - `/api/chat-interface`
  - `/api/nlp-pipeline`
  - `/api/intent-classifier`
  - `/api/action-server`
  - `/api/handover-system`
  - `/api/analytics`

Standard module `POST` payload:
```json
{
  "action": "execute",
  "data": {},
  "projectId": "ai-support-chatbot"
}
```

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CHATBOT_MONGO_URI` | `mongodb://localhost:27017` | MongoDB / Atlas connection string |
| `CHATBOT_MONGO_DB` | `ai_support_chatbot` | MongoDB database name |
| `CHATBOT_DATA_DIR` | `./data` | Directory for local snapshots and vector index |
| `CHATBOT_USE_HF` | `false` | Set `true` to enable Hugging Face `sentence-transformers` / `transformers` (when installed) |
| `CHATBOT_JWT_SECRET` | dev secret | Secret key used to sign HS256 JWT tokens (set a strong secret in production) |

---

## Running Tests

Run the automated test suite (`tests/test_app.py`) covering 4-role RBAC, 24-hour inactivity expiry, PII masking, `.docx` parsing + Vector Store search, executable MIME blocking, Scikit-learn latency/accuracy benchmarks, all 6 module APIs, and end-to-end chat workflows:

```powershell
python -m pytest -v
```
#   A I - c u s t o m e r - s u p p o r t - c h a t b o t  
 