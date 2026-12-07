# AI Customer Support Chatbot

An intelligent, full-stack **AI Customer Support Chatbot and Operations Portal** built using **FastAPI, Scikit-learn, Pandas, MongoDB, and Semantic Vector Search**.

The system understands customer queries through Natural Language Understanding (NLU), automates common customer support operations, retrieves answers from an uploaded knowledge base, and escalates complex or urgent issues to human agents.

It includes a responsive web dashboard, role-based access control, conversation management, analytics, and compliance audit logging.

---

## Key Features

### 1. Six Core Modules & Dashboards

- **Chat Interface (`chat_interface`)**
  - Interactive AI-powered customer support.
  - Conversation and session history.
  - Real-time processing pipeline inspection.

- **NLP Pipeline (`nlp_pipeline`)**
  - Text sanitization and preprocessing.
  - Keyword and entity extraction.
  - Sentiment and urgency detection.
  - Automatic Personally Identifiable Information (PII) masking.
  - Entity recognition for order IDs, amounts, error codes, and subscription plans.

- **Intent Classifier (`intent_classifier`)**
  - Scikit-learn TF-IDF Vectorizer.
  - Logistic Regression classification.
  - Confidence thresholding.
  - Accuracy and latency benchmarking.

  Supported intents:
  - `order_status`
  - `billing_refund`
  - `technical_issue`
  - `account_access`
  - `subscription_change`
  - `shipping_delay`
  - `human_escalation`
  - `general_faq`

- **Action Server (`action_server`)**
  - Automated order lookup.
  - Refund processing workflows.
  - Password reset and MFA request dispatch.
  - Technical diagnostics.
  - Knowledge Base responses using Vector Store retrieval.

- **Handover System (`handover_system`)**
  - Automatic escalation of complex queries.
  - Priority-based ticket management.
  - Four escalation levels: `low`, `medium`, `high`, and `critical`.
  - Human operator assignment and resolution tracking.

- **Analytics & Audit (`analytics`)**
  - Real-time performance metrics.
  - Automation rate.
  - Average and P95 response latency.
  - Intent confidence scores.
  - PII masking statistics.
  - Intent distribution.
  - Collection volumes and compliance audit logs.

### 2. Knowledge Base & Semantic Vector Store

Upload support documents in the following formats:

- PDF (`.pdf`)
- Microsoft Word (`.docx`)
- Text (`.txt`)
- CSV (`.csv`)
- JSON (`.json`)

Features include:

- Document text extraction.
- Automatic PII scrubbing.
- Text chunking and indexing.
- TF-IDF-based semantic retrieval.
- Knowledge Base search and response generation.
- Persistent Vector Store using `data/vector_index.pkl`.
- File extension and MIME-type validation.
- Blocking of potentially dangerous file types such as `.exe`, `.bat`, `.sh`, and `.js`.

### 3. Security & Role-Based Access Control

The application implements four user roles:

| Role | Permissions |
|---|---|
| Admin | Full system access, user management, configuration, dashboards, and record management |
| Operator | Customer support, automated actions, document uploads, handover resolution, and analytics |
| Analyst | Read-only dashboards, Knowledge Base, analytics, and audit logs |
| Customer | Live chat, personal conversation history, Knowledge Base search, and ticket attachments |

Security features:

- PBKDF2-HMAC-SHA256 salted password hashing.
- HMAC-SHA256 JWT authentication.
- 24-hour inactivity-based token expiry.
- Role-based authorization.
- Automatic PII redaction:
  - `[EMAIL_REDACTED]`
  - `[PHONE_REDACTED]`
  - `[SSN_REDACTED]`
  - `[CARD_REDACTED]`
- File upload validation.
- Compliance audit logging.

---

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Logistic Regression |
| Optional AI Models | Hugging Face Transformers, Sentence Transformers |
| Data Processing | Pandas |
| Database | MongoDB, PyMongo |
| Database Fallback | Mongomock |
| Vector Store | Scikit-learn TF-IDF |
| Authentication | JWT, PBKDF2-HMAC-SHA256 |
| Frontend | HTML5, CSS3, JavaScript |
| Document Processing | PyPDF, Python-docx |
| Testing | Pytest |
| Server | Uvicorn |

---

## Project Architecture

```text
shivamapar/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── schemas.py
│   ├── security.py
│   │
│   ├── db/
│   │   ├── __init__.py
│   │   ├── mongo.py
│   │   └── vector_store.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_parser.py
│   │   ├── nlp_pipeline.py
│   │   ├── intent_classifier.py
│   │   ├── action_server.py
│   │   ├── handover_system.py
│   │   └── analytics_engine.py
│   │
│   └── routes/
│       ├── __init__.py
│       ├── auth.py
│       ├── chat.py
│       ├── documents.py
│       └── modules.py
│
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
├── tests/
│   └── test_app.py
│
├── data/
│   ├── mongo_snapshot.json
│   └── vector_index.pkl
│
├── pyproject.toml
├── requirements.txt
├── shiva.py
└── README.md
```

---

## Installation & Setup

### Prerequisites

Make sure you have installed:

- Python 3.12 or later.
- MongoDB (optional when using the fallback database).
- Git.
- Visual Studio Code (recommended).

### 1. Clone the Repository

```powershell
git clone https://github.com/Shivam3831143/AI-Customer-Support-Chatbot.git
```

Navigate into the project directory:

```powershell
cd AI-Customer-Support-Chatbot
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
```

Install project dependencies:

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Example:

```env
CHATBOT_MONGO_URI=mongodb://localhost:27017
CHATBOT_MONGO_DB=ai_support_chatbot
CHATBOT_DATA_DIR=./data
CHATBOT_USE_HF=false
CHATBOT_JWT_SECRET=replace-with-a-strong-random-secret
```

**Important:** Never commit real credentials, production secrets, or database connection strings to GitHub.

### 5. Run the Application

Start the server:

```powershell
python shiva.py
```

Alternatively, if the launcher is not used:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open the application:

**Frontend:**
http://127.0.0.1:8000

**Swagger API Documentation:**
http://127.0.0.1:8000/docs

**Health Check:**
http://127.0.0.1:8000/health

---

## Database Configuration

The application supports MongoDB through PyMongo.

**MongoDB Connection**

When MongoDB is available at the configured `CHATBOT_MONGO_URI`, the application connects directly to the database.

**Mongomock Fallback**

If a MongoDB server is unavailable, the application can use a disk-persisted Mongomock fallback.

Snapshot location:

```text
data/mongo_snapshot.json
```

This allows local development and testing without requiring a running MongoDB server.

---

## Demo Accounts & Role Permissions

The application provides quick demo access for testing different user roles.

| Role | Email | Password |
|---|---|---|
| Admin | `admin@supportai.local` | `Admin@123` |
| Operator | `operator@supportai.local` | `Operator@123` |
| Analyst | `analyst@supportai.local` | `Analyst@123` |
| Customer | `customer@supportai.local` | `Customer@123` |

**Note:** These are development demo credentials. Replace them before deploying the application publicly.

### Seeded Demo Orders

Use these sample orders to test the Action Server.

| Order ID | Product | Status | Tracking ID |
|---|---|---|---|
| ORD-1042 | Pro Wireless Headset | In Transit | TRK-998812 |
| ORD-1088 | Mechanical Keyboard RGB | Delivered | TRK-774421 |
| ORD-2015 | 4K USB-C Dock | Delayed | TRK-551109 |
| ORD-3091 | Ergonomic Mouse | Processing | TRK-330044 |

---

## API Documentation

Interactive API documentation is available through FastAPI Swagger UI.

http://127.0.0.1:8000/docs

### 1. Health Check

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health status |

### 2. Authentication APIs

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/login` | User login |
| POST | `/api/auth/register` | User registration |
| GET | `/api/auth/me` | Current user details |
| POST | `/api/auth/logout` | User logout |

### 3. Chat & Operations APIs

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/chat/sessions` | Create a chat session |
| GET | `/api/chat/sessions` | Retrieve chat sessions |
| GET | `/api/chat/sessions/{session_id}/messages` | Retrieve session messages |
| POST | `/api/chat/message` | Send a customer message |
| GET | `/api/orders` | Retrieve orders |
| GET | `/api/audit-logs` | Retrieve audit logs |

### 4. Document & Vector Store APIs

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/documents/upload` | Upload a Knowledge Base document |
| GET | `/api/documents` | List uploaded documents |
| POST | `/api/documents/search` | Search the Knowledge Base |

Supported document formats: PDF, DOCX, TXT, CSV, and JSON.

### 5. Six Module APIs

Each module provides POST and GET endpoints.

| Module | Endpoint |
|---|---|
| Chat Interface | `/api/chat-interface` |
| NLP Pipeline | `/api/nlp-pipeline` |
| Intent Classifier | `/api/intent-classifier` |
| Action Server | `/api/action-server` |
| Handover System | `/api/handover-system` |
| Analytics | `/api/analytics` |

Standard module POST request:

```json
{
  "action": "execute",
  "data": {},
  "projectId": "ai-support-chatbot"
}
```

Module endpoints require an appropriate Bearer authentication token.

---

## Testing

The project includes an automated test suite using Pytest.

Run all tests:

```powershell
python -m pytest -v
```

The test suite is designed to cover:

- Four-role RBAC authorization.
- JWT inactivity expiry.
- PII masking and redaction.
- DOCX document parsing.
- Knowledge Base and Vector Store search.
- Executable file upload blocking.
- Intent classification accuracy.
- Model inference latency.
- All six module APIs.
- End-to-end customer support workflows.

---

## Configuration Reference

| Environment Variable | Default | Description |
|---|---|---|
| `CHATBOT_MONGO_URI` | `mongodb://localhost:27017` | MongoDB connection URI |
| `CHATBOT_MONGO_DB` | `ai_support_chatbot` | Database name |
| `CHATBOT_DATA_DIR` | `./data` | Local storage directory |
| `CHATBOT_USE_HF` | `false` | Enable optional Hugging Face models |
| `CHATBOT_JWT_SECRET` | Development secret | JWT signing secret |

---

## Future Enhancements

Potential improvements for future versions include:

- Integration with external e-commerce APIs.
- Advanced LLM-based conversational responses.
- Multilingual customer support.
- Real-time WebSocket communication.
- Advanced semantic search using transformer embeddings.
- Human agent live chat integration.
- Cloud deployment and CI/CD automation.
- Advanced monitoring and observability.

---

## Project Objectives

The primary objectives of this project are:

1. Develop an intelligent customer support automation system.
2. Apply machine learning and NLP techniques to customer queries.
3. Automate repetitive customer support operations.
4. Implement secure authentication and role-based authorization.
5. Build a searchable document-based Knowledge Base.
6. Provide analytics and operational visibility.
7. Enable human intervention for complex customer issues.
