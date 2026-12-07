"""Security, cryptography, PII masking, sanitization, and RBAC utilities."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import (
    ALLOWED_ATTACHMENT_MIME_TYPES,
    JWT_SECRET,
    PBKDF2_ITERATIONS,
    SESSION_INACTIVITY_HOURS,
    VALID_ROLES,
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
DANGEROUS_EXTENSIONS = frozenset(
    {".exe", ".bat", ".cmd", ".sh", ".ps1", ".vbs", ".js", ".msi", ".dll", ".scr"}
)

bearer_scheme = HTTPBearer(auto_error=False)


def utc_now() -> datetime:
    """Return current UTC datetime."""
    return datetime.now(timezone.utc)


def utc_iso(dt: datetime | None = None) -> str:
    """Return ISO-8601 UTC timestamp string ending in Z."""
    target = dt or utc_now()
    return target.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso(value: str) -> datetime:
    """Parse ISO-8601 UTC timestamp string into aware datetime."""
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password using salted PBKDF2-HMAC-SHA256."""
    actual_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${actual_salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored salted PBKDF2 hash."""
    try:
        scheme, iterations_str, salt, expected_digest = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iterations_str)
    except ValueError:
        return False

    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    ).hex()
    return hmac.compare_digest(candidate, expected_digest)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_jwt(
    user_id: str,
    email: str,
    role: str,
    jti: str | None = None,
    expires_hours: int = SESSION_INACTIVITY_HOURS,
) -> tuple[str, str, str]:
    """Create an HMAC-SHA256 signed JWT with role claims. Returns (token, jti, expires_at_iso)."""
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported role: {role}")

    now = utc_now()
    exp = now + timedelta(hours=expires_hours)
    token_id = jti or secrets.token_hex(16)

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "jti": token_id,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    token = f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"
    return token, token_id, utc_iso(exp)


def decode_jwt(token: str) -> dict[str, Any]:
    """Decode and verify an HMAC-SHA256 JWT token."""
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token format.",
        )

    header_b64, payload_b64, signature_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(signature_b64)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token signature.",
        ) from exc

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token signature verification failed.",
        )

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token payload.",
        ) from exc

    if int(payload.get("exp", 0)) < int(utc_now().timestamp()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
        )

    return payload


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Mask customer PII (emails, phones, SSNs, card numbers) before persistence."""
    counts = {"emails": 0, "phones": 0, "ssns": 0, "cards": 0}

    def _sub_email(_match: re.Match[str]) -> str:
        counts["emails"] += 1
        return "[EMAIL_REDACTED]"

    def _sub_ssn(_match: re.Match[str]) -> str:
        counts["ssns"] += 1
        return "[SSN_REDACTED]"

    def _sub_card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19:
            counts["cards"] += 1
            return "[CARD_REDACTED]"
        return match.group(0)

    def _sub_phone(_match: re.Match[str]) -> str:
        counts["phones"] += 1
        return "[PHONE_REDACTED]"

    scrubbed = EMAIL_RE.sub(_sub_email, text)
    scrubbed = SSN_RE.sub(_sub_ssn, scrubbed)
    scrubbed = CARD_RE.sub(_sub_card, scrubbed)
    scrubbed = PHONE_RE.sub(_sub_phone, scrubbed)
    return scrubbed, counts


def sanitize_text(value: str, scrub_pii: bool = False) -> str:
    """Strip HTML tags and control characters; optionally scrub PII."""
    cleaned = HTML_TAG_RE.sub("", value)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned).strip()
    if scrub_pii:
        cleaned, _ = mask_pii(cleaned)
    return cleaned


def sanitize_payload(data: Any, scrub_pii: bool = True) -> Any:
    """Recursively sanitize strings inside dict/list payloads."""
    if isinstance(data, str):
        return sanitize_text(data, scrub_pii=scrub_pii)
    if isinstance(data, list):
        return [sanitize_payload(item, scrub_pii=scrub_pii) for item in data]
    if isinstance(data, dict):
        return {
            sanitize_text(str(k), scrub_pii=False): sanitize_payload(v, scrub_pii=scrub_pii)
            for k, v in data.items()
        }
    return data


def validate_attachment_mime(mime_type: str | None, filename: str | None = None) -> None:
    """Enforce strict MIME-type and extension checks to block executables."""
    if filename:
        lower = filename.lower().strip()
        for ext in DANGEROUS_EXTENSIONS:
            if lower.endswith(ext):
                raise ValueError(f"Blocked potentially dangerous file extension: {ext}")
    if mime_type and mime_type.lower().strip() not in ALLOWED_ATTACHMENT_MIME_TYPES:
        raise ValueError(f"Unsupported or disallowed MIME type: {mime_type}")


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, Any]:
    """Validate Bearer JWT token and enforce 24-hour session inactivity timeout."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer token required for AI Customer Support Chatbot operations.",
        )

    payload = decode_jwt(credentials.credentials)
    db = request.app.state.db
    session = db.get_auth_session(payload.get("jti", ""))
    if session is None or session["revoked"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is invalid or has been logged out.",
        )

    last_active = parse_iso(session["last_active_at"])
    if utc_now() - last_active > timedelta(hours=SESSION_INACTIVITY_HOURS):
        db.revoke_auth_session(session["jti"])
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired after 24 hours of inactivity.",
        )

    user = db.get_user_by_id(payload["sub"])
    if user is None or not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or disabled.",
        )

    db.touch_auth_session(session["jti"])
    return {
        "user_id": user["user_id"],
        "email": user["email"],
        "name": user["name"],
        "role": user["role"],
        "jti": session["jti"],
    }


def require_roles(*allowed_roles: str):
    """Dependency factory enforcing RBAC boundaries."""

    def _checker(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied for role '{user['role']}'. Required: {', '.join(allowed_roles)}.",
            )
        return user

    return _checker
