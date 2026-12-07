"""Authentication routes using salted PBKDF2 passwords and JWT tokens."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.config import VALID_ROLES
from app.schemas import LoginRequest, RegisterRequest
from app.security import create_jwt, get_current_user, sanitize_text, verify_password

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/login")
def login(payload: LoginRequest, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    email = sanitize_text(payload.email).lower()
    user = db.get_user_by_email(email)
    if user is None or not verify_password(payload.password, user["password_hash"]):
        db.log_audit(
            actor_id=email or "anonymous",
            actor_role="anonymous",
            module="auth",
            action="login",
            outcome="failed",
            details={"reason": "Invalid credentials"},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, jti, expires_at = create_jwt(user["user_id"], user["email"], user["role"])
    db.create_auth_session(jti, user["user_id"], expires_at)
    db.log_audit(
        actor_id=user["user_id"],
        actor_role=user["role"],
        module="auth",
        action="login",
        outcome="success",
        details={"email": user["email"]},
    )
    return {
        "success": True,
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": {
            "user_id": user["user_id"],
            "email": user["email"],
            "name": user["name"],
            "role": user["role"],
        },
    }


@router.post("/register")
def register(payload: RegisterRequest, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    email = sanitize_text(payload.email).lower()
    name = sanitize_text(payload.name)
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Valid email address required.")
    if payload.role not in VALID_ROLES or payload.role != "customer":
        # Public self-registration only permits customer role to enforce access boundaries
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Self-registration is restricted to 'customer' role.",
        )
    if db.get_user_by_email(email) is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Email already registered.")

    created = db.create_user(email=email, name=name, role="customer", password=payload.password)
    token, jti, expires_at = create_jwt(created["user_id"], created["email"], created["role"])
    db.create_auth_session(jti, created["user_id"], expires_at)
    db.log_audit(
        actor_id=created["user_id"],
        actor_role="customer",
        module="auth",
        action="register",
        outcome="success",
        details={"email": created["email"]},
    )
    return {
        "success": True,
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at,
        "user": created,
    }


@router.get("/me")
def me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"success": True, "user": user}


@router.post("/logout")
def logout(request: Request, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    db = request.app.state.db
    db.revoke_auth_session(user["jti"])
    db.log_audit(
        actor_id=user["user_id"],
        actor_role=user["role"],
        module="auth",
        action="logout",
        outcome="success",
        details={},
    )
    return {"success": True, "message": "Logged out successfully."}
