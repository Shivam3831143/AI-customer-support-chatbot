"""FastAPI application entry point for AI Customer Support Chatbot."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    APP_TITLE,
    APP_VERSION,
    MONGO_DB_NAME,
    MONGO_SNAPSHOT_PATH,
    MONGO_URI,
    STATIC_DIR,
    VECTOR_INDEX_PATH,
)
from app.db.mongo import MongoRepository
from app.db.vector_store import VectorStore
from app.routes.auth import router as auth_router
from app.routes.chat import router as chat_router
from app.routes.documents import router as documents_router
from app.routes.modules import router as modules_router
from app.services.action_server import ActionServerService
from app.services.analytics_engine import AnalyticsEngineService
from app.services.handover_system import HandoverSystemService
from app.services.intent_classifier import IntentClassifierService
from app.services.nlp_pipeline import NLPPipelineService


def create_app(
    mongo_uri: str = MONGO_URI,
    mongo_db_name: str = MONGO_DB_NAME,
    snapshot_path: Path | str | None = MONGO_SNAPSHOT_PATH,
    vector_index_path: Path | str | None = VECTOR_INDEX_PATH,
    force_mock_db: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(title=APP_TITLE, version=APP_VERSION)

    db = MongoRepository(
        mongo_uri=mongo_uri,
        db_name=mongo_db_name,
        snapshot_path=snapshot_path,
        force_mock=force_mock_db,
    )
    vector_store = VectorStore(index_path=vector_index_path)
    nlp = NLPPipelineService()
    classifier = IntentClassifierService()
    handover = HandoverSystemService(db=db)
    actions = ActionServerService(db=db, vector_store=vector_store, handover=handover)
    analytics = AnalyticsEngineService(db=db, vector_store=vector_store)

    app.state.db = db
    app.state.vector_store = vector_store
    app.state.nlp = nlp
    app.state.classifier = classifier
    app.state.handover = handover
    app.state.actions = actions
    app.state.analytics = analytics

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "error": "Validation failed for AI Customer Support Chatbot request",
                "detail": exc.errors(),
            },
        )

    app.include_router(auth_router)
    app.include_router(modules_router)
    app.include_router(chat_router)
    app.include_router(documents_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "healthy",
            "service": APP_TITLE,
            "version": APP_VERSION,
            "db_backend": db.backend_mode,
        }

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
