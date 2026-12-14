"""
AI Resume Screening Platform — FastAPI application entrypoint.

Run with:
    uvicorn app.main:app --reload

Or via the CLI:
    python -m app.cli serve
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config.settings import BASE_DIR, settings
from app.core.exceptions import ResumeScreeningError
from app.utils.logger import get_logger
from app.db.session import engine, Base, SessionLocal, init_db
from app.db.models import User
from app.core.security import get_password_hash

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("%s v%s starting up (env=%s)", settings.app_name, settings.app_version, settings.environment)
    init_db(engine)
    db = SessionLocal()
    admin_user = db.query(User).filter_by(username=settings.api_username).first()
    if not admin_user:
        default_user = User(
            username=settings.api_username,
            email="admin@resumeai.local",
            password_hash=get_password_hash(settings.api_password),
            email_verified=True,
        )
        db.add(default_user)
        db.commit()
    else:
        # Ensure existing admin has email_verified set for the new flow
        if not admin_user.email_verified:
            admin_user.email_verified = True
            admin_user.email = admin_user.email or "admin@resumeai.local"
            db.commit()
    db.close()
    yield
    logger.info("%s shutting down", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Explainable AI-powered resume screening: semantic job-fit matching, "
        "an ML hire-probability model trained on historical recruiter "
        "decisions, and SHAP-based explanations for every prediction."
    ),
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
    return response


@app.exception_handler(ResumeScreeningError)
async def handle_app_error(request: Request, exc: ResumeScreeningError):
    logger.error("Application error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def handle_generic_error(request: Request, exc: Exception):
    logger.error("Unhandled error on %s: %s", request.url.path, exc)
    if settings.debug:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})
