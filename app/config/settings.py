"""
Centralized configuration for the AI Resume Screening platform.

All paths, hyperparameters and runtime knobs are defined here (and can be
overridden via environment variables / a `.env` file) so the rest of the
codebase never hard-codes a path or a magic number.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Project paths ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]          # repo root
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "model"
ARTIFACTS_DIR = MODEL_DIR / "artifacts"
LOG_DIR = BASE_DIR / "logs"
UPLOAD_DIR = BASE_DIR / "uploads"
REPORTS_DIR = BASE_DIR / "reports"

for _d in (
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    ARTIFACTS_DIR,
    LOG_DIR,
    UPLOAD_DIR,
    REPORTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    """Runtime configuration, overridable through environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    # ── App metadata ─────────────────────────────────────────────────────────
    app_name: str = "AI Resume Screening Platform"
    app_version: str = "3.0.0"
    environment: str = "production"          # development | staging | production
    debug: bool = False

    # ── Security ─────────────────────────────────────────────────────────────
    api_username: str = "admin"
    api_password: str = "admin"
    secret_key: str = "super-secret-key-change-in-production-2026"
    cors_origins: List[str] = ["*"]

    # ── Server ───────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000

    # ── Upload constraints ───────────────────────────────────────────────────
    allowed_extensions: List[str] = [".pdf", ".docx", ".txt"]
    max_file_size_mb: int = 5
    max_files_per_request: int = 20

    # ── NLP / semantic matching ──────────────────────────────────────────────
    sentence_transformer_model: str = "all-MiniLM-L6-v2"
    embedding_cache_size: int = 256

    # ── ML training ──────────────────────────────────────────────────────────
    raw_dataset_name: str = "AI_Resume_Screening.csv"
    target_column: str = "Recruiter Decision"
    score_column: str = "AI Score (0-100)"
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    cv_folds: int = 5
    classification_threshold: float = 0.5

    # ── Score calculation & blending weights ─────────────────────────────────
    weight_semantic: float = 0.55
    weight_keyword: float = 0.35
    weight_length: float = 0.10
    nlp_weight: float = 0.50
    ml_weight: float = 0.50
    shortlist_threshold: float = 60.0

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_to_file: bool = True

    # ── MLflow / experiment tracking ─────────────────────────────────────────
    mlflow_tracking_uri: str = f"file:{(BASE_DIR / 'mlruns').as_posix()}"
    mlflow_experiment_name: str = "resume-screening"


settings = Settings()
