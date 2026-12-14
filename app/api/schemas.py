"""Pydantic models for API request/response validation and OpenAPI docs."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float


class Explanation(BaseModel):
    method: str
    top_features: list[FeatureContribution] = Field(default_factory=list)
    base_value: Optional[float] = None


class CandidateResult(BaseModel):
    rank: Optional[int] = None
    name: str
    score: float = 0.0
    grade: Optional[str] = None
    status: Optional[str] = None
    semantic_sim: float = 0.0
    keyword_ratio: float = 0.0
    length_ratio: float = 0.0
    ml_hire_probability: Optional[float] = None
    explanation: Optional[Explanation] = None
    error: Optional[str] = None


class AnalyzeResponse(BaseModel):
    total: int
    candidates: list[CandidateResult]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_family: Optional[str] = None
    trained_at: Optional[str] = None
    test_metrics: Optional[dict[str, Any]] = None
    cv_comparison_roc_auc: Optional[dict[str, float]] = None


class BatchPredictRequest(BaseModel):
    resumes: list[str] = Field(..., description="Raw resume text for each candidate.")
    job_description: str = Field(..., min_length=20)
    names: Optional[list[str]] = Field(default=None, description="Optional candidate names (same length as resumes).")
