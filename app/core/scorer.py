"""
Final score computation with model-grounded Explainable AI.

Combines two signals:
  1. NLP matcher: semantic similarity + keyword overlap + length ratio
     (a transparent, formula-based "job-fit" score in [0, 100]).
  2. Trained ML classifier: predicts P(Hire) from resume-derived structured
     features (experience, skills count, education, job role, etc.).

The final displayed score is a weighted blend, and the candidate's ranking
is explained through a complete model-grounded diagnostic (SHAP feature attributions,
matching/missing skills analysis, experience alignment, and human-readable narrative).
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import joblib
import pandas as pd

from app.config.settings import PROCESSED_DATA_DIR, settings
from app.core.exceptions import ModelNotFoundError
from app.core.feature_extraction import (
    build_feature_row,
    estimate_candidate_experience,
    estimate_required_experience,
)
from app.core.matcher import extract_skills_match
from app.ml.explainability import (
    _get_default_background,
    explain_prediction,
    generate_candidate_explanation,
)
from app.ml.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from app.ml.train import MODEL_ARTIFACT_PATH
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Module-level singletons for lazy loading
_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    if not os.path.exists(MODEL_ARTIFACT_PATH):
        logger.warning("ML model artifact not found at %s. Run `python -m app.cli train` first.", MODEL_ARTIFACT_PATH)
        return None
    try:
        _pipeline = joblib.load(MODEL_ARTIFACT_PATH)
        logger.info("ML model loaded from %s", MODEL_ARTIFACT_PATH)
        return _pipeline
    except Exception as exc:
        logger.error("Could not load ML model: %s", exc)
        return None


def nlp_score(semantic_sim: float, keyword_ratio: float, length_ratio: float) -> float:
    """Transparent weighted formula score in [0, 100]."""
    score = (
        semantic_sim * (settings.weight_semantic * 100.0)
        + keyword_ratio * (settings.weight_keyword * 100.0)
        + length_ratio * (settings.weight_length * 100.0)
    )
    return round(max(0.0, min(100.0, score)), 2)


def ml_score_and_explanation(
    resume_text: str,
    job_description: str,
    X_row: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Predict hire probability with the trained model and explain it via SHAP.

    Returns a dict with `hire_probability` (0-1, or None if unavailable),
    `explanation` (SHAP positive/negative breakdown), and `feature_row`.
    """
    pipeline = _get_pipeline()
    if X_row is None:
        X_row = build_feature_row(resume_text, job_description)

    if pipeline is None:
        return {
            "hire_probability": None,
            "explanation": {
                "method": "unavailable",
                "top_features": [],
                "positive_contributors": [],
                "negative_contributors": [],
                "feature_shap_map": {},
                "base_value": None,
            },
            "features": X_row.iloc[0].to_dict() if not X_row.empty else {},
            "feature_row": X_row,
        }

    try:
        proba = float(pipeline.predict_proba(X_row)[0][1])
        explanation = explain_prediction(pipeline, X_row, top_k=5, background=_get_default_background())
        return {
            "hire_probability": round(proba, 4),
            "explanation": explanation,
            "features": X_row.iloc[0].to_dict() if not X_row.empty else {},
            "feature_row": X_row,
        }
    except Exception as exc:
        logger.error("ML scoring failed: %s", exc)
        return {
            "hire_probability": None,
            "explanation": {
                "method": "unavailable",
                "top_features": [],
                "positive_contributors": [],
                "negative_contributors": [],
                "feature_shap_map": {},
                "base_value": None,
            },
            "features": X_row.iloc[0].to_dict() if not X_row.empty else {},
            "feature_row": X_row,
        }


def final_score(
    semantic_sim: float,
    keyword_ratio: float,
    length_ratio: float,
    resume_text: str = "",
    job_description: str = "",
) -> dict[str, Any]:
    """Compute the final blended score (0-100) plus complete model-grounded explanation.

    Returns a dict with:
      - `final_score`: blended score in [0, 100]
      - `nlp_score`: formula job-fit score in [0, 100]
      - `ml_hire_probability`: ML predicted P(Hire) in [0, 1] or None
      - `explanation`: rich dictionary fulfilling all 9 XAI requirements.
    """
    formula_score = nlp_score(semantic_sim, keyword_ratio, length_ratio)

    if resume_text:
        X_row = build_feature_row(resume_text, job_description)
        ml_result = ml_score_and_explanation(resume_text, job_description, X_row=X_row)
        skills_info = extract_skills_match(resume_text, job_description)
        cand_exp = estimate_candidate_experience(resume_text)
        req_exp = estimate_required_experience(job_description)
    else:
        X_row = pd.DataFrame([{col: 0 for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}])
        ml_result = {
            "hire_probability": None,
            "explanation": {
                "method": "unavailable",
                "top_features": [],
                "positive_contributors": [],
                "negative_contributors": [],
                "feature_shap_map": {},
                "base_value": None,
            },
            "feature_row": X_row,
        }
        skills_info = {"matching_skills": [], "missing_skills": []}
        cand_exp = 0.0
        req_exp = None

    hire_probability = ml_result.get("hire_probability")

    if hire_probability is not None:
        ml_component = hire_probability * 100.0
        blended = round(settings.nlp_weight * formula_score + settings.ml_weight * ml_component, 2)
    else:
        blended = formula_score

    capped_final = max(0.0, min(100.0, blended))

    # Synthesize the complete 9-item model-grounded explanation
    candidate_explanation = generate_candidate_explanation(
        final_score=capped_final,
        nlp_score=formula_score,
        ml_hire_probability=hire_probability,
        semantic_sim=semantic_sim,
        keyword_ratio=keyword_ratio,
        length_ratio=length_ratio,
        skills_info=skills_info,
        candidate_experience=cand_exp,
        required_experience=req_exp,
        feature_row=X_row,
        ml_explanation=ml_result.get("explanation", {}),
    )

    return {
        "final_score": capped_final,
        "nlp_score": formula_score,
        "ml_hire_probability": hire_probability,
        "explanation": candidate_explanation,
    }
