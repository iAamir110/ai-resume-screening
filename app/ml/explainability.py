"""
Explainability layer built on SHAP with candidate-grounded explanations.

Provides:
- `explain_prediction`: per-instance SHAP values + separated positive and
  negative contributors for a single candidate feature row.
- `generate_candidate_explanation`: synthesizes full 9-point model-grounded
  diagnostic (score breakdown, matching skills, missing skills, experience,
  education/projects model impact, semantic contribution, positive/negative
  contributors, concise narrative, and architectural transparency).
- `global_feature_importance`: aggregated SHAP importances across a sample
  of training data (used for model card / reports).

Methodology & Honesty
----------------------
- Features are only claimed to influence the ML model if they are part of
  the model's trained schema (`Experience (Years)`, `Projects Count`,
  `skills_count`, `Education`, `Job Role`, `Certifications`, derived ratios).
- Unstructured attributes or information not fed to the model (such as
  gender, university pedigree, candidate age) are explicitly NOT claimed to
  have influenced the model.
- If SHAP computation encounters an issue or background data is unavailable,
  graceful fallback is employed and clearly indicated in the explanation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.config.settings import PROCESSED_DATA_DIR, settings
from app.ml.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from app.utils.logger import get_logger

logger = get_logger(__name__)

_cached_background: pd.DataFrame | None = None


def _get_default_background(n: int = 50) -> pd.DataFrame | None:
    """Load a reference sample (raw schema) for SHAP baseline comparisons."""
    global _cached_background
    if _cached_background is not None:
        return _cached_background

    train_path = PROCESSED_DATA_DIR / "train.csv"
    if not train_path.exists():
        return None

    try:
        df = pd.read_csv(train_path)
        cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in df.columns]
        _cached_background = df[cols].sample(n=min(n, len(df)), random_state=42).reset_index(drop=True)
        return _cached_background
    except Exception as exc:
        logger.warning("Could not load default background for SHAP: %s", exc)
        return None


def _get_feature_names(pipeline) -> list[str]:
    """Retrieve output feature names from the pipeline ColumnTransformer."""
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        # Fallback for older scikit-learn or dynamic transformers
        dummy = pd.DataFrame([{col: 0 for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}])
        return [f"feature_{i}" for i in range(preprocessor.transform(dummy).shape[1])]


def _build_explainer(classifier, X_background, feature_names):
    """Instantiate the appropriate SHAP explainer based on classifier family."""
    import shap

    name = type(classifier).__name__
    if name == "LogisticRegression":
        return shap.LinearExplainer(classifier, X_background, feature_names=feature_names)
    if name in ("RandomForestClassifier", "GradientBoostingClassifier"):
        return shap.TreeExplainer(classifier, feature_names=feature_names)
    return shap.Explainer(classifier, X_background, feature_names=feature_names)


def _format_feature_label(raw_name: str, row_dict: dict[str, Any]) -> str:
    """Format a pipeline feature name into a clean, informative human-readable label."""
    clean = raw_name.replace("numeric__", "").replace("categorical__", "")

    if clean == "Experience (Years)":
        val = row_dict.get("Experience (Years)", 0)
        return f"Work Experience ({val:.1f} yrs)"
    if clean == "Projects Count":
        val = int(row_dict.get("Projects Count", 0))
        return f"Project Portfolio ({val} projects)"
    if clean == "skills_count":
        val = int(row_dict.get("skills_count", 0))
        return f"Technical Skills Count ({val} detected)"
    if clean == "Salary Expectation ($)":
        return "Salary Expectation baseline"
    if clean == "salary_per_experience":
        return "Salary-to-Experience Ratio"
    if clean == "projects_per_year":
        return "Project Velocity (projects/year)"
    if clean == "has_certification":
        has_cert = bool(row_dict.get("has_certification", 0))
        return "Certification Present" if has_cert else "No Certification"

    # Categorical one-hot features
    if clean.startswith("Education_"):
        degree = clean.replace("Education_", "")
        cand_edu = row_dict.get("Education")
        return f"Education Level: {degree}" if cand_edu == degree else f"Non-{degree} Education"

    if clean.startswith("Job Role_"):
        role = clean.replace("Job Role_", "")
        cand_role = row_dict.get("Job Role")
        return f"Target Role Match: {role}" if cand_role == role else f"Role Divergence: {role}"

    if clean.startswith("Certifications_"):
        cert = clean.replace("Certifications_", "")
        if cert == "None":
            return "No Formal Certifications"
        return f"Certification: {cert}"

    return clean


def explain_prediction(
    pipeline,
    X_row: pd.DataFrame,
    top_k: int = 5,
    background: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute per-instance SHAP values, separating positive and negative contributors.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        Trained screening pipeline.
    X_row : pd.DataFrame
        Single-row DataFrame matching the model feature schema.
    top_k : int
        Number of top contributors to return in each category.
    background : pd.DataFrame | None
        Background reference sample. If None, automatically loads from train.csv.
    """
    row_dict = X_row.iloc[0].to_dict() if not X_row.empty else {}

    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        X_transformed = preprocessor.transform(X_row)
        feature_names = _get_feature_names(pipeline)

        if background is None:
            background = _get_default_background()

        if background is not None and not background.empty:
            X_background = preprocessor.transform(background)
        else:
            X_background = X_transformed

        explainer = _build_explainer(classifier, X_background, feature_names)
        shap_values = explainer(X_transformed)

        values = shap_values.values
        if values.ndim == 3:  # (n_samples, n_features, n_classes)
            values = values[:, :, 1]

        row_values = values[0]
        feature_shap_map = {name: float(val) for name, val in zip(feature_names, row_values)}

        # Build detailed items
        items = []
        for raw_name, val in zip(feature_names, row_values):
            items.append({
                "feature": _format_feature_label(raw_name, row_dict),
                "raw_feature": raw_name,
                "shap_value": round(float(val), 4),
            })

        # Separate positive (helped) and negative (hurt) contributors
        positive_items = sorted(
            [it for it in items if it["shap_value"] > 0],
            key=lambda x: x["shap_value"],
            reverse=True,
        )[:top_k]

        negative_items = sorted(
            [it for it in items if it["shap_value"] < 0],
            key=lambda x: x["shap_value"],  # most negative first
        )[:top_k]

        # Combined top-features sorted by magnitude (backward compatible)
        top_features = sorted(items, key=lambda x: abs(x["shap_value"]), reverse=True)[:top_k]

        base_val = None
        if hasattr(shap_values, "base_values"):
            bv = np.atleast_1d(shap_values.base_values)[0]
            base_val = round(float(bv), 4)

        return {
            "method": "shap",
            "top_features": top_features,
            "positive_contributors": positive_items,
            "negative_contributors": negative_items,
            "feature_shap_map": feature_shap_map,
            "base_value": base_val,
        }
    except Exception as exc:
        logger.warning("SHAP explanation failed, using fallback: %s", exc)
        return _fallback_explanation(pipeline, X_row, top_k, row_dict)


def _fallback_explanation(
    pipeline,
    X_row: pd.DataFrame,
    top_k: int,
    row_dict: dict[str, Any],
) -> dict[str, Any]:
    """Coefficient / feature-importance based fallback explanation."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        feature_names = _get_feature_names(pipeline)
        X_transformed = preprocessor.transform(X_row)

        if hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            signed = X_transformed[0] * importances
        elif hasattr(classifier, "coef_"):
            importances = classifier.coef_[0]
            signed = X_transformed[0] * importances
        else:
            importances = np.ones(len(feature_names))
            signed = importances

        feature_shap_map = {name: float(val) for name, val in zip(feature_names, signed)}

        items = []
        for raw_name, val in zip(feature_names, signed):
            items.append({
                "feature": _format_feature_label(raw_name, row_dict),
                "raw_feature": raw_name,
                "shap_value": round(float(val), 4),
            })

        positive_items = sorted(
            [it for it in items if it["shap_value"] > 0],
            key=lambda x: x["shap_value"],
            reverse=True,
        )[:top_k]

        negative_items = sorted(
            [it for it in items if it["shap_value"] < 0],
            key=lambda x: x["shap_value"],
        )[:top_k]

        top_features = sorted(items, key=lambda x: abs(x["shap_value"]), reverse=True)[:top_k]

        return {
            "method": "feature_importance_fallback",
            "top_features": top_features,
            "positive_contributors": positive_items,
            "negative_contributors": negative_items,
            "feature_shap_map": feature_shap_map,
            "base_value": None,
        }
    except Exception as exc:
        logger.error("Fallback explanation also failed: %s", exc)
        return {
            "method": "unavailable",
            "top_features": [],
            "positive_contributors": [],
            "negative_contributors": [],
            "feature_shap_map": {},
            "base_value": None,
        }


def generate_candidate_explanation(
    final_score: float,
    nlp_score: float,
    ml_hire_probability: float | None,
    semantic_sim: float,
    keyword_ratio: float,
    length_ratio: float,
    skills_info: dict[str, Any],
    candidate_experience: float,
    required_experience: float | None,
    feature_row: pd.DataFrame,
    ml_explanation: dict[str, Any],
    rank: int | None = None,
    total_candidates: int | None = None,
    grade: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Synthesize a complete, model-grounded explanation answering 'Why did this candidate receive this ranking?'.

    All 9 user-requested explanation items are fully computed and returned.
    """
    row_dict = feature_row.iloc[0].to_dict() if not feature_row.empty else {}
    shap_map = ml_explanation.get("feature_shap_map", {})

    # ── 1. Overall Score & Detailed Mathematical Breakdown ─────────────────────
    nlp_weight = settings.nlp_weight
    ml_weight = settings.ml_weight

    max_sem_pts = round(nlp_weight * settings.weight_semantic * 100.0, 2)
    max_kw_pts = round(nlp_weight * settings.weight_keyword * 100.0, 2)
    max_len_pts = round(nlp_weight * settings.weight_length * 100.0, 2)
    max_nlp_pts = round(nlp_weight * 100.0, 2)
    max_ml_pts = round(ml_weight * 100.0, 2)

    sem_pts = round(semantic_sim * max_sem_pts, 2)
    kw_pts = round(keyword_ratio * max_kw_pts, 2)
    len_pts = round(length_ratio * max_len_pts, 2)
    nlp_pts = round(sem_pts + kw_pts + len_pts, 2)

    ml_pts = round(ml_hire_probability * max_ml_pts, 2) if ml_hire_probability is not None else None

    score_breakdown = {
        "final_score": round(final_score, 1),
        "nlp_score": round(nlp_score, 1),
        "nlp_weight": nlp_weight,
        "nlp_weighted_points": nlp_pts,
        "max_nlp_points": max_nlp_pts,
        "ml_hire_probability": ml_hire_probability,
        "ml_weight": ml_weight,
        "ml_weighted_points": ml_pts,
        "max_ml_points": max_ml_pts,
        "semantic_similarity": round(semantic_sim, 3),
        "semantic_points": sem_pts,
        "max_semantic_points": max_sem_pts,
        "keyword_ratio": round(keyword_ratio, 3),
        "keyword_points": kw_pts,
        "max_keyword_points": max_kw_pts,
        "length_ratio": round(length_ratio, 3),
        "length_points": len_pts,
        "max_length_points": max_len_pts,
    }

    # ── 2. Matching Skills & 3. Missing Important Skills ────────────────────────
    matching_skills = skills_info.get("matching_skills", [])
    missing_skills = skills_info.get("missing_skills", [])

    # ── 4. Relevant Experience ────────────────────────────────────────────────
    exp_shap = shap_map.get("numeric__Experience (Years)", 0.0)
    if required_experience is not None:
        meets_exp = candidate_experience >= required_experience
        diff = candidate_experience - required_experience
        if diff >= 0:
            exp_text = f"Candidate has {candidate_experience:.1f} years of experience, exceeding the required {required_experience:.1f} years by {diff:.1f} years."
        else:
            exp_text = f"Candidate has {candidate_experience:.1f} years of experience, falling short of the required {required_experience:.1f} years by {abs(diff):.1f} years."
    else:
        meets_exp = None
        exp_text = f"Candidate has {candidate_experience:.1f} years of documented experience (no specific threshold stated in job description)."

    relevant_experience = {
        "candidate_years": round(candidate_experience, 1),
        "required_years": round(required_experience, 1) if required_experience is not None else None,
        "meets_requirement": meets_exp,
        "model_used": True,
        "shap_value": round(float(exp_shap), 4),
        "summary": exp_text,
    }

    # ── 5. Relevant Projects & Education (Actually Used by the Model) ──────────
    projects_count = int(row_dict.get("Projects Count", 0))
    proj_shap = shap_map.get("numeric__Projects Count", 0.0)
    proj_impact = "positive" if proj_shap > 0 else "negative" if proj_shap < 0 else "neutral"

    relevant_projects = {
        "count": projects_count,
        "model_used": True,
        "shap_value": round(float(proj_shap), 4),
        "impact": proj_impact,
        "summary": f"{projects_count} projects detected in resume ({proj_impact} contributor to ML hire probability, SHAP: {proj_shap:+.3f}).",
    }

    education_level = row_dict.get("Education", "B.Sc")
    edu_raw_key = f"categorical__Education_{education_level}"
    edu_shap = shap_map.get(edu_raw_key, 0.0)
    edu_impact = "positive" if edu_shap > 0 else "negative" if edu_shap < 0 else "neutral"

    relevant_education = {
        "level": education_level,
        "model_used": True,
        "shap_value": round(float(edu_shap), 4),
        "impact": edu_impact,
        "summary": f"Highest education level is {education_level} ({edu_impact} contributor to ML hire probability, SHAP: {edu_shap:+.3f}).",
    }

    # ── 6. Semantic Similarity Contribution ───────────────────────────────────
    sem_pct = round((sem_pts / max_sem_pts * 100.0) if max_sem_pts > 0 else 0.0, 1)
    semantic_similarity_contribution = {
        "similarity": round(semantic_sim, 3),
        "similarity_percent": round(semantic_sim * 100.0, 1),
        "points_contributed": sem_pts,
        "max_possible_points": max_sem_pts,
        "percentage_of_max": sem_pct,
        "summary": f"Sentence embedding semantic similarity ({semantic_sim*100:.1f}%) contributed {sem_pts:.2f} points (out of {max_sem_pts:.2f} max possible).",
    }

    # ── 7. Major Positive Contributors ────────────────────────────────────────
    major_pos = []
    if sem_pts >= 12.0:
        major_pos.append({
            "category": "NLP Semantic Alignment",
            "impact": f"+{sem_pts:.1f} pts",
            "description": f"High semantic similarity ({semantic_sim*100:.1f}%) to job description.",
        })
    if matching_skills:
        skill_sample = ", ".join(matching_skills[:5])
        suffix = f" (+{len(matching_skills)-5} more)" if len(matching_skills) > 5 else ""
        major_pos.append({
            "category": "Matched Job Skills",
            "impact": f"+{kw_pts:.1f} pts",
            "description": f"Verified match on {len(matching_skills)} skills: {skill_sample}{suffix}.",
        })
    for p in ml_explanation.get("positive_contributors", [])[:3]:
        major_pos.append({
            "category": "ML Model Driver",
            "impact": f"SHAP {p['shap_value']:+.3f}",
            "description": f"{p['feature']} boosted the predicted probability of hire.",
        })

    # ── 8. Major Negative Contributors ────────────────────────────────────────
    major_neg = []
    if missing_skills:
        miss_sample = ", ".join(missing_skills[:5])
        suffix = f" (+{len(missing_skills)-5} more)" if len(missing_skills) > 5 else ""
        major_neg.append({
            "category": "Missing Job Requirements",
            "impact": f"-{round(max_kw_pts - kw_pts, 1):.1f} pts penalty",
            "description": f"Lacks {len(missing_skills)} expected skills: {miss_sample}{suffix}.",
        })
    if required_experience is not None and candidate_experience < required_experience:
        major_neg.append({
            "category": "Experience Shortfall",
            "impact": "Experience requirement unmet",
            "description": f"Candidate has {candidate_experience:.1f} yrs vs {required_experience:.1f} yrs requested.",
        })
    for n in ml_explanation.get("negative_contributors", [])[:3]:
        major_neg.append({
            "category": "ML Model Penalty",
            "impact": f"SHAP {n['shap_value']:+.3f}",
            "description": f"{n['feature']} lowered the predicted probability of hire.",
        })

    # ── 9. Concise Human-Readable Explanation ─────────────────────────────────
    rank_str = f"Ranked #{rank} " if rank is not None else ""
    if total_candidates and rank:
        rank_str = f"Ranked #{rank} of {total_candidates} "

    status_str = f"({status})" if status else ""

    sentences = []
    sentences.append(
        f"{rank_str}with an overall score of {final_score:.1f}% {status_str}. "
        f"Semantic job-fit contributed {sem_pts:.1f} pts ({semantic_sim*100:.1f}% embedding similarity) "
        f"with {len(matching_skills)} matching technical skill{'s' if len(matching_skills) != 1 else ''}."
    )

    if ml_hire_probability is not None:
        top_pos_names = [p['feature'].split('(')[0].strip() for p in ml_explanation.get('positive_contributors', [])[:2]]
        pos_clause = f" bolstered by {', '.join(top_pos_names)}" if top_pos_names else ""
        sentences.append(
            f"The ML classifier predicted a {ml_hire_probability*100:.0f}% hire probability{pos_clause}."
        )

    if missing_skills:
        miss_names = ", ".join(missing_skills[:3])
        more_str = f" and {len(missing_skills)-3} others" if len(missing_skills) > 3 else ""
        sentences.append(
            f"Key missing skills that limited a higher ranking: {miss_names}{more_str}."
        )

    summary_narrative = " ".join(sentences)

    # ── Methodology and Transparency Disclosure ──────────────────────────────
    methodology = (
        "Explanation is model-grounded: overall score combines semantic SBERT cosine similarity (55% NLP weight) "
        "and skill overlap (35% NLP weight) with an scikit-learn classifier's P(Hire) (50% overall weight). "
        "ML feature contributions are computed via SHAP against a reference background distribution. "
        "Only features present in the model schema (Experience, Projects, Skills Count, Education, Role, Certifications) "
        "were used to determine ML probabilities; unrepresented demographic attributes played no role in scoring."
    )

    return {
        # Core 9 user requirements
        "overall_score": round(final_score, 1),
        "score_breakdown": score_breakdown,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "relevant_experience": relevant_experience,
        "relevant_projects": relevant_projects,
        "relevant_education": relevant_education,
        "semantic_similarity_contribution": semantic_similarity_contribution,
        "major_positive_contributors": major_pos,
        "major_negative_contributors": major_neg,
        "summary_explanation": summary_narrative,
        "methodology_and_limitations": methodology,
        # Backward compatibility
        "method": ml_explanation.get("method", "shap"),
        "top_features": ml_explanation.get("top_features", []),
        "positive_contributors": ml_explanation.get("positive_contributors", []),
        "negative_contributors": ml_explanation.get("negative_contributors", []),
        "base_value": ml_explanation.get("base_value"),
    }


def global_feature_importance(pipeline, X_sample: pd.DataFrame, max_samples: int = 100) -> list[dict[str, Any]]:
    """Aggregate |SHAP value| across a sample of rows for global importances."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        feature_names = _get_feature_names(pipeline)

        sample = X_sample.sample(n=min(max_samples, len(X_sample)), random_state=42)
        X_transformed = preprocessor.transform(sample)

        explainer = _build_explainer(classifier, X_transformed, feature_names)
        shap_values = explainer(X_transformed)

        values = shap_values.values
        if values.ndim == 3:
            values = values[:, :, 1]

        mean_abs = np.abs(values).mean(axis=0)
        ranked = sorted(zip(feature_names, mean_abs.tolist()), key=lambda x: x[1], reverse=True)

        return [{"feature": name, "mean_abs_shap": round(val, 4)} for name, val in ranked]
    except Exception as exc:
        logger.warning("Global SHAP importance failed: %s", exc)
        return []
