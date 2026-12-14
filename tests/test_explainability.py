"""
Unit tests for the Explainable AI (XAI) subsystem.

Tests cover:
- Skills extraction and matching (matching skills vs missing required skills)
- Experience requirement extraction from job descriptions
- SHAP-based local feature attributions with positive and negative separation
- Verification of all 9 required explanation components
- Ensuring no un-used features are claimed to have influenced the model
- Human-readable narrative answering 'Why did this candidate receive this ranking?'
- End-to-end integration across final_score and rank_candidates
"""
from __future__ import annotations

import pandas as pd
import pytest

from app.core.feature_extraction import (
    build_feature_row,
    estimate_candidate_experience,
    estimate_required_experience,
)
from app.core.matcher import extract_skills_match
from app.core.ranker import rank_candidates
from app.core.scorer import final_score, ml_score_and_explanation
from app.ml.explainability import (
    explain_prediction,
    generate_candidate_explanation,
)


@pytest.fixture
def sample_jd():
    return (
        "We are looking for a Senior Data Scientist with 4+ years experience in Python, "
        "SQL, and AWS. Must have experience with Machine Learning and Docker. "
        "Kubernetes and PyTorch are strong pluses."
    )


@pytest.fixture
def sample_strong_resume():
    return (
        "Alice Smith\n"
        "Data Scientist with 5 years experience.\n"
        "Skills: Python, SQL, AWS, Machine Learning, Scikit-Learn, Git.\n"
        "Education: M.Tech in Computer Science.\n"
        "Projects: Built 4 machine learning projects deployed to cloud.\n"
        "Certifications: AWS Certified Solutions Architect."
    )


@pytest.fixture
def sample_entry_resume():
    return (
        "Bob Jones\n"
        "Recent graduate with 1 year experience as software intern.\n"
        "Skills: Python, HTML, CSS, JavaScript.\n"
        "Education: B.Sc in Information Technology.\n"
        "Projects: Created 1 personal portfolio website.\n"
        "Certifications: None."
    )


# ── 1. Skills Extraction & Matching ──────────────────────────────────────────
def test_extract_skills_matching_and_missing(sample_jd, sample_strong_resume):
    skills_info = extract_skills_match(sample_strong_resume, sample_jd)

    matching = skills_info["matching_skills"]
    missing = skills_info["missing_skills"]

    # Python, SQL, AWS, Machine Learning are in both
    assert "Python" in matching
    assert "SQL" in matching
    assert "AWS" in matching
    assert "Machine Learning" in matching

    # Docker, Kubernetes, PyTorch are in the JD but not in Alice's resume
    assert "Docker" in missing or "Kubernetes" in missing or "PyTorch" in missing


def test_extract_skills_empty_inputs():
    skills_info = extract_skills_match("", "")
    assert isinstance(skills_info["matching_skills"], list)
    assert isinstance(skills_info["missing_skills"], list)


# ── 2. Experience Requirements Extraction ────────────────────────────────────
def test_estimate_required_experience():
    assert estimate_required_experience("Looking for 4+ years experience in ML") == 4.0
    assert estimate_required_experience("Minimum 3 years of experience required") == 3.0
    assert estimate_required_experience("Requires 5 yrs experience") == 5.0
    assert estimate_required_experience("No explicit experience threshold") is None


def test_estimate_candidate_experience(sample_strong_resume, sample_entry_resume):
    assert estimate_candidate_experience(sample_strong_resume) == 5.0
    assert estimate_candidate_experience(sample_entry_resume) == 1.0


# ── 3. SHAP Feature Attribution Separation ───────────────────────────────────
def test_explain_prediction_positive_negative_separation(sample_strong_resume, sample_jd):
    from app.core.scorer import _get_pipeline

    pipeline = _get_pipeline()
    if pipeline is None:
        pytest.skip("ML model artifact not found, run train first")

    row = build_feature_row(sample_strong_resume, sample_jd)
    expl = explain_prediction(pipeline, row, top_k=5)

    assert "positive_contributors" in expl
    assert "negative_contributors" in expl
    assert "top_features" in expl

    # Every item in positive_contributors must have shap_value > 0
    for p in expl["positive_contributors"]:
        assert p["shap_value"] > 0
        assert "feature" in p

    # Every item in negative_contributors must have shap_value < 0
    for n in expl["negative_contributors"]:
        assert n["shap_value"] < 0
        assert "feature" in n


# ── 4. Complete 9-Item Model-Grounded Explanation Verification ───────────────
def test_generate_candidate_explanation_contains_all_9_items(sample_strong_resume, sample_jd):
    result = final_score(
        semantic_sim=0.82,
        keyword_ratio=0.75,
        length_ratio=0.90,
        resume_text=sample_strong_resume,
        job_description=sample_jd,
    )

    expl = result["explanation"]

    # 1. Overall score
    assert "overall_score" in expl
    assert expl["overall_score"] == pytest.approx(result["final_score"], abs=0.1)

    # 2. Matching skills
    assert "matching_skills" in expl
    assert isinstance(expl["matching_skills"], list)
    assert len(expl["matching_skills"]) > 0

    # 3. Missing important skills
    assert "missing_skills" in expl
    assert isinstance(expl["missing_skills"], list)

    # 4. Relevant experience
    assert "relevant_experience" in expl
    exp = expl["relevant_experience"]
    assert exp["candidate_years"] == 5.0
    assert exp["required_years"] == 4.0
    assert exp["meets_requirement"] is True
    assert "5.0 years" in exp["summary"]

    # 5. Relevant projects & education (actually used by model)
    assert "relevant_projects" in expl
    assert expl["relevant_projects"]["model_used"] is True
    assert "projects detected" in expl["relevant_projects"]["summary"]

    assert "relevant_education" in expl
    assert expl["relevant_education"]["model_used"] is True
    assert "M.Tech" in expl["relevant_education"]["summary"]

    # 6. Semantic similarity contribution
    assert "semantic_similarity_contribution" in expl
    sem_c = expl["semantic_similarity_contribution"]
    assert sem_c["similarity"] == 0.82
    assert sem_c["points_contributed"] > 0
    assert sem_c["max_possible_points"] > 0

    # 7. Major positive contributors
    assert "major_positive_contributors" in expl
    assert len(expl["major_positive_contributors"]) > 0

    # 8. Major negative contributors
    assert "major_negative_contributors" in expl

    # 9. Concise human-readable explanation
    assert "summary_explanation" in expl
    assert isinstance(expl["summary_explanation"], str)
    assert len(expl["summary_explanation"]) > 40


# ── 5. Honesty: Do Not Claim Unused Features Influenced Model ────────────────
def test_unused_features_not_claimed_in_model(sample_strong_resume, sample_jd):
    result = final_score(
        semantic_sim=0.75,
        keyword_ratio=0.60,
        length_ratio=0.80,
        resume_text=sample_strong_resume,
        job_description=sample_jd,
    )
    expl = result["explanation"]

    # The methodology explicitly states boundaries
    assert "methodology_and_limitations" in expl
    lim = expl["methodology_and_limitations"]
    assert "unrepresented demographic" in lim or "model schema" in lim

    # Confirmed that projects and education explicitly mark model_used
    assert expl["relevant_projects"]["model_used"] is True
    assert expl["relevant_education"]["model_used"] is True


# ── 6. Explanation Answers "Why Did This Candidate Receive This Ranking?" ────
def test_rank_candidates_contextualizes_explanation(sample_jd, sample_strong_resume, sample_entry_resume):
    res1 = final_score(0.85, 0.70, 0.90, sample_strong_resume, sample_jd)
    res2 = final_score(0.40, 0.25, 0.60, sample_entry_resume, sample_jd)

    candidates = [
        {"name": "Alice.pdf", "score": res1["final_score"], "keyword_ratio": 0.70, "explanation": res1["explanation"]},
        {"name": "Bob.pdf", "score": res2["final_score"], "keyword_ratio": 0.25, "explanation": res2["explanation"]},
    ]

    ranked = rank_candidates(candidates)

    assert ranked[0]["name"] == "Alice.pdf"
    assert ranked[0]["rank"] == 1
    assert ranked[1]["name"] == "Bob.pdf"
    assert ranked[1]["rank"] == 2

    # The summary explanation must directly state the candidate's ranking
    assert "Ranked #1 of 2" in ranked[0]["explanation"]["summary_explanation"]
    assert "Ranked #2 of 2" in ranked[1]["explanation"]["summary_explanation"]
