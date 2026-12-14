import pandas as pd

from app.core.matcher import keyword_hit_ratio, match_score
from app.core.ranker import grade_for_score, rank_candidates
from app.utils.exporter import export_csv_string


def test_keyword_hit_ratio_basic():
    job = "We need a Python developer with experience in machine learning and SQL."
    resume = "Experienced Python developer skilled in SQL and data analysis."
    ratio = keyword_hit_ratio(resume, job)
    assert 0.0 < ratio <= 1.0


def test_keyword_hit_ratio_empty_job():
    assert keyword_hit_ratio("some resume text", "") == 0.0


def test_match_score_empty_resume():
    sem, kw, lr = match_score("", "Some job description text that is long enough.")
    assert (sem, kw, lr) == (0.0, 0.0, 0.0)


def test_grade_for_score_boundaries():
    assert grade_for_score(90) == "Excellent"
    assert grade_for_score(75) == "Good"
    assert grade_for_score(60) == "Average"
    assert grade_for_score(45) == "Below Average"
    assert grade_for_score(10) == "Poor"


def test_rank_candidates_sorting_and_status():
    results = [
        {"name": "B", "score": 50, "keyword_ratio": 0.5},
        {"name": "A", "score": 80, "keyword_ratio": 0.9},
        {"name": "C", "score": 50, "keyword_ratio": 0.7},
    ]
    ranked = rank_candidates(results)

    assert ranked[0]["name"] == "A"
    assert ranked[0]["rank"] == 1
    assert ranked[0]["status"] == "Shortlisted"
    # tie-break: higher keyword_ratio wins among equal scores
    assert ranked[1]["name"] == "C"
    assert ranked[2]["name"] == "B"


def test_export_csv_string_contains_headers():
    results = [{
        "rank": 1, "name": "candidate.pdf", "score": 75.0, "grade": "Good",
        "status": "Shortlisted", "semantic_sim": 0.8, "keyword_ratio": 0.6,
        "ml_hire_probability": 0.7,
    }]
    csv_text = export_csv_string(results)
    assert "Candidate" in csv_text
    assert "candidate.pdf" in csv_text
    assert "Shortlisted" in csv_text


def test_nlp_score_range():
    from app.core.scorer import nlp_score

    assert nlp_score(0.0, 0.0, 0.0) == 0.0
    assert nlp_score(1.0, 1.0, 1.0) == 100.0
    score = nlp_score(0.5, 0.5, 1.0)
    assert 0.0 <= score <= 100.0
    assert score == 55.0  # 0.5*55 + 0.5*35 + 1.0*10 = 55.0

