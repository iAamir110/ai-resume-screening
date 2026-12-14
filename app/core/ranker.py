"""
Ranks candidates by final score (descending) and assigns a human-readable
grade for the dashboard.
"""
from __future__ import annotations

from typing import Any

from app.config.settings import settings


def grade_for_score(score: float) -> str:
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 55:
        return "Average"
    if score >= 40:
        return "Below Average"
    return "Poor"


def rank_candidates(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort by score descending; add 'rank', 'grade', and 'status' fields.

    Tie-break: higher keyword_ratio wins.
    """
    ranked = sorted(
        results,
        key=lambda r: (r.get("score", 0), r.get("keyword_ratio", 0)),
        reverse=True,
    )

    total = len(ranked)
    for i, r in enumerate(ranked, start=1):
        score_val = r.get("score", 0)
        grade_val = grade_for_score(score_val)
        status_val = "Shortlisted" if score_val >= settings.shortlist_threshold else "Rejected"

        r["rank"] = i
        r["grade"] = grade_val
        r["status"] = status_val

        # Update explanation with rank and comparative position
        expl = r.get("explanation")
        if isinstance(expl, dict):
            expl["rank"] = i
            expl["total_candidates"] = total
            expl["grade"] = grade_val
            expl["status"] = status_val

            # Ensure summary narrative answers "Why did this candidate receive this ranking?"
            old_summary = expl.get("summary_explanation", "")
            if old_summary:
                rank_prefix = f"Ranked #{i} of {total} candidates (Score: {score_val:.1f}%, {grade_val}, {status_val}). "
                # Replace any initial generic rank clause with this specific comparative placement
                if "with an overall score of" in old_summary:
                    after_clause = old_summary.split("with an overall score of", 1)[1]
                    parts = after_clause.split(". ", 1)
                    body = parts[1] if len(parts) > 1 else after_clause
                    expl["summary_explanation"] = rank_prefix + body
                else:
                    expl["summary_explanation"] = rank_prefix + old_summary

    return ranked

