"""Export ranked candidate results to CSV or JSON."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

FIELDNAMES = [
    "Rank",
    "Candidate ID",
    "Candidate",
    "Score",
    "Grade",
    "Status",
    "Semantic Similarity",
    "Keyword Match %",
    "ML Hire Probability",
    "Anonymized",
]


def _row(r: dict[str, Any]) -> dict[str, Any]:
    ml_prob = r.get("ml_hire_probability")
    return {
        "Rank": r.get("rank", ""),
        "Candidate ID": r.get("candidate_id", "N/A"),
        "Candidate": r.get("name", ""),
        "Score": f"{r.get('score', 0):.1f}",
        "Grade": r.get("grade", ""),
        "Status": r.get("status", ""),
        "Semantic Similarity": f"{r.get('semantic_sim', 0):.3f}",
        "Keyword Match %": f"{r.get('keyword_ratio', 0) * 100:.1f}%",
        "ML Hire Probability": f"{ml_prob:.3f}" if ml_prob is not None else "N/A",
        "Anonymized": "Yes" if r.get("is_anonymized", True) else "No",
    }


def export_csv(results: list[dict[str, Any]], filename: str) -> None:
    with open(filename, "w", newline="", encoding="utf-8") as f:
        _write_csv(f, results)


def export_csv_string(results: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    _write_csv(buf, results)
    return buf.getvalue()


def export_json_string(results: list[dict[str, Any]]) -> str:
    return json.dumps(results, indent=2, default=str)


def _write_csv(file_obj, results: list[dict[str, Any]]) -> None:
    writer = csv.DictWriter(file_obj, fieldnames=FIELDNAMES, extrasaction="ignore")
    writer.writeheader()
    for r in results:
        writer.writerow(_row(r))
