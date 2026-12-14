"""
Auxiliary data enrichment.

The primary modeling dataset (`AI_Resume_Screening.csv`) is a small,
structured HR dataset (1000 rows, Resume_ID-keyed) used to train the
hire/reject classifier (see app/ml/preprocessing.py, app/ml/train.py).

The project also ships several large, unstructured resume/job corpora that
share NO keys (Resume_ID, names, timestamps) with the primary dataset and
therefore cannot be merged/joined relationally:

    - Resume.csv              (2,484 rows: ID, Resume_str, Resume_html, Category)
    - UpdatedResumeDataSet.csv (962 rows: Category, Resume)
    - resume_data.csv         (9,544 rows: structured resume fields incl. skills,
                                 major_field_of_studies, certification_skills, etc.)
    - training_data.csv       (853 rows: company_name, job_description,
                                 position_title, model_response)
    - jobss.csv               (500 rows: Job Title, Key Skills, Role Category,
                                 Functional Area, Industry, Role)

Because a relational join is not possible, this module instead ENRICHES the
pipeline by mining these corpora for three lookup taxonomies that materially
improve inference-time feature extraction from raw resume text
(app/core/feature_extraction.py):

    1. skills_vocabulary   – curated list of real-world skill tokens, mined
       from `resume_data.csv` ("skills" / "certification_skills" /
       "skills_required") and `jobss.csv` ("Key Skills"). Used to count
       skills mentioned in a resume far more accurately than a naive
       "Skills section" heuristic.

    2. job_role_taxonomy    – mapping from many real-world job-title /
       category strings (from `UpdatedResumeDataSet.csv` "Category",
       `Resume.csv` "Category", `jobss.csv` "Job Title"/"Role", and
       `training_data.csv` "position_title") onto the 4 canonical
       `Job Role` values used by `AI_Resume_Screening.csv`
       (AI Researcher, Data Scientist, Cybersecurity Analyst,
       Software Engineer). This lets the inference pipeline classify a much
       wider range of resumes into the schema the model was trained on.

    3. education_taxonomy   – mapping from free-text degree / field-of-study
       strings (`resume_data.csv` "degree_names" / "major_field_of_studies")
       onto the canonical `Education` categories
       (B.Sc, B.Tech, M.Tech, MBA, PhD) used by the training data.

Running this module builds the taxonomies and writes them to
`data/processed/enrichment_lookup.json`. `app/core/feature_extraction.py`
loads this file at import time (falling back to a small built-in default if
it has not been generated yet), so the inference pipeline benefits from the
full data ecosystem without requiring an impossible row-level join.

Run with:  python -m app.ml.enrichment
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter

import pandas as pd

from app.config.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR
from app.utils.logger import get_logger

logger = get_logger(__name__)

ENRICHMENT_PATH = PROCESSED_DATA_DIR / "enrichment_lookup.json"

CANONICAL_JOB_ROLES = [
    "AI Researcher",
    "Data Scientist",
    "Cybersecurity Analyst",
    "Software Engineer",
]

CANONICAL_EDUCATION = ["PhD", "M.Tech", "MBA", "B.Tech", "B.Sc"]

# Seed keyword rules: canonical_role -> regex fragments that, if found in a
# source category/title string, indicate that mapping. Order matters
# (first match wins) so more specific roles are checked before generic ones.
JOB_ROLE_RULES = {
    "AI Researcher": [
        r"machine learning", r"deep learning", r"\bai\b", r"artificial intelligence",
        r"research scientist", r"nlp", r"computer vision",
    ],
    "Data Scientist": [
        r"data scien", r"data analy", r"\betl\b", r"business analy", r"\bbi\b",
        r"hadoop", r"big data", r"database",
    ],
    "Cybersecurity Analyst": [
        r"cyber ?security", r"security engineer", r"penetration", r"network security",
        r"ethical hack", r"information security",
    ],
    "Software Engineer": [
        r"developer", r"software", r"engineer", r"programmer", r"devops",
        r"web design", r"full[- ]?stack", r"\.net", r"sap",
    ],
}

# Seed keyword rules for education
EDUCATION_RULES = {
    "PhD": [r"\bph\.?d\b", r"doctor of philosophy", r"doctorate"],
    "M.Tech": [r"\bm\.?tech\b", r"master of technology", r"\bm\.?e\b", r"master of engineering"],
    "MBA": [r"\bmba\b", r"master of business"],
    "B.Tech": [r"\bb\.?tech\b", r"bachelor of technology", r"\bb\.?e\b", r"bachelor of engineering"],
    "B.Sc": [r"\bb\.?sc\b", r"bachelor of science", r"\bbca\b", r"\bbba\b"],
}


def _classify(text: str, rules: dict[str, list[str]], default: str) -> str:
    lowered = str(text).lower()
    for canonical, patterns in rules.items():
        for pat in patterns:
            if re.search(pat, lowered):
                return canonical
    return default


def _safe_literal_list(value) -> list[str]:
    """Parse stringified Python lists like "['Python', 'SQL']" -> list[str]."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip() and str(x).strip().upper() != "N/A"]
    except (ValueError, SyntaxError):
        pass
    # fallback: split on common delimiters
    return [t.strip() for t in re.split(r"[,|/]", value) if t.strip()]


# ── 1. Skills vocabulary ─────────────────────────────────────────────────────
def build_skills_vocabulary(top_n: int = 400) -> list[str]:
    counter: Counter[str] = Counter()

    # resume_data.csv: 'skills', 'certification_skills', 'skills_required'
    path = RAW_DATA_DIR / "resume_data.csv"
    if path.exists():
        df = pd.read_csv(path, usecols=lambda c: c in {"skills", "certification_skills", "skills_required"})
        for col in df.columns:
            for cell in df[col].dropna():
                for skill in _safe_literal_list(cell):
                    counter[skill.strip().title()] += 1
        logger.info("Mined skills from resume_data.csv (running total %d unique).", len(counter))

    # jobss.csv: 'Key Skills' (pipe-separated)
    path = RAW_DATA_DIR / "jobss.csv"
    if path.exists():
        df = pd.read_csv(path, usecols=lambda c: c in {"Key Skills"})
        for cell in df.get("Key Skills", pd.Series(dtype=str)).dropna():
            for skill in str(cell).split("|"):
                skill = skill.strip()
                if skill:
                    counter[skill.title()] += 1
        logger.info("Mined skills from jobss.csv (running total %d unique).", len(counter))

    # Keep multi-token + meaningful single-token skills, drop noise
    vocab = [s for s, _ in counter.most_common(top_n * 2) if 2 <= len(s) <= 40]
    vocab = sorted(set(vocab))[:top_n]

    logger.info("Final skills vocabulary size: %d", len(vocab))
    return vocab


# ── 2. Job role taxonomy ─────────────────────────────────────────────────────
def build_job_role_taxonomy() -> dict[str, str]:
    taxonomy: dict[str, str] = {}

    sources: list[tuple[str, str]] = []

    path = RAW_DATA_DIR / "UpdatedResumeDataSet.csv"
    if path.exists():
        df = pd.read_csv(path, usecols=lambda c: c in {"Category"})
        sources += [("UpdatedResumeDataSet.csv", v) for v in df["Category"].dropna().unique()]

    path = RAW_DATA_DIR / "Resume.csv"
    if path.exists():
        df = pd.read_csv(path, usecols=lambda c: c in {"Category"})
        sources += [("Resume.csv", v) for v in df["Category"].dropna().unique()]

    path = RAW_DATA_DIR / "jobss.csv"
    if path.exists():
        df = pd.read_csv(path, usecols=lambda c: c in {"Job Title", "Role", "Role Category"})
        for col in ["Job Title", "Role", "Role Category"]:
            if col in df.columns:
                sources += [("jobss.csv", v) for v in df[col].dropna().unique()]

    path = RAW_DATA_DIR / "training_data.csv"
    if path.exists():
        df = pd.read_csv(path, usecols=lambda c: c in {"position_title"})
        sources += [("training_data.csv", v) for v in df["position_title"].dropna().unique()]

    counts_per_source: Counter[str] = Counter()
    for source_file, raw_value in sources:
        key = str(raw_value).strip()
        if not key or key in taxonomy:
            continue
        canonical = _classify(key, JOB_ROLE_RULES, default="Software Engineer")
        taxonomy[key.lower()] = canonical
        counts_per_source[source_file] += 1

    for src, n in counts_per_source.items():
        logger.info("Job-role taxonomy: %d entries contributed by %s", n, src)

    logger.info("Final job-role taxonomy size: %d mapped titles -> %d canonical roles",
                 len(taxonomy), len(CANONICAL_JOB_ROLES))
    return taxonomy


# ── 3. Education taxonomy ────────────────────────────────────────────────────
def build_education_taxonomy() -> dict[str, str]:
    taxonomy: dict[str, str] = {}

    path = RAW_DATA_DIR / "resume_data.csv"
    if path.exists():
        df = pd.read_csv(path, usecols=lambda c: c in {"degree_names", "major_field_of_studies"})
        values: set[str] = set()
        for col in df.columns:
            for cell in df[col].dropna():
                for v in _safe_literal_list(cell):
                    values.add(v.strip())

        for v in values:
            if not v:
                continue
            canonical = _classify(v, EDUCATION_RULES, default=None)
            if canonical:
                taxonomy[v.lower()] = canonical

        logger.info("Mined %d degree/field strings -> education taxonomy of %d entries.", len(values), len(taxonomy))

    return taxonomy


# ── Orchestration ─────────────────────────────────────────────────────────────
def build_enrichment_lookup(save: bool = True) -> dict:
    lookup = {
        "skills_vocabulary": build_skills_vocabulary(),
        "job_role_taxonomy": build_job_role_taxonomy(),
        "education_taxonomy": build_education_taxonomy(),
        "canonical_job_roles": CANONICAL_JOB_ROLES,
        "canonical_education": CANONICAL_EDUCATION,
    }

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(ENRICHMENT_PATH, "w", encoding="utf-8") as f:
            json.dump(lookup, f, indent=2)
        logger.info("Enrichment lookup written to %s", ENRICHMENT_PATH)

    return lookup


if __name__ == "__main__":
    result = build_enrichment_lookup()
    print(f"skills_vocabulary: {len(result['skills_vocabulary'])} entries")
    print(f"job_role_taxonomy: {len(result['job_role_taxonomy'])} entries")
    print(f"education_taxonomy: {len(result['education_taxonomy'])} entries")
