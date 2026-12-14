"""
Extract structured features from raw resume text, mirroring the schema used
to train the ML model (app/ml/preprocessing.py).

Because uploaded resumes are unstructured text (not the tabular HR dataset),
this module uses heuristics — regex/keyword based — to estimate the same
feature set the model was trained on. To make these heuristics far more
accurate, it consults `data/processed/enrichment_lookup.json`
(see app/ml/enrichment.py), which is mined from several auxiliary resume /
job corpora shipped with the project:

    - skills_vocabulary  (resume_data.csv + jobss.csv)   -> accurate
      `skills_count` via vocabulary matching instead of naive section parsing.
    - job_role_taxonomy  (UpdatedResumeDataSet.csv, Resume.csv, jobss.csv,
      training_data.csv) -> maps hundreds of real-world job titles/categories
      onto the 4 canonical `Job Role` values the model was trained on.
    - education_taxonomy (resume_data.csv degree/field strings) -> maps many
      degree/field phrasings onto the canonical `Education` categories.

If the enrichment lookup has not been generated yet (run
`python -m app.ml.enrichment`), small built-in defaults are used so the
pipeline still works end-to-end.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd

from app.config.settings import PROCESSED_DATA_DIR
from app.ml.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from app.utils.logger import get_logger

logger = get_logger(__name__)

ENRICHMENT_PATH = PROCESSED_DATA_DIR / "enrichment_lookup.json"

# ── Fallback taxonomies (used if enrichment lookup is unavailable) ──────────
_DEFAULT_EDUCATION_PATTERNS = {
    "PhD": [r"\bph\.?d\b", r"\bdoctor of philosophy\b"],
    "M.Tech": [r"\bm\.?tech\b", r"\bmaster of technology\b"],
    "MBA": [r"\bmba\b", r"\bmaster of business\b"],
    "B.Tech": [r"\bb\.?tech\b", r"\bbachelor of technology\b"],
    "B.Sc": [r"\bb\.?sc\b", r"\bbachelor of science\b"],
}

_DEFAULT_JOB_ROLE_PATTERNS = {
    "AI Researcher": [r"\bai research\b", r"\bmachine learning research\b", r"\bresearch scientist\b"],
    "Data Scientist": [r"\bdata scien"],
    "Cybersecurity Analyst": [r"\bcyber ?security\b", r"\bsecurity analyst\b", r"\bpenetration test"],
    "Software Engineer": [r"\bsoftware (engineer|developer)\b", r"\bbackend\b", r"\bfull[- ]?stack\b"],
}

_DEFAULT_CERTIFICATION_PATTERNS = {
    "AWS Certified": [r"\baws certif"],
    "Google ML": [r"\bgoogle (cloud )?(ml|machine learning) (certif|engineer)"],
    "Deep Learning Specialization": [r"\bdeep learning specialization\b"],
}

EXPERIENCE_PATTERN = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs)\b", re.IGNORECASE)
PROJECTS_PATTERN = re.compile(r"\bprojects?\b", re.IGNORECASE)


_enrichment = None
_compiled_skills_regex = None


def _load_enrichment() -> dict:
    """Load the mined taxonomies, or fall back to small built-in defaults."""
    global _enrichment
    if _enrichment is not None and _enrichment.get("skills_vocabulary"):
        return _enrichment

    if ENRICHMENT_PATH.exists():
        try:
            with open(ENRICHMENT_PATH, "r", encoding="utf-8") as f:
                lookup = json.load(f)
            logger.info(
                "Loaded enrichment lookup: %d skills, %d job-role mappings, %d education mappings.",
                len(lookup.get("skills_vocabulary", [])),
                len(lookup.get("job_role_taxonomy", {})),
                len(lookup.get("education_taxonomy", {})),
            )
            _enrichment = lookup
            return _enrichment
        except Exception as exc:
            logger.warning("Could not load enrichment lookup (%s); using built-in defaults.", exc)

    return {
        "skills_vocabulary": [],
        "job_role_taxonomy": {},
        "education_taxonomy": {},
        "canonical_job_roles": ["AI Researcher", "Data Scientist", "Cybersecurity Analyst", "Software Engineer"],
        "canonical_education": ["PhD", "M.Tech", "MBA", "B.Tech", "B.Sc"],
    }


def _skills_regex():
    global _compiled_skills_regex
    if _compiled_skills_regex is not None:
        return _compiled_skills_regex

    vocab = _load_enrichment().get("skills_vocabulary", [])
    if not vocab:
        return None
    # Sort longest-first so multi-word skills match before their substrings.
    escaped = sorted((re.escape(s) for s in vocab), key=len, reverse=True)
    pattern = r"\b(?:" + "|".join(escaped) + r")\b"
    _compiled_skills_regex = re.compile(pattern, re.IGNORECASE)
    return _compiled_skills_regex


def _match_category(text: str, patterns: dict[str, list[str]], default: str) -> str:
    lowered = text.lower()
    for category, regex_list in patterns.items():
        for pattern in regex_list:
            if re.search(pattern, lowered):
                return category
    return default


def _match_via_taxonomy(text: str, taxonomy: dict[str, str], fallback_patterns: dict[str, list[str]], default: str) -> str:
    """First try substring lookups against a mined taxonomy of
    (lowercased title/phrase -> canonical category); fall back to the
    smaller built-in regex patterns if nothing matches."""
    lowered = text.lower()

    if taxonomy:
        for key in sorted(taxonomy.keys(), key=len, reverse=True):
            if key and key in lowered:
                return taxonomy[key]

    return _match_category(text, fallback_patterns, default)


def _estimate_experience_years(text: str) -> float:
    matches = EXPERIENCE_PATTERN.findall(text)
    if matches:
        years = [int(m) for m in matches]
        return float(max(years))
    return 0.0


def _estimate_projects_count(text: str) -> int:
    """Rough heuristic: count bullet-like lines mentioning 'project'."""
    lines = text.splitlines()
    count = sum(1 for line in lines if PROJECTS_PATTERN.search(line))
    return min(count, 15)


def _estimate_skills_count(text: str) -> int:
    """Count occurrences of known skills (from the mined vocabulary) in the
    resume text. Falls back to a 'Skills section' heuristic if no vocabulary
    is available."""
    regex = _skills_regex()
    if regex is not None:
        matches = set(m.group(0).lower() for m in regex.finditer(text))
        if matches:
            return min(len(matches), 40)

    lowered = text.lower()
    idx = lowered.find("skill")
    if idx == -1:
        return 0

    snippet = text[idx: idx + 600]
    snippet = re.split(r"\n[A-Z][A-Za-z ]{2,30}\n", snippet)[0]

    tokens = re.split(r"[,•|\n/]", snippet)
    tokens = [t.strip() for t in tokens if 1 < len(t.strip()) < 40]
    return min(len(tokens), 40)


def _estimate_certification(text: str) -> str:
    return _match_category(text, _DEFAULT_CERTIFICATION_PATTERNS, default="None")


def build_feature_row(resume_text: str, job_description: str = "") -> pd.DataFrame:
    """Build a single-row DataFrame matching the training feature schema.

    Salary expectation cannot be inferred from resume text, so it is set to
    a documented neutral assumption at inference time.
    """
    enrichment = _load_enrichment()

    experience_years = _estimate_experience_years(resume_text)
    skills_count = _estimate_skills_count(resume_text)
    projects_count = _estimate_projects_count(resume_text)

    education = _match_via_taxonomy(
        resume_text,
        enrichment.get("education_taxonomy", {}),
        _DEFAULT_EDUCATION_PATTERNS,
        default="B.Sc",
    )

    job_role = _match_via_taxonomy(
        resume_text + " " + job_description,
        enrichment.get("job_role_taxonomy", {}),
        _DEFAULT_JOB_ROLE_PATTERNS,
        default="Software Engineer",
    )

    certification = _estimate_certification(resume_text)
    has_certification = int(certification != "None")

    # Median salary from the training distribution (documented assumption).
    salary_expectation = 90_000.0

    salary_per_experience = salary_expectation / (experience_years + 1)
    projects_per_year = projects_count / (experience_years + 1)

    row = {
        "Experience (Years)": experience_years,
        "Salary Expectation ($)": salary_expectation,
        "Projects Count": projects_count,
        "skills_count": skills_count,
        "salary_per_experience": salary_per_experience,
        "projects_per_year": projects_per_year,
        "has_certification": has_certification,
        "Education": education,
        "Job Role": job_role,
        "Certifications": certification,
    }

    ordered = {col: row[col] for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    return pd.DataFrame([ordered])


_REQUIRED_EXP_PATTERNS = [
    re.compile(r"(\d{1,2})\s*(?:\+|-|\s*to\s*\d{1,2})?\s*(?:years|yrs)\b(?:\s+of)?(?:\s+relevant)?\s+experience", re.IGNORECASE),
    re.compile(r"experience\s*(?:required)?\s*:\s*(\d{1,2})", re.IGNORECASE),
    re.compile(r"minimum\s+(?:of\s+)?(\d{1,2})\s*(?:years|yrs)", re.IGNORECASE),
    re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs)\b", re.IGNORECASE),
]


def estimate_required_experience(job_description: str) -> float | None:
    """Extract required years of experience from job description, or None if unspecified."""
    if not job_description:
        return None
    for pattern in _REQUIRED_EXP_PATTERNS:
        match = pattern.search(job_description)
        if match:
            try:
                return float(match.group(1))
            except (ValueError, IndexError):
                pass
    return None


def estimate_candidate_experience(resume_text: str) -> float:
    """Extract candidate years of experience from resume text."""
    return _estimate_experience_years(resume_text)

