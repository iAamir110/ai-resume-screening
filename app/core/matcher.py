"""
Semantic similarity + keyword-overlap matcher.

The SentenceTransformer model is loaded once as a lazy module-level
singleton so the (relatively expensive) model load happens only on first
use, not at import time.
"""
from __future__ import annotations

import re
from functools import lru_cache

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

_model = None

STOPWORDS = frozenset({
    "and", "the", "for", "with", "that", "this", "are", "you",
    "will", "have", "from", "not", "but", "they", "our", "your",
    "all", "can", "been", "were", "has", "had", "its", "their",
    "more", "than", "into", "such", "who", "what", "when", "where",
    "which", "while", "should", "would", "could", "about", "also",
})


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading SentenceTransformer model '%s'...", settings.sentence_transformer_model)
        _model = SentenceTransformer(settings.sentence_transformer_model)
    return _model


def _tokenize(text: str) -> set[str]:
    """Lowercase alphabetic tokens with length >= 3."""
    return {w for w in re.findall(r"[a-z]{3,}", text.lower())}


def keyword_hit_ratio(resume: str, job: str) -> float:
    """Fraction of non-trivial job-description words found in the resume."""
    job_tokens = _tokenize(job) - STOPWORDS
    resume_tokens = _tokenize(resume)

    if not job_tokens:
        return 0.0

    hits = job_tokens & resume_tokens
    return len(hits) / len(job_tokens)


@lru_cache(maxsize=settings.embedding_cache_size)
def _embed(text: str):
    model = _get_model()
    return model.encode(text[:3000], convert_to_tensor=True)


def semantic_similarity(resume: str, job: str) -> float:
    """Cosine similarity between sentence embeddings, clipped to [0, 1]."""
    try:
        from sentence_transformers import util

        emb_resume = _embed(resume)
        emb_job = _embed(job)
        score = float(util.cos_sim(emb_resume, emb_job)[0][0])
        return max(0.0, min(1.0, score))
    except Exception as exc:
        logger.error("Semantic similarity computation failed: %s", exc)
        return 0.0


def match_score(resume: str, job: str) -> tuple[float, float, float]:
    """Return (semantic_similarity, keyword_ratio, length_ratio), all in [0, 1]."""
    if not resume.strip():
        return 0.0, 0.0, 0.0

    sem = semantic_similarity(resume, job)
    kw = keyword_hit_ratio(resume, job)
    length_ratio = min(len(resume) / max(len(job), 1), 1.0)

    return sem, kw, length_ratio


# Curated high-frequency technical skills (with canonical display casing)
CANONICAL_TECH_SKILLS = {
    "python": "Python",
    "sql": "SQL",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "r": "R",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "html": "HTML",
    "css": "CSS",
    "react": "React",
    "angular": "Angular",
    "vue": "Vue",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "azure": "Azure",
    "gcp": "GCP",
    "git": "Git",
    "linux": "Linux",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "computer vision": "Computer Vision",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "keras": "Keras",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-Learn",
    "spark": "Spark",
    "hadoop": "Hadoop",
    "tableau": "Tableau",
    "power bi": "Power BI",
    "agile": "Agile",
    "scrum": "Scrum",
    "ci/cd": "CI/CD",
    "rest api": "REST API",
    "graphql": "GraphQL",
    "mongodb": "MongoDB",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "redis": "Redis",
    "elasticsearch": "Elasticsearch",
    "kafka": "Kafka",
    "flask": "Flask",
    "django": "Django",
    "fastapi": "FastAPI",
    "spring boot": "Spring Boot",
    "cybersecurity": "Cybersecurity",
    "penetration testing": "Penetration Testing",
    "devops": "DevOps",
    "cloud computing": "Cloud Computing",
    "data analysis": "Data Analysis",
    "data engineering": "Data Engineering",
    "big data": "Big Data",
}

# Generic words that should not be classified as standalone technical skills
GENERIC_NON_SKILLS = frozenset({
    "developer", "engineer", "specialist", "manager", "lead", "analyst",
    "consultant", "intern", "associate", "candidate", "professional",
    "experience", "years", "knowledge", "ability", "skills", "skill",
    "team", "work", "working", "job", "role", "responsibilities",
    "system", "systems", "service", "services", "project", "projects",
    "level", "strong", "excellent", "proven", "track", "record",
})


def _get_skill_catalog() -> dict[str, str]:
    """Combine curated skills and mined enrichment vocabulary into a lower->canonical dict."""
    catalog = dict(CANONICAL_TECH_SKILLS)
    try:
        from app.core.feature_extraction import _load_enrichment
        enrichment = _load_enrichment()
        vocab = enrichment.get("skills_vocabulary", [])
        for item in vocab:
            item_clean = item.strip()
            item_lower = item_clean.lower()
            if len(item_lower) >= 2 and item_lower not in GENERIC_NON_SKILLS:
                if item_lower not in catalog:
                    catalog[item_lower] = item_clean.title()
    except Exception:
        pass
    return catalog


def _find_catalog_skills(text: str, catalog: dict[str, str]) -> set[str]:
    """Find all catalog skills present in text, returning set of canonical names."""
    if not text:
        return set()
    lowered = text.lower()
    found = set()

    for skill_lower, canonical in catalog.items():
        if len(skill_lower) < 2:
            continue
        pattern = r"(?:\b|\A)" + re.escape(skill_lower) + r"(?:\b|\Z)"
        if re.search(pattern, lowered):
            found.add(canonical)

    return found


def extract_skills_match(resume_text: str, job_description: str) -> dict[str, Any]:
    """Extract matching and missing skills between resume and job description.

    Returns:
      {
        "job_skills": list of canonical skills found in job description,
        "candidate_skills": list of canonical skills found in resume,
        "matching_skills": list of skills in both,
        "missing_skills": list of skills in job description but not in resume,
        "matching_keywords": top non-stopword overlapping keywords,
        "missing_keywords": top non-stopword job keywords missing from resume,
      }
    """
    catalog = _get_skill_catalog()

    job_skills_set = _find_catalog_skills(job_description, catalog)
    resume_skills_set = _find_catalog_skills(resume_text, catalog)

    matching_skills = sorted(list(job_skills_set & resume_skills_set))
    missing_skills = sorted(list(job_skills_set - resume_skills_set))

    # Also compute token-level keyword hits/misses for transparency
    job_tokens = _tokenize(job_description) - STOPWORDS - GENERIC_NON_SKILLS
    resume_tokens = _tokenize(resume_text)

    matching_kw = sorted(list(job_tokens & resume_tokens))[:15]
    missing_kw = sorted(list(job_tokens - resume_tokens))[:15]

    # If no catalog skills were explicitly mentioned in the JD, use the keyword set
    # as the fallback skills signal so recruiters still see concrete misses.
    display_matching = matching_skills if matching_skills else [w.title() for w in matching_kw[:8]]
    display_missing = missing_skills if missing_skills else [w.title() for w in missing_kw[:8]]

    return {
        "job_skills": sorted(list(job_skills_set)),
        "candidate_skills": sorted(list(resume_skills_set)),
        "matching_skills": display_matching,
        "missing_skills": display_missing,
        "matching_keywords": matching_kw,
        "missing_keywords": missing_kw,
    }

