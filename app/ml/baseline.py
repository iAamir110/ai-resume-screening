"""
TF-IDF Cosine Similarity Baseline for Resume Screening.

This module provides a simple, interpretable baseline that represents the
"keyword frequency" approach that many traditional ATS systems use.
It is compared against the semantic (SBERT) approach in the evaluation
report to demonstrate the added value of semantic understanding.

Methodology
-----------
Given a job description and a set of resumes:
  1. All texts are vectorized with TF-IDF (unigrams + bigrams, sublinear TF).
  2. Cosine similarity between each resume vector and the JD vector is computed.
  3. Candidates are ranked by descending similarity.

This is a **retrieval** baseline, not a classification model.  It has no
training step and does not need labelled data, which mirrors how it would be
used in production (zero-shot ranking).

The classification-style baseline (does TF-IDF + logistic regression beat the
SBERT-informed feature engineering?) is handled in ``train.py`` by comparing
``logistic_regression`` (which uses the structured feature set) via CV.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Shared vectorizer instance (re-used across calls within the same process)
_vectorizer: TfidfVectorizer | None = None


def _get_vectorizer() -> TfidfVectorizer:
    """Return a lazily-initialised TF-IDF vectorizer."""
    global _vectorizer
    if _vectorizer is None:
        _vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),        # unigrams + bigrams
            sublinear_tf=True,         # apply log(1 + tf) — standard for long docs
            min_df=1,
            max_features=20_000,
            strip_accents="unicode",
            lowercase=True,
        )
    return _vectorizer


def tfidf_rank(
    resumes: list[str],
    job_description: str,
) -> list[float]:
    """Rank resumes against a job description using TF-IDF cosine similarity.

    Parameters
    ----------
    resumes:
        List of raw resume texts.
    job_description:
        Raw job description text.

    Returns
    -------
    List of similarity scores in [0, 1], one per resume (same order as input).
    """
    if not resumes or not job_description.strip():
        return [0.0] * len(resumes)

    # Fit a *fresh* vectorizer on the current corpus (JD + all resumes).
    # This is zero-shot — no separate training data required.
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_features=20_000,
        strip_accents="unicode",
        lowercase=True,
    )

    corpus = [job_description] + resumes
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vec = tfidf_matrix[0]          # first row = job description
    resume_vecs = tfidf_matrix[1:]    # remaining rows = resumes

    sims = cosine_similarity(jd_vec, resume_vecs)[0]
    return [float(s) for s in sims]


def tfidf_score_single(resume: str, job_description: str) -> float:
    """Return a single TF-IDF cosine score in [0, 1] for one resume."""
    scores = tfidf_rank([resume], job_description)
    return scores[0]
