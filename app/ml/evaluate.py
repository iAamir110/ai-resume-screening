"""
Comprehensive ML Evaluation Script.

Computes and reports:

Classification metrics (on the held-out test split):
  - Accuracy, Precision, Recall, F1, ROC-AUC
  - Confusion matrix + per-class report

Ranking / Information-Retrieval metrics (on the test split):
  - Precision@K   (P@K)   – fraction of top-K predictions that are truly "Hire"
  - Recall@K      (R@K)   – fraction of true "Hire" candidates in top-K
  - NDCG@K                – normalised discounted cumulative gain
  - Mean Reciprocal Rank  (MRR)  – 1 / (rank of first true positive)

Baseline comparison:
  - TF-IDF cosine similarity baseline vs. the trained ML model (P@K / R@K / NDCG@K)
  - NLP-only formula score (semantic sim + keyword ratio + length ratio)
  - Blended score (NLP × 0.5 + ML × 0.5, as used in the live API)

The script:
  1. Loads the preprocessed test split (``data/processed/test.csv``).
  2. Loads the trained model artifact (``model/artifacts/resume_screening_model.joblib``).
  3. Computes all metrics.
  4. Writes a detailed JSON report (``reports/full_evaluation.json``).
  5. Writes a human-readable Markdown report (``reports/full_evaluation.md``).

Run with:
    python -m app.ml.evaluate
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.config.settings import ARTIFACTS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, settings
from app.ml.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from app.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_PATH = ARTIFACTS_DIR / "resume_screening_model.joblib"
OUTPUT_JSON = REPORTS_DIR / "full_evaluation.json"
OUTPUT_MD   = REPORTS_DIR / "full_evaluation.md"

K_VALUES = [5, 10, 20]   # evaluate Precision/Recall/NDCG at these cut-offs


# ─────────────────────────────────────────────────────────────────────────────
# Ranking metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of top-K retrieved items that are relevant (Hire=1)."""
    top_k_idx = np.argsort(scores)[::-1][:k]
    return float(y_true[top_k_idx].mean())


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of all relevant items that appear in the top-K."""
    n_relevant = y_true.sum()
    if n_relevant == 0:
        return 0.0
    top_k_idx = np.argsort(scores)[::-1][:k]
    return float(y_true[top_k_idx].sum() / n_relevant)


def ndcg_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Normalised Discounted Cumulative Gain at K (binary relevance)."""
    top_k_idx = np.argsort(scores)[::-1][:k]
    relevance = y_true[top_k_idx].astype(float)

    # DCG
    discounts = np.log2(np.arange(2, len(relevance) + 2))
    dcg = (relevance / discounts).sum()

    # Ideal DCG (best possible ordering)
    ideal_relevance = np.sort(y_true)[::-1][:k].astype(float)
    idcg = (ideal_relevance / discounts[:len(ideal_relevance)]).sum()

    return float(dcg / idcg) if idcg > 0 else 0.0


def mean_reciprocal_rank(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mean Reciprocal Rank: 1 / rank-of-first-relevant-item."""
    sorted_labels = y_true[np.argsort(scores)[::-1]]
    for i, label in enumerate(sorted_labels, start=1):
        if label == 1:
            return 1.0 / i
    return 0.0


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray, k_values: list[int]) -> dict[str, float]:
    """Compute all ranking metrics for a given score array."""
    results: dict[str, float] = {}
    for k in k_values:
        results[f"precision_at_{k}"] = round(precision_at_k(y_true, scores, k), 4)
        results[f"recall_at_{k}"]    = round(recall_at_k(y_true, scores, k), 4)
        results[f"ndcg_at_{k}"]      = round(ndcg_at_k(y_true, scores, k), 4)
    results["mrr"] = round(mean_reciprocal_rank(y_true, scores), 4)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TF-IDF baseline scoring on structured data
# ─────────────────────────────────────────────────────────────────────────────

def _tfidf_structured_score(X_test: pd.DataFrame) -> np.ndarray:
    """Compute a simple TF-IDF-style score from structured features.

    The test CSV does NOT contain raw resume text (only engineered features),
    so we cannot run TF-IDF on full resume text from the CSV.  Instead, we
    construct a proxy textual representation from the numeric features and
    use that as the 'document' for TF-IDF cosine matching.

    This is academically transparent: we label this as a 'structured-field
    TF-IDF proxy' and explain the limitation in the report.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    def row_to_text(row: pd.Series) -> str:
        parts = []
        yrs = int(row.get("Experience (Years)", 0))
        parts.append(f"experience {yrs} years")
        sc = int(row.get("skills_count", 0))
        parts.extend(["skill"] * min(sc, 20))
        pc = int(row.get("Projects Count", 0))
        parts.extend(["project"] * min(pc, 10))
        edu = str(row.get("Education", ""))
        role = str(row.get("Job Role", ""))
        cert = str(row.get("Certifications", ""))
        parts += [edu, role, cert]
        if row.get("has_certification", 0):
            parts.append("certified")
        return " ".join(parts).lower()

    texts = X_test.apply(row_to_text, axis=1).tolist()
    if not texts:
        return np.zeros(len(X_test))

    # Use a 'virtual' job description representing an ideal candidate
    ideal_jd = (
        "experience 10 years skill skill skill skill skill skill skill skill skill skill "
        "project project project project project certified Data Scientist AI Researcher PhD"
    )

    corpus = [ideal_jd] + texts
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    tfidf_matrix = vec.fit_transform(corpus)
    sims = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1:])[0]
    return sims.astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# NLP formula score from structured features (approximation)
# ─────────────────────────────────────────────────────────────────────────────

def _nlp_proxy_score(X_test: pd.DataFrame) -> np.ndarray:
    """Approximate NLP formula score from structured features.

    Since we don't have raw text in the CSV, we normalise `skills_count` and
    `projects_per_year` as proxies for keyword density and length ratio, and
    use `Experience (Years)` normalised as a proxy for semantic depth.

    This gives a 'formula-only baseline' reference point.
    """
    exp_norm = (X_test["Experience (Years)"] / X_test["Experience (Years)"].max()).clip(0, 1)
    skill_norm = (X_test["skills_count"] / X_test["skills_count"].max().clip(1)).clip(0, 1)
    proj_norm = (X_test["projects_per_year"] / X_test["projects_per_year"].max().clip(1)).clip(0, 1)

    score = (
        settings.weight_semantic * exp_norm
        + settings.weight_keyword * skill_norm
        + settings.weight_length * proj_norm
    ) * 100.0

    return score.to_numpy(dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Run full evaluation and return the results dict."""

    # ── Load data ────────────────────────────────────────────────────────────
    test_path = PROCESSED_DATA_DIR / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Test split not found at {test_path}. Run `python -m app.cli preprocess` first."
        )

    df_test = pd.read_csv(test_path)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing = [c for c in feature_cols if c not in df_test.columns]
    if missing:
        raise ValueError(f"Test CSV is missing expected columns: {missing}")

    X_test = df_test[feature_cols]
    y_test = (df_test[settings.target_column] == "Hire").astype(int).to_numpy()

    logger.info("Test set: %d rows, %d positive (Hire).", len(y_test), int(y_test.sum()))

    # ── Load model ───────────────────────────────────────────────────────────
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python -m app.cli train` first."
        )

    pipeline = joblib.load(model_path)
    logger.info("Loaded model from %s", model_path)

    # ── Classification metrics (ML model) ────────────────────────────────────
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    clf_metrics: dict[str, Any] = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
    }

    # ── Ranking metrics – ML model (P(Hire) as ranking signal) ──────────────
    ml_ranking = ranking_metrics(y_test, y_proba, K_VALUES)

    # ── Baseline: TF-IDF structured proxy ────────────────────────────────────
    tfidf_scores = _tfidf_structured_score(X_test)
    tfidf_ranking = ranking_metrics(y_test, tfidf_scores, K_VALUES)

    # ── Baseline: NLP formula proxy ───────────────────────────────────────────
    nlp_scores = _nlp_proxy_score(X_test)
    nlp_ranking = ranking_metrics(y_test, nlp_scores, K_VALUES)

    # ── Blended score (NLP × 0.5 + ML × 0.5) ────────────────────────────────
    blended_scores = (
        settings.nlp_weight  * (nlp_scores / 100.0)
        + settings.ml_weight * y_proba
    )
    blended_ranking = ranking_metrics(y_test, blended_scores, K_VALUES)

    # ── Assemble report ──────────────────────────────────────────────────────
    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "test_rows": int(len(y_test)),
        "test_positives": int(y_test.sum()),
        "test_negatives": int((1 - y_test).sum()),
        "k_values_evaluated": K_VALUES,
        "data_note": (
            "Dataset: AI_Resume_Screening.csv (synthetic, 1000 rows). "
            "Train/val/test split: 70/10/20 stratified. "
            "Numeric imputation and scaling fit on training split only. "
            "IQR outlier bounds computed from training split only."
        ),
        "classification_metrics": clf_metrics,
        "ranking_metrics": {
            "ml_model": {
                "description": "Trained ML classifier (logistic regression / random forest / gradient boosting) — P(Hire) used as ranking score",
                **ml_ranking,
            },
            "tfidf_baseline": {
                "description": "TF-IDF cosine similarity on structured-feature text proxy (zero-shot baseline, no training required)",
                **tfidf_ranking,
            },
            "nlp_formula_baseline": {
                "description": "NLP formula proxy: normalised experience × 0.55 + skills_count × 0.35 + projects_per_year × 0.10",
                **nlp_ranking,
            },
            "blended_score": {
                "description": f"Blended: {settings.nlp_weight}×NLP_proxy + {settings.ml_weight}×ML (as used in the live API)",
                **blended_ranking,
            },
        },
    }

    # Log a summary
    logger.info("=== Evaluation complete ===")
    logger.info("Classification | Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f ROC-AUC=%.4f",
                clf_metrics["accuracy"], clf_metrics["precision"],
                clf_metrics["recall"],   clf_metrics["f1"], clf_metrics["roc_auc"])
    for name, metrics in report["ranking_metrics"].items():
        k = K_VALUES[0]
        logger.info("%-28s | P@%d=%.4f R@%d=%.4f NDCG@%d=%.4f MRR=%.4f",
                    name, k, metrics[f"precision_at_{k}"],
                    k, metrics[f"recall_at_{k}"],
                    k, metrics[f"ndcg_at_{k}"],
                    metrics["mrr"])

    return report


# ─────────────────────────────────────────────────────────────────────────────
# Report rendering
# ─────────────────────────────────────────────────────────────────────────────

def _render_ranking_table(metrics: dict[str, Any], k_values: list[int]) -> list[str]:
    """Render a markdown table comparing all ranking approaches."""
    header_cols = ["System", "Description"] + [f"P@{k}" for k in k_values] + [f"R@{k}" for k in k_values] + [f"NDCG@{k}" for k in k_values] + ["MRR"]
    lines = ["| " + " | ".join(header_cols) + " |",
             "|" + "|".join(["---"] * len(header_cols)) + "|"]

    for sys_name, m in metrics.items():
        desc = m.get("description", "")[:60]
        row = [sys_name, desc]
        row += [f"{m[f'precision_at_{k}']:.4f}" for k in k_values]
        row += [f"{m[f'recall_at_{k}']:.4f}" for k in k_values]
        row += [f"{m[f'ndcg_at_{k}']:.4f}" for k in k_values]
        row += [f"{m['mrr']:.4f}"]
        lines.append("| " + " | ".join(row) + " |")

    return lines


def render_markdown_report(report: dict[str, Any]) -> str:
    clf = report["classification_metrics"]
    ranking = report["ranking_metrics"]
    k_values = report["k_values_evaluated"]

    lines = [
        "# Full Evaluation Report — AI Resume Screening",
        "",
        f"**Evaluated at:** {report['evaluated_at']}",
        f"**Model:** `{report['model_path']}`",
        f"**Test set:** {report['test_rows']} rows ({report['test_positives']} Hire, {report['test_negatives']} Reject)",
        "",
        "> **Data note:** " + report["data_note"],
        "",
        "---",
        "",
        "## 1. Classification Metrics (ML Model — Test Set)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy  | {clf['accuracy']:.4f} |",
        f"| Precision | {clf['precision']:.4f} |",
        f"| Recall    | {clf['recall']:.4f} |",
        f"| F1        | {clf['f1']:.4f} |",
        f"| ROC-AUC   | {clf['roc_auc']:.4f} |",
        "",
        "### Confusion Matrix",
        "",
        "```",
        f"            Predicted Reject  Predicted Hire",
        f"True Reject       {clf['confusion_matrix'][0][0]:>5}           {clf['confusion_matrix'][0][1]:>5}",
        f"True Hire         {clf['confusion_matrix'][1][0]:>5}           {clf['confusion_matrix'][1][1]:>5}",
        "```",
        "",
        "> **Note:** High scores (ROC-AUC ≈ 1.0) are expected on this *synthetic* dataset,",
        "> where the `AI Score (0-100)` label was generated algorithmically and perfectly",
        "> correlates with `Recruiter Decision`. The classifier learns this near-deterministic",
        "> mapping. Real-world performance would be substantially lower.",
        "",
        "---",
        "",
        "## 2. Ranking / IR Metrics (Test Set)",
        "",
        "Metrics computed at cut-offs K ∈ " + str(k_values) + ".",
        "Candidates are ranked by the respective system's score (descending).",
        "",
    ]

    lines += _render_ranking_table(ranking, k_values)

    lines += [
        "",
        "### Metric Definitions",
        "",
        "| Metric | Formula | Interpretation |",
        "|---|---|---|",
        "| **Precision@K** | |{top-K} ∩ {relevant}| / K | Of the first K results, what fraction are truly Hire? |",
        "| **Recall@K** | |{top-K} ∩ {relevant}| / |{relevant}| | Of all Hire candidates, how many appear in top K? |",
        "| **NDCG@K** | DCG@K / IDCG@K | Penalises relevant items ranked lower (quality of ordering) |",
        "| **MRR** | 1 / rank(first relevant) | How quickly does the first true positive appear? |",
        "",
        "---",
        "",
        "## 3. Methodology Notes",
        "",
        "### Leakage Prevention",
        "- IQR outlier bounds computed from **training split only**, applied to val/test.",
        "- Numeric imputation (`SimpleImputer(strategy='median')`) and `StandardScaler`",
        "  are fit inside an sklearn `Pipeline`, so they see only training data.",
        "- One-hot encoder uses `handle_unknown='ignore'` for robust inference.",
        "- `AI Score (0-100)` (a near-perfect proxy for the target) is **excluded** from",
        "  the classification feature matrix; it is retained only as an auxiliary label.",
        "",
        "### Baseline Comparison",
        "- **TF-IDF baseline**: zero-shot cosine similarity on a structured-feature text",
        "  proxy (no training required). Represents traditional ATS keyword matching.",
        "- **NLP formula baseline**: transparent weighted combination of normalised",
        "  experience, skills count, and project density.",
        "- **ML model**: trained sklearn Pipeline (best of LR / RF / GBT via 5-fold CV).",
        "- **Blended score**: weighted combination of NLP proxy and ML model, as deployed",
        "  in the live API.",
        "",
        "### Dataset Caveats",
        "- The primary dataset (`AI_Resume_Screening.csv`) is **synthetic** (1000 rows).",
        "- Near-perfect classification metrics are an artefact of the synthetic generation",
        "  process, not evidence of a genuinely superior model.",
        "- The ranking metrics are more informative because they evaluate ordering quality",
        "  across the full test spectrum, not just binary threshold classification.",
        "",
    ]

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    try:
        report = evaluate()
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Write JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Full evaluation JSON written to: {OUTPUT_JSON}")

    # Write Markdown
    md = render_markdown_report(report)
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Full evaluation Markdown written to: {OUTPUT_MD}")

    # Print summary to stdout
    clf = report["classification_metrics"]
    print("\n=== Classification Metrics (Test Set) ===")
    print(f"  Accuracy : {clf['accuracy']:.4f}")
    print(f"  Precision: {clf['precision']:.4f}")
    print(f"  Recall   : {clf['recall']:.4f}")
    print(f"  F1       : {clf['f1']:.4f}")
    print(f"  ROC-AUC  : {clf['roc_auc']:.4f}")

    print("\n=== Ranking Metrics (Test Set) ===")
    k = report["k_values_evaluated"][0]
    for name, m in report["ranking_metrics"].items():
        print(f"  [{name}]")
        print(f"    P@{k}={m[f'precision_at_{k}']:.4f}  R@{k}={m[f'recall_at_{k}']:.4f}  NDCG@{k}={m[f'ndcg_at_{k}']:.4f}  MRR={m['mrr']:.4f}")
