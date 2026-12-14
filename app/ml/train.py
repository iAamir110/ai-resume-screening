"""
Model training pipeline.

- Trains multiple candidate classifiers (Logistic Regression, Random Forest,
  Gradient Boosting) to predict the recruiter's Hire/Reject decision.
- Performs stratified k-fold cross-validation for model comparison.
- Runs randomized hyperparameter search on the best candidate.
- Evaluates on a held-out validation set and a final test set.
- Persists the best pipeline (preprocessing + model) as a single artifact.
- Logs metrics/params to MLflow when available (falls back gracefully).
- Writes a human-readable evaluation report (JSON + Markdown).

Run with:  python -m app.ml.train
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score

from app.config.settings import ARTIFACTS_DIR, REPORTS_DIR, settings
from app.core.exceptions import ModelTrainingError
from app.ml.pipeline import get_candidate_models, get_param_grids
from app.ml.preprocessing import run_pipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "resume_screening_model.joblib"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.json"


def _evaluate(pipeline, X, y) -> dict[str, Any]:
    y_pred = pipeline.predict(X)
    y_proba = pipeline.predict_proba(X)[:, 1]

    return {
        "accuracy": round(accuracy_score(y, y_pred), 4),
        "precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, y_proba), 4),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "classification_report": classification_report(y, y_pred, output_dict=True, zero_division=0),
    }


def compare_models(X_train, y_train) -> dict[str, float]:
    """Stratified k-fold CV comparison of candidate models. Returns mean ROC-AUC per model."""
    cv = StratifiedKFold(n_splits=settings.cv_folds, shuffle=True, random_state=settings.random_state)
    scores: dict[str, float] = {}

    for name, pipeline in get_candidate_models(settings.random_state).items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        scores[name] = float(np.mean(cv_scores))
        logger.info("Model '%s' -> mean ROC-AUC (CV): %.4f (+/- %.4f)", name, np.mean(cv_scores), np.std(cv_scores))

    return scores


def tune_best_model(best_name: str, X_train, y_train):
    """Randomized hyperparameter search for the chosen model family."""
    candidates = get_candidate_models(settings.random_state)
    param_grids = get_param_grids()

    pipeline = candidates[best_name]
    grid = param_grids[best_name]

    cv = StratifiedKFold(n_splits=settings.cv_folds, shuffle=True, random_state=settings.random_state)

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=grid,
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=settings.random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    logger.info("Best params for '%s': %s", best_name, search.best_params_)
    logger.info("Best CV ROC-AUC: %.4f", search.best_score_)

    return search.best_estimator_, search.best_params_, float(search.best_score_)


def _try_mlflow_log(model_name: str, params: dict, metrics: dict) -> None:
    try:
        import os
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)

        with mlflow.start_run(run_name=f"{model_name}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"):
            mlflow.log_params(params)
            flat_metrics = {
                k: v for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            mlflow.log_metrics(flat_metrics)
            mlflow.set_tag("model_family", model_name)
    except Exception as exc:  # pragma: no cover - tracking is best-effort
        logger.warning("MLflow logging skipped: %s", exc)


def train(save: bool = True) -> dict[str, Any]:
    """End-to-end training: preprocessing -> compare -> tune -> evaluate -> save."""
    logger.info("Starting training run...")

    splits = run_pipeline(save=True)

    cv_scores = compare_models(splits.X_train, splits.y_train)
    best_name = max(cv_scores, key=cv_scores.get)
    logger.info("Best model from CV comparison: %s (ROC-AUC=%.4f)", best_name, cv_scores[best_name])

    best_pipeline, best_params, best_cv_score = tune_best_model(best_name, splits.X_train, splits.y_train)

    val_metrics = _evaluate(best_pipeline, splits.X_val, splits.y_val)
    test_metrics = _evaluate(best_pipeline, splits.X_test, splits.y_test)

    logger.info("Validation metrics: %s", {k: v for k, v in val_metrics.items() if isinstance(v, float)})
    logger.info("Test metrics: %s", {k: v for k, v in test_metrics.items() if isinstance(v, float)})

    if test_metrics["roc_auc"] < 0.6:
        raise ModelTrainingError(
            f"Trained model performance too low (ROC-AUC={test_metrics['roc_auc']}); refusing to save."
        )

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_family": best_name,
        "best_params": best_params,
        "cv_comparison_roc_auc": cv_scores,
        "cv_best_score": best_cv_score,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training_rows": len(splits.X_train),
        "validation_rows": len(splits.X_val),
        "test_rows": len(splits.X_test),
    }

    _try_mlflow_log(best_name, best_params, test_metrics)

    if save:
        _save_artifacts(best_pipeline, report)

    return report


def _save_artifacts(pipeline, report: dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_ARTIFACT_PATH)
    logger.info("Model artifact saved to %s", MODEL_ARTIFACT_PATH)

    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Model card saved to %s", MODEL_CARD_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = REPORTS_DIR / "evaluation_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_render_markdown_report(report))
    logger.info("Evaluation report saved to %s", md_path)


def _render_markdown_report(report: dict) -> str:
    test = report["test_metrics"]
    val = report["validation_metrics"]
    cv = report["cv_comparison_roc_auc"]

    lines = [
        "# Model Evaluation Report",
        "",
        f"**Trained at:** {report['trained_at']}",
        f"**Selected model family:** `{report['model_family']}`",
        f"**Best hyperparameters:** `{report['best_params']}`",
        "",
        "## Cross-Validation Model Comparison (ROC-AUC)",
        "",
        "| Model | Mean ROC-AUC |",
        "|---|---|",
    ]
    for name, score in sorted(cv.items(), key=lambda x: -x[1]):
        lines.append(f"| {name} | {score:.4f} |")

    lines += [
        "",
        "## Validation Set Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {val['accuracy']:.4f} |",
        f"| Precision | {val['precision']:.4f} |",
        f"| Recall | {val['recall']:.4f} |",
        f"| F1 | {val['f1']:.4f} |",
        f"| ROC-AUC | {val['roc_auc']:.4f} |",
        "",
        "## Test Set Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {test['accuracy']:.4f} |",
        f"| Precision | {test['precision']:.4f} |",
        f"| Recall | {test['recall']:.4f} |",
        f"| F1 | {test['f1']:.4f} |",
        f"| ROC-AUC | {test['roc_auc']:.4f} |",
        "",
        "## Confusion Matrix (Test Set)",
        "",
        "```",
        f"{np.array(test['confusion_matrix'])}",
        "```",
        "",
        f"- Training rows: {report['training_rows']}",
        f"- Validation rows: {report['validation_rows']}",
        f"- Test rows: {report['test_rows']}",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    result = train()
    print(json.dumps({k: v for k, v in result.items() if k != "test_metrics" or True}, indent=2, default=str))
