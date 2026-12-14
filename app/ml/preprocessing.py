"""
Data preprocessing pipeline for the AI Resume Screening dataset.

This module implements a full, reproducible preprocessing pipeline:

    1. Validation       – schema / type / range checks
    2. Cleaning         – duplicate removal, categorical missing-value handling
    3. Feature engineering – derived ratios, skill counts, flags
    4. Splitting        – stratified train / validation / test split (MUST
       happen BEFORE any statistics-based transformations to prevent leakage)
    5. Outlier handling – IQR-based capping using bounds fit on TRAIN only,
       then applied to val/test.  Numeric median imputation is delegated to
       ``SimpleImputer`` inside the sklearn ColumnTransformer (see
       pipeline.py) which is also fit on train only.
    6. Encoding & Scaling – handled inside the sklearn ColumnTransformer
       (see app/ml/pipeline.py) to avoid leakage between train/val/test.
    7. Leakage prevention – `AI Score (0-100)` is dropped from the
       classification feature set because it is a near-perfect proxy for
       the target (`Recruiter Decision`); it is retained only as an
       auxiliary regression target for the explainability dashboard.

Running this module as a script will read the raw CSV, run the full
pipeline and write the processed splits to ``data/processed/``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.config.settings import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    settings,
)
from app.core.exceptions import DataProcessingError, DataValidationError
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Column groups ─────────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "Experience (Years)",
    "Salary Expectation ($)",
    "Projects Count",
    "skills_count",
    "salary_per_experience",
    "projects_per_year",
    "has_certification",
]

CATEGORICAL_FEATURES = [
    "Education",
    "Job Role",
    "Certifications",
]

TARGET_COLUMN = settings.target_column          # "Recruiter Decision"
SCORE_COLUMN = settings.score_column            # "AI Score (0-100)"  (auxiliary)

REQUIRED_RAW_COLUMNS = {
    "Resume_ID",
    "Name",
    "Skills",
    "Experience (Years)",
    "Education",
    "Certifications",
    "Job Role",
    "Recruiter Decision",
    "Salary Expectation ($)",
    "Projects Count",
    "AI Score (0-100)",
}


@dataclass
class SplitData:
    """Container for train / validation / test splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    score_train: pd.Series
    score_val: pd.Series
    score_test: pd.Series


# ── 1. Validation ────────────────────────────────────────────────────────────
def validate_raw_data(df: pd.DataFrame) -> None:
    """Validate schema, dtypes and value ranges of the raw dataframe."""
    missing_cols = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise DataValidationError("Raw dataset is empty.")

    numeric_cols = ["Experience (Years)", "Salary Expectation ($)", "Projects Count", SCORE_COLUMN]
    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column '{col}' is expected to be numeric.")

    if (df["Experience (Years)"] < 0).any():
        raise DataValidationError("Negative values found in 'Experience (Years)'.")

    if not df[SCORE_COLUMN].between(0, 100).all():
        raise DataValidationError(f"'{SCORE_COLUMN}' must be within [0, 100].")

    valid_decisions = {"Hire", "Reject"}
    bad_decisions = set(df[TARGET_COLUMN].dropna().unique()) - valid_decisions
    if bad_decisions:
        raise DataValidationError(f"Unexpected values in '{TARGET_COLUMN}': {bad_decisions}")

    logger.info("Raw data validation passed (%d rows, %d columns).", *df.shape)


# ── 2. Cleaning ──────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates and handle *categorical* missing values.

    Numeric imputation is intentionally NOT done here to prevent leakage.
    It is delegated to ``SimpleImputer`` inside the sklearn ColumnTransformer
    (see ``pipeline.py``), which is fit only on the training split.
    """
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates(subset=["Resume_ID"]).drop_duplicates()
    after = len(df)
    if before != after:
        logger.info("Removed %d duplicate rows.", before - after)

    # 'Certifications' uses the literal string "None" to mean "no certification"
    df["Certifications"] = df["Certifications"].fillna("None").replace("", "None")

    # Defensive fills for any unexpected categorical missingness
    for col in CATEGORICAL_FEATURES:
        if df[col].isna().any():
            logger.warning("Filling %d missing values in '%s' with 'Unknown'.", df[col].isna().sum(), col)
            df[col] = df[col].fillna("Unknown")

    df["Skills"] = df["Skills"].fillna("")

    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    logger.info("Cleaning complete. %d rows remain.", len(df))
    return df


# ── 3. Outlier handling ──────────────────────────────────────────────────────
_OUTLIER_COLS = ["Experience (Years)", "Salary Expectation ($)", "Projects Count"]


def compute_outlier_bounds(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    factor: float = 1.5,
) -> dict[str, Tuple[float, float]]:
    """Compute IQR-based clip bounds from *training data only*.

    Call this on ``X_train`` and pass the returned dict to
    ``handle_outliers(..., bounds=...)`` for all splits so that
    val/test data never influences the clipping boundaries.
    """
    columns = columns or _OUTLIER_COLS
    bounds: dict[str, Tuple[float, float]] = {}
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        bounds[col] = (q1 - factor * iqr, q3 + factor * iqr)
        logger.info("Outlier bounds for '%s': [%.2f, %.2f]", col, bounds[col][0], bounds[col][1])
    return bounds


def handle_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    factor: float = 1.5,
    bounds: dict[str, Tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Cap numeric outliers using pre-computed (or freshly computed) IQR bounds.

    To prevent leakage across train/val/test splits, always pass ``bounds``
    computed from the *training* partition via ``compute_outlier_bounds()``.
    When ``bounds`` is *None* the function computes its own bounds (suitable
    for standalone / exploratory usage only).
    """
    df = df.copy()
    columns = columns or _OUTLIER_COLS

    if bounds is None:
        bounds = compute_outlier_bounds(df, columns, factor)

    for col in columns:
        if col not in df.columns:
            continue
        lower, upper = bounds[col]
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if n_outliers:
            logger.info("Capping %d outliers in '%s' to [%.2f, %.2f].", n_outliers, col, lower, upper)
        df[col] = df[col].clip(lower=lower, upper=upper)

    return df


# ── 4. Feature engineering ───────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from raw columns."""
    df = df.copy()

    df["skills_count"] = df["Skills"].apply(
        lambda s: len([t for t in str(s).split(",") if t.strip()])
    )

    df["has_certification"] = (df["Certifications"].str.lower() != "none").astype(int)

    df["salary_per_experience"] = df["Salary Expectation ($)"] / (df["Experience (Years)"] + 1)

    df["projects_per_year"] = df["Projects Count"] / (df["Experience (Years)"] + 1)

    logger.info("Feature engineering complete. New columns: skills_count, has_certification, salary_per_experience, projects_per_year.")
    return df


# ── 5/6. Encoding & scaling are handled inside the sklearn ColumnTransformer
#         (see app/ml/pipeline.py) to avoid leakage between train/val/test.


# ── 7. Splitting ─────────────────────────────────────────────────────────────
def split_data(df: pd.DataFrame) -> SplitData:
    """Stratified train / validation / test split.

    `AI Score (0-100)` is deliberately EXCLUDED from the feature matrix
    (X) because it is derived from the same recruiter decision process and
    would leak the target. It is kept separately as an auxiliary regression
    label (`score_*`) for the explainability dashboard only.
    """
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = (df[TARGET_COLUMN] == "Hire").astype(int)
    score = df[SCORE_COLUMN].astype(float)

    X_train, X_temp, y_train, y_temp, score_train, score_temp = train_test_split(
        X, y, score,
        test_size=settings.test_size + settings.val_size,
        stratify=y,
        random_state=settings.random_state,
    )

    val_fraction_of_temp = settings.val_size / (settings.test_size + settings.val_size)
    X_val, X_test, y_val, y_test, score_val, score_test = train_test_split(
        X_temp, y_temp, score_temp,
        test_size=1 - val_fraction_of_temp,
        stratify=y_temp,
        random_state=settings.random_state,
    )

    logger.info(
        "Split sizes -> train: %d, val: %d, test: %d",
        len(X_train), len(X_val), len(X_test),
    )

    return SplitData(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        score_train=score_train.reset_index(drop=True),
        score_val=score_val.reset_index(drop=True),
        score_test=score_test.reset_index(drop=True),
    )


# ── Orchestration ─────────────────────────────────────────────────────────────
def run_pipeline(raw_filename: str | None = None, save: bool = True) -> SplitData:
    """Run the full preprocessing pipeline end-to-end.

    Ordering (leakage-safe):
    1. Load & validate raw data.
    2. Clean (duplicates + categoricals).
    3. Engineer features (purely row-wise derivations, no cross-row stats).
    4. Split into train / val / test (stratified).
    5. Compute outlier bounds from TRAIN ONLY, then clip all splits.
       (Numeric imputation is handled later inside the sklearn
        ColumnTransformer which is fit on train only.)
    """
    raw_filename = raw_filename or settings.raw_dataset_name
    raw_path = RAW_DATA_DIR / raw_filename

    if not raw_path.exists():
        raise DataProcessingError(f"Raw dataset not found at {raw_path}")

    logger.info("Loading raw dataset from %s", raw_path)
    df = pd.read_csv(raw_path)

    validate_raw_data(df)
    df = clean_data(df)
    df = engineer_features(df)

    splits = split_data(df)

    # Compute IQR bounds from training data ONLY, then apply to all splits.
    train_bounds = compute_outlier_bounds(splits.X_train)
    splits.X_train = handle_outliers(splits.X_train, bounds=train_bounds)
    splits.X_val   = handle_outliers(splits.X_val,   bounds=train_bounds)
    splits.X_test  = handle_outliers(splits.X_test,  bounds=train_bounds)

    if save:
        # Reconstruct a clipped full_df for inspection/export
        full_df = df.copy()
        full_df = handle_outliers(full_df, bounds=train_bounds)
        _save_splits(splits, full_df)

    return splits


def _save_splits(splits: SplitData, full_df: pd.DataFrame) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    def _combine(X: pd.DataFrame, y: pd.Series, score: pd.Series) -> pd.DataFrame:
        out = X.copy()
        out[TARGET_COLUMN] = y.map({1: "Hire", 0: "Reject"})
        out[SCORE_COLUMN] = score
        return out

    _combine(splits.X_train, splits.y_train, splits.score_train).to_csv(
        PROCESSED_DATA_DIR / "train.csv", index=False
    )
    _combine(splits.X_val, splits.y_val, splits.score_val).to_csv(
        PROCESSED_DATA_DIR / "val.csv", index=False
    )
    _combine(splits.X_test, splits.y_test, splits.score_test).to_csv(
        PROCESSED_DATA_DIR / "test.csv", index=False
    )

    full_df.to_csv(PROCESSED_DATA_DIR / "full_cleaned.csv", index=False)

    metadata = {
        "rows_total": len(full_df),
        "rows_train": len(splits.X_train),
        "rows_val": len(splits.X_val),
        "rows_test": len(splits.X_test),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "score_column": SCORE_COLUMN,
        "class_balance_train": splits.y_train.value_counts(normalize=True).to_dict(),
    }
    with open(PROCESSED_DATA_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info("Processed data and metadata written to %s", PROCESSED_DATA_DIR)


if __name__ == "__main__":
    run_pipeline()
    print("Preprocessing pipeline completed successfully.")
