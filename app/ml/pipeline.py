"""
sklearn pipeline construction: ColumnTransformer (encoding + scaling) wrapped
around a classifier. Built as a single ``Pipeline`` object so that it can be
serialized and used as one unit for both training and inference, eliminating
train/serve skew.

Leakage prevention
------------------
All statistical transforms (imputation, scaling, one-hot encoding) are steps
inside the sklearn Pipeline / ColumnTransformer.  They are fit **only** on the
training partition and applied without re-fitting to val/test, which is the
sklearn-standard way to prevent feature-leakage.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Return the feature-preprocessing ColumnTransformer.

    Numeric branch:
      1. ``SimpleImputer(strategy='median')`` – handles any residual NaN values
         that survive the upstream cleaning step.  Because it lives inside this
         Pipeline, the median is computed only on training data and applied
         consistently to val/test.
      2. ``StandardScaler`` – zero-mean, unit-variance normalization.

    Categorical branch:
      ``OneHotEncoder(handle_unknown='ignore')`` – one-hot encodes low-cardinality
      categoricals; unknown categories at inference time produce an all-zero row
      (never crashes the API).
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_model_pipeline(estimator) -> Pipeline:
    """Wrap an estimator with the shared preprocessing step."""
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("classifier", estimator)])


# ── Candidate models for comparison ──────────────────────────────────────────
def get_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Return a dict of {name: pipeline} for model comparison."""
    return {
        "logistic_regression": build_model_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
        ),
        "random_forest": build_model_pipeline(
            RandomForestClassifier(class_weight="balanced", random_state=random_state)
        ),
        "gradient_boosting": build_model_pipeline(
            GradientBoostingClassifier(random_state=random_state)
        ),
    }


# ── Hyperparameter search spaces (used with RandomizedSearchCV / GridSearchCV) ─
def get_param_grids() -> dict[str, dict]:
    return {
        "logistic_regression": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
        },
        "random_forest": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [None, 5, 10, 20],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
        "gradient_boosting": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [2, 3, 4],
            "classifier__learning_rate": [0.01, 0.05, 0.1],
            "classifier__subsample": [0.7, 0.85, 1.0],
        },
    }
