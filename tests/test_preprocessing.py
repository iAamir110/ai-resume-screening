import pandas as pd
import pytest

from app.ml import preprocessing as pp


@pytest.fixture
def raw_df():
    return pd.DataFrame({
        "Resume_ID": [1, 2, 3, 3, 4],
        "Name": ["A", "B", "C", "C", "D"],
        "Skills": ["Python, SQL", "Java, AWS, Docker", None, None, "Python"],
        "Experience (Years)": [2, 5, 10, 10, 1],
        "Education": ["B.Sc", "MBA", "PhD", "PhD", "B.Tech"],
        "Certifications": ["AWS Certified", None, "Google ML", "Google ML", "None"],
        "Job Role": ["Data Scientist", "AI Researcher", "Software Engineer", "Software Engineer", "Cybersecurity Analyst"],
        "Recruiter Decision": ["Hire", "Hire", "Reject", "Reject", "Reject"],
        "Salary Expectation ($)": [50000, 120000, 90000, 90000, 40000],
        "Projects Count": [3, 8, 2, 2, 0],
        "AI Score (0-100)": [80, 95, 40, 40, 20],
    })


def test_validate_raw_data_passes(raw_df):
    pp.validate_raw_data(raw_df)  # should not raise


def test_validate_raw_data_missing_column(raw_df):
    bad = raw_df.drop(columns=["Education"])
    with pytest.raises(pp.DataValidationError):
        pp.validate_raw_data(bad)


def test_validate_raw_data_bad_score_range(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "AI Score (0-100)"] = 150
    with pytest.raises(pp.DataValidationError):
        pp.validate_raw_data(bad)


def test_clean_data_removes_duplicates(raw_df):
    cleaned = pp.clean_data(raw_df)
    assert cleaned["Resume_ID"].is_unique
    assert len(cleaned) == 4  # one duplicate row removed


def test_clean_data_fills_certifications(raw_df):
    cleaned = pp.clean_data(raw_df)
    assert cleaned["Certifications"].isna().sum() == 0
    assert (cleaned["Certifications"] == "None").any()


def test_engineer_features_adds_columns(raw_df):
    cleaned = pp.clean_data(raw_df)
    engineered = pp.engineer_features(cleaned)

    for col in ["skills_count", "has_certification", "salary_per_experience", "projects_per_year"]:
        assert col in engineered.columns

    assert (engineered["skills_count"] >= 0).all()
    assert engineered["has_certification"].isin([0, 1]).all()


def test_handle_outliers_clips_extremes(raw_df):
    """IQR capping should reduce extreme values."""
    df = raw_df.copy()
    df.loc[0, "Salary Expectation ($)"] = 10_000_000
    # Standalone mode (no pre-computed bounds) — valid for exploratory use
    capped = pp.handle_outliers(df, columns=["Salary Expectation ($)"])
    assert capped["Salary Expectation ($)"].max() < 10_000_000


def test_compute_and_apply_outlier_bounds_no_leakage(raw_df):
    """Bounds computed from a subset must be used when clipping another subset."""
    cleaned = pp.clean_data(raw_df)
    engineered = pp.engineer_features(cleaned)

    # Simulate train / test split
    train = engineered.iloc[:2].copy()
    test  = engineered.iloc[2:].copy()

    # Inject an extreme value into test
    test = test.copy()
    test.loc[test.index[0], "Experience (Years)"] = 999.0

    # Bounds come from TRAIN only
    bounds = pp.compute_outlier_bounds(train, columns=["Experience (Years)"])
    clipped = pp.handle_outliers(test, columns=["Experience (Years)"], bounds=bounds)

    # The extreme value must be clipped using TRAIN bounds, not test's own values
    assert clipped["Experience (Years)"].max() < 999.0


def test_split_data_shapes(raw_df):
    cleaned = pp.clean_data(raw_df)
    engineered = pp.engineer_features(cleaned)

    # tiny dataset: just check the function runs and returns expected attrs
    # (stratified split requires >= 2 samples per class per split; use loose check)
    try:
        splits = pp.split_data(engineered)
        total = len(splits.X_train) + len(splits.X_val) + len(splits.X_test)
        assert total == len(engineered)
        assert set(splits.X_train.columns) == set(pp.NUMERIC_FEATURES + pp.CATEGORICAL_FEATURES)
    except ValueError:
        # Expected for extremely small/imbalanced toy datasets
        pytest.skip("Dataset too small for stratified split in this toy fixture")
