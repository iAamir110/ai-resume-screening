from app.core.feature_extraction import build_feature_row
from app.ml.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def test_build_feature_row_schema():
    resume_text = (
        "John Doe\n"
        "Skills: Python, Machine Learning, SQL, Docker, AWS\n"
        "5 years of experience as a Data Scientist.\n"
        "B.Tech in Computer Science.\n"
        "AWS Certified Solutions Architect.\n"
        "Projects: Built 3 projects including a recommendation engine project.\n"
    )
    row = build_feature_row(resume_text, job_description="Looking for a data scientist with Python and SQL.")

    assert list(row.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert row.loc[0, "Experience (Years)"] == 5.0
    assert row.loc[0, "skills_count"] >= 1
    assert row.loc[0, "has_certification"] in (0, 1)
    assert row.loc[0, "Education"] in ["PhD", "M.Tech", "MBA", "B.Tech", "B.Sc"]
    assert row.loc[0, "Job Role"] in ["AI Researcher", "Data Scientist", "Cybersecurity Analyst", "Software Engineer"]


def test_build_feature_row_empty_text():
    row = build_feature_row("", job_description="")
    assert row.loc[0, "Experience (Years)"] == 0.0
    assert row.loc[0, "Projects Count"] == 0
    assert row.loc[0, "Education"] == "B.Sc"


def test_enrichment_lookup_loads_if_present():
    from app.core.feature_extraction import _load_enrichment

    lookup = _load_enrichment()
    assert "skills_vocabulary" in lookup
    assert "job_role_taxonomy" in lookup
    assert "education_taxonomy" in lookup
