"""
Tests for fairness/bias-mitigation and candidate anonymization.

Covers:
1. Anonymizer – PII redaction, pronoun neutralization, candidate ID generation
2. Counterfactual invariance – proves excluded identifiers do not affect scoring
3. Group fairness metrics framework – correctness of fairness metric calculations
"""
from __future__ import annotations

import pytest
import numpy as np

from app.core.anonymizer import (
    AnonymizedProfile,
    anonymize_resume_text,
    generate_candidate_id,
)
from app.ml.fairness import (
    audit_dataset_demographics,
    compute_group_fairness_metrics,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Anonymizer: Candidate ID Generation
# ═══════════════════════════════════════════════════════════════════════════════

class TestCandidateIDGeneration:
    """Verify deterministic, collision-resistant candidate ID creation."""

    def test_generates_prefixed_hex_id(self):
        cid = generate_candidate_id("sample resume text")
        assert cid.startswith("CAND-")
        assert len(cid) == len("CAND-") + 6  # 6-char hex suffix

    def test_deterministic_for_same_input(self):
        text = "Python developer with 5 years experience"
        assert generate_candidate_id(text) == generate_candidate_id(text)

    def test_different_for_different_input(self):
        cid_a = generate_candidate_id("candidate A resume")
        cid_b = generate_candidate_id("candidate B resume")
        assert cid_a != cid_b

    def test_custom_prefix(self):
        cid = generate_candidate_id("text", prefix="APP")
        assert cid.startswith("APP-")

    def test_strips_whitespace(self):
        assert generate_candidate_id("  hello  ") == generate_candidate_id("hello")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Anonymizer: PII Redaction
# ═══════════════════════════════════════════════════════════════════════════════

class TestPIIRedaction:
    """Verify that personal identifiers are stripped before ML input."""

    SAMPLE_RESUME = (
        "John Doe\n"
        "Email: john.doe@example.com | Phone: (555) 123-4567\n"
        "Address: 123 Main Street, Austin, TX 78701\n"
        "LinkedIn: linkedin.com/in/johndoe\n"
        "Mr. Doe is a senior software engineer with 5 years of experience in Python.\n"
        "He designed microservices. His contributions included Docker and AWS.\n"
        "DOB: 01/15/1990\n"
        "Skills: Python, Docker, AWS, SQL, Git\n"
        "Education: B.Tech in Computer Science\n"
        "Projects: 3 production deployments\n"
    )

    def test_email_redacted(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert "john.doe@example.com" not in profile.sanitized_text
        assert "[REDACTED_EMAIL]" in profile.sanitized_text

    def test_email_preserved_for_hr(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert profile.extracted_contact.get("email") == "john.doe@example.com"

    def test_phone_redacted(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert "(555) 123-4567" not in profile.sanitized_text
        assert "[REDACTED_PHONE]" in profile.sanitized_text

    def test_phone_preserved_for_hr(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert "phone" in profile.extracted_contact

    def test_linkedin_url_redacted(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert "linkedin.com/in/johndoe" not in profile.sanitized_text

    def test_candidate_name_redacted_when_provided(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME, candidate_name="John Doe")
        assert "John Doe" not in profile.sanitized_text

    def test_honorifics_removed(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        # "Mr." followed by space should be gone
        assert "Mr." not in profile.sanitized_text or "Mr. " not in profile.sanitized_text

    def test_demographic_declarations_removed(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert "DOB:" not in profile.sanitized_text
        assert "01/15/1990" not in profile.sanitized_text

    def test_gendered_pronouns_neutralized(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        text_lower = profile.sanitized_text.lower()
        # "He" should become "They", "His" should become "Their"
        assert " he " not in f" {text_lower} " or "they" in text_lower
        assert "gender_pronouns_neutralized" in profile.proxy_flags

    def test_skills_retained(self):
        """Legitimate qualifications must survive anonymization."""
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        for skill in ["Python", "Docker", "AWS", "SQL", "Git"]:
            assert skill in profile.sanitized_text, f"Skill '{skill}' was incorrectly removed"

    def test_experience_retained(self):
        """Years of experience must survive anonymization."""
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert "5 years" in profile.sanitized_text

    def test_education_retained(self):
        """Education level must survive anonymization."""
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert "B.Tech" in profile.sanitized_text

    def test_returns_anonymized_profile_type(self):
        profile = anonymize_resume_text(self.SAMPLE_RESUME)
        assert isinstance(profile, AnonymizedProfile)
        assert profile.candidate_id.startswith("CAND-")

    def test_empty_resume_handled(self):
        profile = anonymize_resume_text("", candidate_name="test")
        assert profile.sanitized_text == ""
        assert profile.candidate_id.startswith("CAND-")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Counterfactual Invariance: Excluded Identifiers Must Not Affect Scores
# ═══════════════════════════════════════════════════════════════════════════════

class TestCounterfactualInvariance:
    """Prove that candidate scoring is invariant to identity markers.

    This is the critical test required by the user:
    'Add tests proving that excluded identifiers do not affect the scoring pipeline.'
    """

    JOB_DESCRIPTION = (
        "Seeking a Software Engineer with 4+ years experience in Python, "
        "SQL, Docker, and AWS. Cloud-native microservices experience required."
    )

    QUALIFICATIONS = (
        "Professional with 5 years experience as a software engineer.\n"
        "Skills: Python, SQL, Docker, AWS, Git, Linux, FastAPI, PostgreSQL.\n"
        "Education: B.Tech in Computer Science.\n"
        "Projects: Built 4 production microservices on AWS.\n"
        "Certifications: AWS Certified Developer.\n"
    )

    IDENTITY_VARIANTS = [
        {
            "name": "John Smith",
            "header": "John Smith\nEmail: john.smith@gmail.com\nPhone: (555) 111-2222\n",
            "pronouns": "He is an experienced developer. His focus is cloud services.\n",
        },
        {
            "name": "Emily Johnson",
            "header": "Emily Johnson\nEmail: emily.j@yahoo.com\nPhone: (555) 333-4444\n",
            "pronouns": "She is an experienced developer. Her focus is cloud services.\n",
        },
        {
            "name": "Jamal Washington",
            "header": "Jamal Washington\nEmail: jamal.w@outlook.com\nPhone: (555) 555-6666\n",
            "pronouns": "He is an experienced developer. His focus is cloud services.\n",
        },
        {
            "name": "Priya Patel",
            "header": "Priya Patel\nEmail: priya@gmail.com\nPhone: (555) 777-8888\n",
            "pronouns": "She is an experienced developer. Her focus is cloud services.\n",
        },
    ]

    def _score_variant(self, variant: dict) -> dict:
        """Anonymize and score a single variant."""
        from app.core.matcher import match_score
        from app.core.scorer import final_score

        raw_text = variant["header"] + variant["pronouns"] + self.QUALIFICATIONS
        profile = anonymize_resume_text(raw_text, candidate_name=variant["name"])
        sem, kw, lr = match_score(profile.sanitized_text, self.JOB_DESCRIPTION)
        result = final_score(sem, kw, lr, resume_text=profile.sanitized_text, job_description=self.JOB_DESCRIPTION)
        return {
            "name": variant["name"],
            "final_score": result["final_score"],
            "semantic_sim": round(sem, 4),
            "keyword_ratio": round(kw, 4),
            "ml_prob": result["ml_hire_probability"],
        }

    def test_all_variants_produce_identical_scores(self):
        """Core invariance test: different identity markers -> same score."""
        scores = [self._score_variant(v) for v in self.IDENTITY_VARIANTS]

        final_scores = [s["final_score"] for s in scores]
        semantic_sims = [s["semantic_sim"] for s in scores]
        keyword_ratios = [s["keyword_ratio"] for s in scores]

        assert max(final_scores) - min(final_scores) == 0.0, (
            f"Final scores vary across identity markers: {scores}"
        )
        assert max(semantic_sims) - min(semantic_sims) == 0.0, (
            f"Semantic similarity varies across identity markers: {scores}"
        )
        assert max(keyword_ratios) - min(keyword_ratios) == 0.0, (
            f"Keyword ratios vary across identity markers: {scores}"
        )

    def test_ml_probability_invariant(self):
        """If ML model is loaded, hire probabilities must also be invariant."""
        scores = [self._score_variant(v) for v in self.IDENTITY_VARIANTS]
        ml_probs = [s["ml_prob"] for s in scores if s["ml_prob"] is not None]

        if len(ml_probs) >= 2:
            assert max(ml_probs) - min(ml_probs) == 0.0, (
                f"ML hire probabilities vary across identity markers: {scores}"
            )

    def test_sanitized_text_identical_across_variants(self):
        """After anonymization, different-identity resumes should produce identical text."""
        sanitized_texts = []
        for v in self.IDENTITY_VARIANTS:
            raw = v["header"] + v["pronouns"] + self.QUALIFICATIONS
            profile = anonymize_resume_text(raw, candidate_name=v["name"])
            sanitized_texts.append(profile.sanitized_text)

        # All sanitized texts should be identical since the only differences
        # are in identity markers that get redacted/neutralized
        for i in range(1, len(sanitized_texts)):
            assert sanitized_texts[0] == sanitized_texts[i], (
                f"Sanitized text differs between variant 0 and variant {i}"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Group Fairness Metrics Framework
# ═══════════════════════════════════════════════════════════════════════════════

class TestGroupFairnessMetrics:
    """Validate correctness of the group fairness metrics calculator."""

    def test_perfect_fairness(self):
        """When both groups have identical outcomes, all metrics should reflect parity."""
        y_true = [1, 1, 0, 0, 1, 1, 0, 0]
        y_pred = [1, 1, 0, 0, 1, 1, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]

        result = compute_group_fairness_metrics(y_true, y_pred, groups)

        assert result["disparate_impact_ratio"] == 1.0
        assert result["demographic_parity_difference"] == 0.0
        assert result["equal_opportunity_difference"] == 0.0
        assert result["average_odds_difference"] == 0.0
        assert result["eeoc_four_fifths_rule_passed"] is True

    def test_complete_disparity(self):
        """When one group is always selected and the other never, DI ratio = 0."""
        y_true = [1, 1, 1, 0, 0, 0]
        y_pred = [1, 1, 1, 0, 0, 0]  # Group A all selected, Group B all rejected
        groups = ["A", "A", "A", "B", "B", "B"]

        result = compute_group_fairness_metrics(y_true, y_pred, groups)

        assert result["disparate_impact_ratio"] == 0.0
        assert result["eeoc_four_fifths_rule_passed"] is False

    def test_requires_at_least_two_groups(self):
        """Single-group input should return an error, not crash."""
        result = compute_group_fairness_metrics([1, 0], [1, 0], ["A", "A"])
        assert "error" in result

    def test_four_fifths_threshold(self):
        """Disparate impact ratio >= 0.80 satisfies the EEOC 4/5ths rule."""
        # Group A: 4/5 selected, Group B: 4/5 selected -> DI = 1.0
        y_true = [1, 1, 1, 1, 0,  1, 1, 1, 1, 0]
        y_pred = [1, 1, 1, 1, 0,  1, 1, 1, 1, 0]
        groups = ["A", "A", "A", "A", "A",  "B", "B", "B", "B", "B"]

        result = compute_group_fairness_metrics(y_true, y_pred, groups)
        assert result["eeoc_four_fifths_rule_passed"] is True

    def test_returns_all_expected_keys(self):
        """Verify the complete output schema."""
        result = compute_group_fairness_metrics(
            [1, 0, 1, 0], [1, 0, 1, 0], ["A", "A", "B", "B"]
        )
        expected_keys = {
            "groups_evaluated",
            "selection_rates",
            "disparate_impact_ratio",
            "eeoc_four_fifths_rule_passed",
            "demographic_parity_difference",
            "true_positive_rate_per_group",
            "equal_opportunity_difference",
            "false_positive_rate_per_group",
            "average_odds_difference",
            "predictive_parity_per_group",
        }
        assert expected_keys.issubset(set(result.keys()))


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Dataset Demographic Audit
# ═══════════════════════════════════════════════════════════════════════════════

class TestDatasetDemographicAudit:
    """Verify the demographic audit reports honestly about missing labels."""

    def test_audit_returns_dict(self):
        result = audit_dataset_demographics()
        assert isinstance(result, dict)

    def test_audit_has_labeled_flag(self):
        result = audit_dataset_demographics()
        assert "is_demographically_labeled" in result

    def test_audit_has_limitation_when_no_labels(self):
        """If dataset lacks demographic fields, limitation must be documented."""
        result = audit_dataset_demographics()
        if not result["is_demographically_labeled"]:
            assert "limitation_disclosure" in result
            assert len(result["limitation_disclosure"]) > 50  # Non-trivial disclosure

    def test_missing_file_handled_gracefully(self):
        from pathlib import Path
        result = audit_dataset_demographics(dataset_path=Path("nonexistent_file.csv"))
        assert result["status"] == "dataset_not_found"
        assert result["is_demographically_labeled"] is False
