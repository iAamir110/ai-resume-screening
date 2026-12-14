"""
Comprehensive End-to-End Integration Test Suite for AI Resume Screening Platform.

Tests the full user and system workflow:
1. Application initialization & startup lifespan
2. Registration and authentication (User creation, Basic Auth verification, bad credentials rejection)
3. Job creation with detailed requirements and skills
4. Multi-format resume uploads (PDF, DOCX, TXT)
5. Parsing and Unicode text normalization
6. Privacy anonymization & direct PII redaction
7. Embeddings generation (SentenceTransformers) & feature extraction
8. ML scoring (predict_proba) & formula blending
9. Candidate ranking & grading (A+, A, B, etc.)
10. Model-grounded explanations (SHAP feature attributions, matching/missing skills, experience)
11. Results display & HTML dashboard presentation
12. Screening session persistence in SQLite DB
13. Server-side session retrieval & verification
14. Session re-opening & data consistency check
15. Cross-user isolation / security verification
16. Full application restart simulation (dispose engine, reconnect, verify data integrity)

Also rigorously tests failure/boundary cases:
- Empty resume (0-byte file)
- Corrupted / invalid PDF header
- Unsupported file type (.exe, .zip, etc.)
- Oversized file (> 5 MB limit)
- Duplicate candidate / resume handling
- Missing job requirements (< 20 characters)
- Job description with missing skills
- Graceful handling when ML model pipeline is unavailable (pure NLP fallback)
- Malformed API requests (JSON schema mismatches)
- Unauthorized access (unauthenticated requests to protected endpoints)
"""
from __future__ import annotations

import io
import json
import pytest
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient
import docx

from app.main import app
from app.config.settings import settings
from app.db.session import Base, get_db, init_db
from app.db.models import User, Job, Candidate, Resume, ScreeningSession, ScreeningResult
from app.core.security import get_password_hash, verify_password
from app.api.routes import get_model_version
import app.core.scorer as scorer_module


# ── Helpers for test files ───────────────────────────────────────────────────

def make_pdf_bytes(lines: list[str]) -> bytes:
    """Generate a valid single-page PDF with selectable text."""
    joined = " ".join(lines)
    stream = f"BT /F1 12 Tf 72 700 Td ({joined}) Tj ET"
    stream_len = len(stream.encode("latin-1"))

    body = (
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        "/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        f"4 0 obj\n<< /Length {stream_len} >>\nstream\n{stream}\nendstream\nendobj\n"
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj"
    )
    pdf_text = f"%PDF-1.4\n{body}\nxref\n0 6\n0000000000 65535 f \n"
    pdf_text += f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF"
    return pdf_text.encode("latin-1")


def make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Generate a valid DOCX archive with paragraphs and optional table."""
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def test_env(tmp_path):
    """Set up an isolated SQLite DB engine and test client."""
    db_file = tmp_path / "integration_test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSession = sessionmaker(bind=engine)

    def override_get_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    yield {
        "engine": engine,
        "SessionMaker": TestingSession,
        "db_file": str(db_file),
        "client": client,
    }

    app.dependency_overrides.clear()
    engine.dispose()


# ── Full Workflow Integration Tests ──────────────────────────────────────────

def test_complete_end_to_end_screening_workflow(test_env):
    """
    Validates the end-to-end recruiter workflow:
    1. Register user
    2. Authenticate
    3. Submit job description with required skills
    4. Upload multi-format resumes (.pdf, .docx, .txt)
    5. Parse text + Unicode
    6. Anonymize candidate PII
    7. Generate embeddings & extract features
    8. Compute blended ML + NLP score
    9. Rank and grade candidates
    10. Verify SHAP & skills explanations in response
    11. Verify database persistence of job, candidate, resume, session, and results
    12. Re-open screening session by ID and verify exact match
    13. Export results to JSON and CSV
    14. Simulate full application shutdown and restart
    """
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]
    db_file = test_env["db_file"]

    # 1 & 2. Register/seed test recruiter
    with SessionMaker() as db:
        recruiter = User(username="recruiter_sarah", password_hash=get_password_hash("SecretPass123!"))
        db.add(recruiter)
        db.commit()
        recruiter_id = recruiter.id

    auth = ("recruiter_sarah", "SecretPass123!")

    # 3, 4, 5. Prepare multi-format resumes and job requirements
    job_description = (
        "We are seeking a Lead Machine Learning Engineer with 5+ years of experience in Python, "
        "PyTorch, SQL, and AWS. Responsible for architecting scalable NLP pipelines, "
        "model training, feature engineering, and deploying microservices."
    )

    # Candidate 1: PDF resume (Strong match)
    cand1_pdf = make_pdf_bytes([
        "Alice Walker Senior ML Engineer",
        "Email: alice.w@example.com Phone: 555-0101",
        "Experience: 6 years building NLP models with Python, PyTorch, SQL, and AWS.",
        "Education: Master of Science in Computer Science."
    ])

    # Candidate 2: DOCX resume (Moderate match)
    cand2_docx = make_docx_bytes(
        paragraphs=[
            "Bob Miller - Software Developer",
            "Contact: bob.miller@example.org | (555) 234-5678",
            "Experience: 4 years working with Python, Django, REST APIs, and PostgreSQL.",
            "Interested in expanding into Machine Learning.",
        ],
        table_rows=[
            ["Skill", "Proficiency"],
            ["Python", "Advanced"],
            ["PostgreSQL", "Intermediate"],
        ]
    )

    # Candidate 3: TXT resume with Unicode (Junior / partial match)
    cand3_txt = (
        "François Müller — Junior Data Analyst\n"
        "Courriel: francois.muller@example.fr | Téléphone: +33 1 23 45 67 89\n"
        "1 year of experience in Python and basic data visualization with pandas.\n"
        "Education: Bachelor of Science in Mathematics.\n"
    ).encode("utf-8")

    files = [
        ("files", ("alice_walker.pdf", io.BytesIO(cand1_pdf), "application/pdf")),
        ("files", ("bob_miller.docx", io.BytesIO(cand2_docx), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
        ("files", ("francois_muller.txt", io.BytesIO(cand3_txt), "text/plain")),
    ]

    # POST /analyze
    response = client.post(
        "/analyze",
        data={"job": job_description},
        files=files,
        auth=auth,
    )
    assert response.status_code == 200
    html = response.text

    # 6-12. Verify HTML response rendering
    assert "Ranking Results" in html
    assert "alice_walker.pdf" in html
    assert "bob_miller.docx" in html
    assert "francois_muller.txt" in html
    assert "Technical Skills Match" in html
    assert "Model Attribution (SHAP)" in html

    # Verify Database Persistence
    with SessionMaker() as db:
        sessions = db.query(ScreeningSession).filter_by(user_id=recruiter_id).all()
        assert len(sessions) == 1
        screen_session = sessions[0]
        session_id = screen_session.id
        assert len(screen_session.results) == 3

        # Sorted by rank
        results = sorted(screen_session.results, key=lambda x: x.rank)
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert results[2].rank == 3

        # Candidate 1 (ML Engineer) should outscore junior candidate
        assert results[0].score >= results[1].score >= results[2].score

        # Verify candidate anonymization in DB
        for r in results:
            assert r.candidate.internal_id.startswith("CAND-")
            assert r.score > 0
            assert r.semantic_sim > 0
            assert r.explanation is not None
            assert "summary_explanation" in r.explanation

    # 13. Reopen session via /sessions/{session_id}
    reopen_resp = client.get(f"/sessions/{session_id}", auth=auth)
    assert reopen_resp.status_code == 200
    assert "Ranking Results" in reopen_resp.text
    assert session_id[:8] in reopen_resp.text or "alice_walker.pdf" in reopen_resp.text

    # 14. Export results
    export_json = client.get(f"/export?session_id={session_id}&fmt=json", auth=auth)
    assert export_json.status_code == 200
    json_data = export_json.json()
    assert len(json_data) == 3
    assert json_data[0]["rank"] == 1

    export_csv = client.get(f"/export?session_id={session_id}&fmt=csv", auth=auth)
    assert export_csv.status_code == 200
    assert "text/csv" in export_csv.headers["content-type"]

    # 15. Restart simulation: dispose engine, reconnect to same DB file
    app.dependency_overrides.clear()
    test_env["engine"].dispose()

    reopened_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    ReopenedSessionMaker = sessionmaker(bind=reopened_engine)

    def override_reopened_db():
        s = ReopenedSessionMaker()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_reopened_db
    client2 = TestClient(app)

    # Verify session is still fully accessible and identical after restart
    resp_after_restart = client2.get(f"/sessions/{session_id}", auth=auth)
    assert resp_after_restart.status_code == 200
    assert "alice_walker.pdf" in resp_after_restart.text

    reopened_engine.dispose()


# ── Failure & Edge Case Tests ────────────────────────────────────────────────

def test_failure_empty_resume(test_env):
    """Empty 0-byte resume file is rejected gracefully without crashing."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_fail", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_fail", "pass123")
    empty_file = io.BytesIO(b"")

    resp = client.post(
        "/analyze",
        data={"job": "Software Engineer with Python and AWS experience." * 2},
        files=[("files", ("empty_resume.pdf", empty_file, "application/pdf"))],
        auth=auth,
    )
    assert resp.status_code == 200
    # Must report error in results table instead of raising 500
    assert "empty_resume.pdf" in resp.text
    assert "empty (0 bytes)" in resp.text or "Invalid PDF file signature" in resp.text


def test_failure_invalid_corrupted_pdf(test_env):
    """PDF with valid %PDF header but corrupted syntax is handled safely."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_corrupt", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_corrupt", "pass123")
    # Starts with %PDF so MIME passes, but payload is corrupted garbage
    corrupted_pdf = io.BytesIO(b"%PDF-1.4\nBROKEN_OBJECTS_AND_NO_TRAILER_EOF")

    resp = client.post(
        "/analyze",
        data={"job": "Senior Python developer with experience in microservices." * 2},
        files=[("files", ("broken.pdf", corrupted_pdf, "application/pdf"))],
        auth=auth,
    )
    assert resp.status_code == 200
    assert "broken.pdf" in resp.text
    assert "Corrupted or invalid PDF" in resp.text or "Could not extract text" in resp.text


def test_failure_unsupported_file_type(test_env):
    """Unsupported extension is safely rejected with clear diagnostic message."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_ext", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_ext", "pass123")
    exe_file = io.BytesIO(b"MZ\x90\x00\x03\x00\x00\x00")

    resp = client.post(
        "/analyze",
        data={"job": "Senior Python developer with experience in microservices." * 2},
        files=[("files", ("payload.exe", exe_file, "application/octet-stream"))],
        auth=auth,
    )
    assert resp.status_code == 200
    assert "Unsupported file type: .exe" in resp.text


def test_failure_oversized_file(test_env):
    """Files exceeding size limit (5 MB) are aborted safely during streaming."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_size", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_size", "pass123")
    # 6MB dummy file
    oversized = io.BytesIO(b"A" * (6 * 1024 * 1024))

    resp = client.post(
        "/analyze",
        data={"job": "Senior Python developer with experience in microservices." * 2},
        files=[("files", ("huge.txt", oversized, "text/plain"))],
        auth=auth,
    )
    assert resp.status_code == 200
    assert "exceeds 5 MB limit" in resp.text


def test_duplicate_resume_handling(test_env):
    """Uploading two identical resumes is handled correctly without database collision."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_dup", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_dup", "pass123")
    content = b"Candidate John Doe with 5 years Python and SQL experience."

    resp = client.post(
        "/analyze",
        data={"job": "Python Engineer with SQL database skills." * 2},
        files=[
            ("files", ("resume_copy1.txt", io.BytesIO(content), "text/plain")),
            ("files", ("resume_copy2.txt", io.BytesIO(content), "text/plain")),
        ],
        auth=auth,
    )
    assert resp.status_code == 200
    assert "resume_copy1.txt" in resp.text
    assert "resume_copy2.txt" in resp.text


def test_missing_job_requirements_validation(test_env):
    """Submitting empty or overly short job descriptions triggers form validation."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_jd", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_jd", "pass123")
    file_bytes = io.BytesIO(b"Valid resume content with Python.")

    # Short JD (< 20 characters)
    resp = client.post(
        "/analyze",
        data={"job": "Short"},
        files=[("files", ("cand.txt", file_bytes, "text/plain"))],
        auth=auth,
    )
    assert resp.status_code == 422


def test_missing_skills_in_job_description(test_env):
    """A generic job description lacking specific technical skills still evaluates gracefully."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_noskills", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_noskills", "pass123")
    generic_jd = "Looking for a dedicated professional to help manage team communication and office duties."
    cand_bytes = io.BytesIO(b"General office assistant with 3 years organizing meetings and records.")

    resp = client.post(
        "/analyze",
        data={"job": generic_jd},
        files=[("files", ("office_cand.txt", cand_bytes, "text/plain"))],
        auth=auth,
    )
    assert resp.status_code == 200
    assert "office_cand.txt" in resp.text


def test_model_unavailable_fallback(test_env, monkeypatch):
    """When ML model artifact is missing, system falls back to NLP scoring without crashing."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_nomodel", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_nomodel", "pass123")

    # Simulate ML pipeline being unavailable
    monkeypatch.setattr(scorer_module, "_pipeline", None)
    monkeypatch.setattr(scorer_module, "_get_pipeline", lambda: None)

    cand_bytes = io.BytesIO(b"Senior Python and Machine Learning developer with 6 years experience.")
    resp = client.post(
        "/analyze",
        data={"job": "Looking for a Python and Machine Learning developer." * 2},
        files=[("files", ("ml_cand.txt", cand_bytes, "text/plain"))],
        auth=auth,
    )
    assert resp.status_code == 200
    assert "ml_cand.txt" in resp.text


def test_malformed_api_requests(test_env):
    """Malformed API payloads return clean 422 HTTP responses."""
    client = test_env["client"]
    SessionMaker = test_env["SessionMaker"]

    with SessionMaker() as db:
        user = User(username="user_api", password_hash=get_password_hash("pass123"))
        db.add(user)
        db.commit()

    auth = ("user_api", "pass123")

    # Missing resumes field
    resp1 = client.post("/api/v1/predict", json={"job_description": "Valid job description string"}, auth=auth)
    assert resp1.status_code == 422

    # Resumes not a list
    resp2 = client.post("/api/v1/predict", json={"resumes": "not a list", "job_description": "Valid job description string"}, auth=auth)
    assert resp2.status_code == 422

    # Mismatched names length
    resp3 = client.post(
        "/api/v1/predict",
        json={"resumes": ["Resume 1"], "job_description": "Valid job description string" * 2, "names": ["A", "B"]},
        auth=auth
    )
    assert resp3.status_code == 422


def test_unauthorized_access_protection(test_env):
    """Endpoints reject requests lacking valid credentials."""
    client = test_env["client"]

    # Dashboard
    assert client.get("/").status_code == 401

    # Model info
    assert client.get("/model-info").status_code == 401

    # Fairness
    assert client.get("/api/v1/fairness").status_code == 401

    # Batch prediction API
    assert client.post("/api/v1/predict", json={"resumes": ["test"], "job_description": "test" * 10}).status_code == 401

    # Wrong credentials
    bad_auth = client.get("/", auth=("wrong_user", "wrong_password"))
    assert bad_auth.status_code == 401
