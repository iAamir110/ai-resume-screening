"""
Comprehensive tests for PROMPT #7: Database & Persistent HR Workflow.

Covers:
1. Database initialization and schema models (User, Job, Candidate, Resume, ScreeningSession, ScreeningResult).
2. Real end-to-end pipeline persistence (resume upload -> anonymization -> ML scoring -> ranking -> explanation -> DB).
3. Application restart simulation: completely disposing connection/engine, reconnecting, and retrieving identical data.
4. Server-side Cross-User Access Control (User A cannot access User B's screening sessions, results, or exports).
5. Auditability: Model version from model_card.json and timestamps persisted correctly.
"""
from __future__ import annotations

import io
import os
import tempfile
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient

from app.main import app
from app.db.session import Base, get_db, init_db
from app.db.models import User, Job, Candidate, Resume, ScreeningSession, ScreeningResult
from app.core.security import get_password_hash, verify_password
from app.api.routes import get_model_version


@pytest.fixture
def isolated_db_path(tmp_path):
    """Fixture providing a distinct SQLite database file in a temporary folder."""
    db_file = tmp_path / "test_hr_persistent.db"
    return str(db_file)


def test_password_hashing_and_verification():
    """Verify bcrypt password hashing and verification."""
    password = "SuperSecureHrPassword123!"
    pw_hash = get_password_hash(password)
    assert pw_hash != password
    assert verify_password(password, pw_hash) is True
    assert verify_password("WrongPassword!", pw_hash) is False
    assert verify_password("", pw_hash) is False


def test_database_initialization_and_models(isolated_db_path):
    """Verify that all Prompt #7 database tables and required columns initialize cleanly."""
    engine = create_engine(f"sqlite:///{isolated_db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    # Create user
    user = User(username="hr_director", password_hash=get_password_hash("pass123"))
    session.add(user)
    session.commit()
    assert user.id is not None

    # Create job with requirements
    job = Job(
        user_id=user.id,
        title="Senior Python ML Engineer",
        description="Looking for an engineer with 4+ years of Python, Machine Learning, and AWS.",
        required_skills="Python, Machine Learning, AWS",
        experience_required="4+ years",
        status="active"
    )
    session.add(job)
    session.commit()
    assert job.id is not None
    assert job.owner.username == "hr_director"

    # Create candidate (separate identity from anonymized resume)
    candidate = Candidate(
        internal_id="CAND-TEST-9999",
        name="Jane Doe",
        email="jane.doe@example.com",
        phone="+1-555-0199"
    )
    session.add(candidate)
    session.commit()
    assert candidate.id is not None

    # Create resume
    resume = Resume(
        candidate_id=candidate.id,
        safe_filename="safe_guid_resume.pdf",
        parsed_text="[CANDIDATE_NAME] Senior engineer with Python and ML experience...",
        status="processed"
    )
    session.add(resume)
    session.commit()
    assert resume.id is not None

    # Create screening session
    current_model_version = get_model_version()
    screen_session = ScreeningSession(
        job_id=job.id,
        user_id=user.id,
        model_version=current_model_version,
        status="completed"
    )
    session.add(screen_session)
    session.commit()

    # Create screening result with explanations
    explanation_data = {
        "summary_explanation": "Ranked #1 with strong ML experience.",
        "top_positive_features": ["skills_count", "years_experience"],
        "rank": 1,
        "status": "Shortlisted"
    }
    result = ScreeningResult(
        session_id=screen_session.id,
        candidate_id=candidate.id,
        resume_id=resume.id,
        score=92.5,
        rank=1,
        explanation=explanation_data,
        semantic_sim=0.88,
        keyword_ratio=0.75,
        length_ratio=0.90,
        ml_hire_probability=0.94,
        model_version=current_model_version
    )
    session.add(result)
    session.commit()

    # Verify relationships
    assert len(screen_session.results) == 1
    assert screen_session.results[0].candidate.internal_id == "CAND-TEST-9999"
    assert screen_session.results[0].score == 92.5
    assert screen_session.results[0].explanation["rank"] == 1

    session.close()
    engine.dispose()


def test_cross_user_isolation(isolated_db_path):
    """
    Test server-side access control:
    User A cannot view User B's screening sessions, results, or export data.
    """
    engine = create_engine(f"sqlite:///{isolated_db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSession = sessionmaker(bind=engine)

    # Seed User A and User B
    db = TestingSession()
    user_a = User(username="user_a", password_hash=get_password_hash("password_a"))
    user_b = User(username="user_b", password_hash=get_password_hash("password_b"))
    db.add_all([user_a, user_b])
    db.commit()

    # User A creates a job and a screening session with a candidate result
    job_a = Job(user_id=user_a.id, title="User A Job", description="Confidential User A JD with Python and ML.")
    db.add(job_a)
    db.commit()

    cand_a = Candidate(internal_id="CAND-USERA-01", name="Alice UserA")
    db.add(cand_a)
    db.commit()

    res_a = Resume(candidate_id=cand_a.id, safe_filename="a_resume.txt", parsed_text="User A resume")
    db.add(res_a)
    db.commit()

    session_a = ScreeningSession(job_id=job_a.id, user_id=user_a.id, model_version="test:v1")
    db.add(session_a)
    db.commit()

    result_a = ScreeningResult(
        session_id=session_a.id,
        candidate_id=cand_a.id,
        resume_id=res_a.id,
        score=85.0,
        rank=1,
        explanation={"notes": "User A confidential explanation"},
        model_version="test:v1"
    )
    db.add(result_a)
    db.commit()

    session_a_id = session_a.id
    db.close()

    # Override get_db dependency in FastAPI app
    def override_get_db():
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    try:
        # 1. User A accesses their own screening session -> 200 OK
        resp_a = client.get(f"/sessions/{session_a_id}", auth=("user_a", "password_a"))
        assert resp_a.status_code == 200
        assert "Alice UserA" in resp_a.text or "CAND-USERA-01" in resp_a.text

        # 2. User B attempts to access User A's screening session -> 404 NOT FOUND (Cross-user isolation)
        resp_b = client.get(f"/sessions/{session_a_id}", auth=("user_b", "password_b"))
        assert resp_b.status_code == 404
        assert "Session not found" in resp_b.text

        # 3. User B attempts to export User A's session results -> 404 NOT FOUND
        resp_b_export = client.get(f"/export?session_id={session_a_id}", auth=("user_b", "password_b"))
        assert resp_b_export.status_code == 404

        # 4. User A exports their own session results -> 200 OK
        resp_a_export = client.get(f"/export?session_id={session_a_id}&fmt=json", auth=("user_a", "password_a"))
        assert resp_a_export.status_code == 200
        data = resp_a_export.json()
        assert len(data) == 1
        assert data[0]["candidate_id"] == "CAND-USERA-01"

        # 5. Unauthenticated request -> 401 UNAUTHORIZED
        resp_anon = client.get(f"/sessions/{session_a_id}")
        assert resp_anon.status_code == 401

    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_end_to_end_restart_persistence(isolated_db_path):
    """
    Mandatory Real Persistence Test (Steps A to J):
    Step A: Start application with database.
    Step B: Create/login as test HR user via real authentication.
    Step C: Create a real test job.
    Step D: Process actual test resume through existing parsing pipeline.
    Step E: Run existing anonymization + ML scoring + ranking + explanation.
    Step F: Save job, candidate, resume, screening session, result, score, rank, explanation, model version.
    Step G: Stop application completely (dispose engine and close DB connections).
    Step H: Restart application (reopen SQLite DB with new engine and session).
    Step I: Retrieve the exact screening session from the database.
    Step J: Verify score, rank, explanation, candidate, resume, model version, timestamp are intact.
    """
    # ── STEP A & B: Initialize DB and create HR user ──
    engine_1 = create_engine(f"sqlite:///{isolated_db_path}", connect_args={"check_same_thread": False})
    init_db(engine_1)
    SessionMaker1 = sessionmaker(bind=engine_1)

    db_1 = SessionMaker1()
    test_hr_user = User(username="test_hr_recruiter", password_hash=get_password_hash("RecruiterPass2026!"))
    db_1.add(test_hr_user)
    db_1.commit()
    user_id = test_hr_user.id
    db_1.close()

    def override_get_db_1():
        s = SessionMaker1()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_get_db_1
    client_1 = TestClient(app)

    # ── STEP C, D, E, F: Run full real pipeline via /analyze ──
    job_desc = (
        "Seeking a Senior Machine Learning Engineer with 5+ years experience in Python, "
        "PyTorch, SQL, and AWS cloud deployment. Responsible for NLP pipelines and model serving."
    )
    resume_content = (
        "Alex Morgan\n"
        "Senior ML Specialist\n"
        "Email: alex.morgan@testdomain.org | Phone: (555) 012-3456\n"
        "Experience: 6 years developing Machine Learning models with Python, PyTorch, SQL, and AWS.\n"
        "Education: Master of Science in Computer Science.\n"
        "Projects: Built 4 end-to-end NLP and recommendation microservices."
    )
    resume_file = io.BytesIO(resume_content.encode("utf-8"))

    analyze_resp = client_1.post(
        "/analyze",
        data={"job": job_desc},
        files=[("files", ("alex_morgan_resume.txt", resume_file, "text/plain"))],
        auth=("test_hr_recruiter", "RecruiterPass2026!")
    )
    assert analyze_resp.status_code == 200
    assert "Ranking Results" in analyze_resp.text

    # Locate the saved session ID from the DB
    check_db = SessionMaker1()
    saved_session = check_db.query(ScreeningSession).filter_by(user_id=user_id).first()
    assert saved_session is not None
    session_id = saved_session.id
    saved_result = saved_session.results[0]

    # Capture initial saved values before shutdown
    initial_score = saved_result.score
    initial_rank = saved_result.rank
    initial_explanation = saved_result.explanation
    initial_candidate_internal_id = saved_result.candidate.internal_id
    initial_model_version = saved_result.model_version
    initial_timestamp = saved_session.created_at
    initial_resume_text = saved_result.resume.parsed_text

    assert initial_score > 0
    assert initial_rank == 1
    assert initial_candidate_internal_id.startswith("CAND-")
    assert initial_model_version is not None
    assert initial_explanation is not None

    check_db.close()

    # ── STEP G: STOP APPLICATION COMPLETELY ──
    app.dependency_overrides.clear()
    engine_1.dispose()
    del client_1
    del engine_1

    # ── STEP H: RESTART APPLICATION (Connect to same SQLite database file) ──
    engine_2 = create_engine(f"sqlite:///{isolated_db_path}", connect_args={"check_same_thread": False})
    SessionMaker2 = sessionmaker(bind=engine_2)

    def override_get_db_2():
        s = SessionMaker2()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_get_db_2
    client_2 = TestClient(app)

    # ── STEP I: Retrieve the same screening session from the database ──
    retrieve_resp = client_2.get(f"/sessions/{session_id}", auth=("test_hr_recruiter", "RecruiterPass2026!"))
    assert retrieve_resp.status_code == 200
    assert "Ranking Results" in retrieve_resp.text

    # Direct DB inspection after restart
    db_2 = SessionMaker2()
    reloaded_session = db_2.query(ScreeningSession).filter_by(id=session_id).first()
    assert reloaded_session is not None
    assert len(reloaded_session.results) == 1
    reloaded_result = reloaded_session.results[0]

    # ── STEP J: VERIFY ALL SAVED VALUES ARE UNALTERED ──
    assert reloaded_result.score == initial_score
    assert reloaded_result.rank == initial_rank
    assert reloaded_result.explanation == initial_explanation
    assert reloaded_result.candidate.internal_id == initial_candidate_internal_id
    assert reloaded_result.resume.parsed_text == initial_resume_text
    assert reloaded_result.model_version == initial_model_version
    assert reloaded_session.created_at == initial_timestamp

    db_2.close()
    app.dependency_overrides.clear()
    engine_2.dispose()
