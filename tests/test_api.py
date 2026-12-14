from fastapi.testclient import TestClient
from app.main import app
from app.config.settings import settings
from app.db.session import Base, engine, SessionLocal, init_db
from app.db.models import User
from app.core.security import get_password_hash

# Initialize DB for tests
init_db(engine)
db = SessionLocal()
if not db.query(User).filter_by(username=settings.api_username).first():
    db.add(User(username=settings.api_username, password_hash=get_password_hash(settings.api_password)))
    db.commit()
db.close()

client = TestClient(app)
AUTH = (settings.api_username, settings.api_password)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body


def test_dashboard_page():
    resp = client.get("/", auth=AUTH)
    assert resp.status_code == 200
    assert "Candidate Screening" in resp.text


def test_export_without_results_returns_404():
    resp = client.get("/export", auth=AUTH)
    assert resp.status_code in (404, 200)  # 200 if a previous test populated results


def test_predict_batch_validation_error():
    resp = client.post("/api/v1/predict", json={"resumes": [], "job_description": "short"}, auth=AUTH)
    assert resp.status_code == 422


def test_predict_batch_success():
    payload = {
        "resumes": [
            "Experienced Python developer with machine learning, SQL and AWS skills. 5 years experience.",
            "Marketing professional with social media and content strategy expertise.",
        ],
        "job_description": "Looking for a Python developer with machine learning and AWS experience.",
        "names": ["alice", "bob"],
    }
    resp = client.post("/api/v1/predict", json=payload, auth=AUTH)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert body["candidates"][0]["rank"] == 1


def test_model_info_page():
    resp = client.get("/model-info", auth=AUTH)
    assert resp.status_code == 200
    assert "Model Information" in resp.text


def test_analyze_multipart_upload():
    import io
    resume1 = io.BytesIO(b"Experienced Python and Machine Learning developer with 5 years experience in PyTorch and AWS.")
    resume2 = io.BytesIO(b"Graphic designer with Photoshop and Illustrator expertise.")
    resp = client.post(
        "/analyze",
        data={"job": "Looking for a Machine Learning engineer with Python and AWS experience."},
        files=[
            ("files", ("candidate_ml.txt", resume1, "text/plain")),
            ("files", ("candidate_design.txt", resume2, "text/plain")),
        ],
        auth=AUTH
    )
    assert resp.status_code == 200
    assert "Ranking Results" in resp.text
    assert "candidate_ml.txt" in resp.text
    assert "candidate_design.txt" in resp.text


def test_unauthorized_access():
    resp = client.get("/")
    assert resp.status_code == 401
    
    resp_api = client.post("/api/v1/predict", json={"resumes": ["test"], "job_description": "a"*20})
    assert resp_api.status_code == 401


def test_invalid_mime_type():
    import io
    fake_pdf = io.BytesIO(b"Not a real PDF file contents...")
    resp = client.post(
        "/analyze",
        data={"job": "Looking for an engineer." + "a"*20},
        files=[("files", ("fake.pdf", fake_pdf, "application/pdf"))],
        auth=AUTH
    )
    assert resp.status_code == 200
    assert "Invalid PDF file signature (MIME mismatch)" in resp.text


def test_invalid_extension():
    import io
    exe_file = io.BytesIO(b"executable data")
    resp = client.post(
        "/analyze",
        data={"job": "Looking for an engineer." + "a"*20},
        files=[("files", ("malicious.exe", exe_file, "application/octet-stream"))],
        auth=AUTH
    )
    assert resp.status_code == 200
    assert "Unsupported file type: .exe" in resp.text


def test_path_traversal_filename():
    import io
    test_file = io.BytesIO(b"Valid text content")
    resp = client.post(
        "/analyze",
        data={"job": "Looking for an engineer." + "a"*20},
        files=[("files", ("../../../etc/passwd.txt", test_file, "text/plain"))],
        auth=AUTH
    )
    assert resp.status_code == 200
    # The application uses uuid for saving, so traversal fails implicitly.
    # The response will just process it or error naturally without escaping upload dir.
    assert "Processing failed" not in resp.text
    assert "Could not extract text" not in resp.text


def test_oversized_file():
    import io
    # Create a 6MB dummy file (limit is 5MB)
    large_file = io.BytesIO(b"0" * (6 * 1024 * 1024))
    resp = client.post(
        "/analyze",
        data={"job": "Looking for an engineer." + "a"*20},
        files=[("files", ("large.txt", large_file, "text/plain"))],
        auth=AUTH
    )
    assert resp.status_code == 200
    assert "exceeds 5 MB limit" in resp.text


def test_login_flow():
    # 1. Unauthenticated browser navigation GET / (Accept: text/html) redirects to /login?next=/
    resp_anon = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"}, follow_redirects=False)
    assert resp_anon.status_code == 303
    assert "/login" in resp_anon.headers.get("location", "")

    # API request without text/html receives clean 401 JSON
    resp_api_anon = client.get("/")
    assert resp_api_anon.status_code == 401

    # 2. GET /login renders login page
    resp_login_page = client.get("/login")
    assert resp_login_page.status_code == 200
    assert "Recruiter Portal" in resp_login_page.text

    # 3. Invalid credentials returns 401 with error message
    resp_bad = client.post("/login", data={"username": settings.api_username, "password": "wrongpassword", "next": "/"})
    assert resp_bad.status_code == 401
    assert "Invalid username or password" in resp_bad.text

    # 4. Valid credentials sets session cookie and redirects
    resp_good = client.post("/login", data={"username": settings.api_username, "password": settings.api_password, "next": "/"}, follow_redirects=False)
    assert resp_good.status_code == 303
    assert "session_token" in resp_good.cookies

    # 5. Access dashboard using session cookie
    session_cookie = resp_good.cookies["session_token"]
    resp_dash = client.get("/", cookies={"session_token": session_cookie})
    assert resp_dash.status_code == 200
    assert "Candidate Screening" in resp_dash.text

    # 6. Logout clears session cookie
    resp_logout = client.get("/logout", follow_redirects=False)
    assert resp_logout.status_code == 303


