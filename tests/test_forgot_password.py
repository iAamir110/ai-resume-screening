import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.db.session import engine, SessionLocal, init_db
from app.db.models import User
from app.core.security import get_password_hash, verify_password

def test_forgot_and_reset_password_flow():
    init_db(engine)
    db = SessionLocal()
    
    # Ensure test user exists
    test_username = "test_reset_user"
    test_email = "reset_user@test.local"
    user = db.query(User).filter_by(username=test_username).first()
    if not user:
        user = User(
            username=test_username,
            email=test_email,
            password_hash=get_password_hash("OldPassword123!"),
            email_verified=True,
        )
        db.add(user)
        db.commit()
    else:
        user.password_hash = get_password_hash("OldPassword123!")
        user.email = test_email
        user.email_verified = True
        db.commit()
    db.close()

    client = TestClient(app)

    # 1. GET /forgot-password page renders cleanly
    resp = client.get("/forgot-password")
    assert resp.status_code == 200
    assert "Forgot Password" in resp.text
    assert "Send Reset Code" in resp.text

    # 2. POST /forgot-password with non-existent user shows error
    resp = client.post("/forgot-password", data={"identifier": "nonexistent_person_xyz"})
    assert resp.status_code == 200
    assert "No account with that email or username was found" in resp.text

    # 3. POST /forgot-password with valid username redirects to /reset-password
    resp = client.post("/forgot-password", data={"identifier": test_username}, follow_redirects=False)
    assert resp.status_code == 303
    assert "/reset-password?email=reset_user@test.local&sent=1" in resp.headers["location"]

    # 4. Check that PIN was generated in the DB
    db = SessionLocal()
    updated_user = db.query(User).filter_by(username=test_username).first()
    pin = updated_user.verification_pin
    assert pin is not None
    assert len(pin) == 6
    db.close()

    # 5. GET /reset-password renders cleanly with email populated
    resp = client.get(f"/reset-password?email={test_email}&sent=1")
    assert resp.status_code == 200
    assert "Reset Password" in resp.text
    assert test_email in resp.text

    # 6. POST /reset-password with invalid PIN fails
    resp = client.post(
        "/reset-password",
        data={
            "email": test_email,
            "pin": "000000",
            "new_password": "NewStrongPassword456!",
            "confirm_password": "NewStrongPassword456!",
        }
    )
    assert resp.status_code == 200
    assert "Invalid reset code" in resp.text

    # 7. POST /reset-password with correct PIN succeeds and redirects to /login
    resp = client.post(
        "/reset-password",
        data={
            "email": test_email,
            "pin": pin,
            "new_password": "NewStrongPassword456!",
            "confirm_password": "NewStrongPassword456!",
        },
        follow_redirects=False
    )
    assert resp.status_code == 303
    assert "/login?message=" in resp.headers["location"]

    # 8. Verify user can now log in with the new password
    db = SessionLocal()
    final_user = db.query(User).filter_by(username=test_username).first()
    assert verify_password("NewStrongPassword456!", final_user.password_hash)
    assert final_user.verification_pin is None
    db.close()

    print("\n[SUCCESS] Forgot & reset password flow fully validated!")

if __name__ == "__main__":
    test_forgot_and_reset_password_flow()
