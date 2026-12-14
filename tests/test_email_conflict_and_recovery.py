import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.db.session import engine, SessionLocal, init_db
from app.db.models import User
from app.core.security import get_password_hash, verify_password

def test_user_email_recovery_and_signup_resilience():
    init_db(engine)
    client = TestClient(app)

    db = SessionLocal()
    # Ensure our target user laghariamir09@gmail.com exists and is verified
    target_email = "laghariamir09@gmail.com"
    user = db.query(User).filter(User.email == target_email).first()
    assert user is not None, "Target user should exist after init_db auto-healing"
    assert user.email_verified == True
    db.close()

    # 1. Test Forget Password with exact email: laghariamir09@gmail.com
    resp = client.post("/forgot-password", data={"identifier": target_email}, follow_redirects=False)
    assert resp.status_code == 303
    assert f"/reset-password?email={target_email}&sent=1" in resp.headers["location"]

    # 2. Test Forget Password with mixed-case email: LaghariAmir09@GMAIL.COM
    resp_upper = client.post("/forgot-password", data={"identifier": "LaghariAmir09@GMAIL.COM"}, follow_redirects=False)
    assert resp_upper.status_code == 303
    assert f"/reset-password?email={target_email}&sent=1" in resp_upper.headers["location"]

    # 3. Test Signup with an email that is ALREADY registered & verified:
    # It should not say ambiguous messages, but clearly say it's registered and point to sign in or forgot password
    resp_signup = client.post(
        "/signup",
        data={
            "username": "new_amir_user",
            "email": target_email,
            "password": "Password123!",
            "confirm_password": "Password123!",
        }
    )
    assert resp_signup.status_code == 200
    assert "already registered and verified" in resp_signup.text

    # 4. Test Unverified User Re-registration:
    # If a user registered previously with an email, but NEVER verified:
    unverified_email = "pending_verify@example.com"
    db = SessionLocal()
    db.query(User).filter((User.username.like("pending_tester%")) | (User.email == unverified_email)).delete()
    db.commit()
    unverified_user = User(
        username="pending_tester",
        email=unverified_email,
        password_hash=get_password_hash("OldPending123!"),
        email_verified=False,
    )
    db.add(unverified_user)
    db.commit()
    db.close()

    # Trying to sign up again with that same unverified email must NOT be deadlocked!
    # It should refresh registration and take them directly to verify-pin
    resp_re_signup = client.post(
        "/signup",
        data={
            "username": "pending_tester_updated",
            "email": unverified_email,
            "password": "NewPendingPassword123!",
            "confirm_password": "NewPendingPassword123!",
        }
    )
    assert resp_re_signup.status_code == 200
    assert "Verify Email" in resp_re_signup.text or "verification code has been sent" in resp_re_signup.text

    # 5. Reset password with PIN works end-to-end
    db = SessionLocal()
    u = db.query(User).filter(User.email == target_email).first()
    pin = u.verification_pin
    assert pin is not None
    db.close()

    new_pw = "NewSecurePassword789!"
    resp_reset = client.post(
        "/reset-password",
        data={
            "email": target_email,
            "pin": pin,
            "new_password": new_pw,
            "confirm_password": new_pw,
        },
        follow_redirects=False
    )
    assert resp_reset.status_code == 303
    assert "/login?message=" in resp_reset.headers["location"]

    # 6. Verify user can log in with EMAIL instead of username
    resp_login_email = client.post(
        "/login",
        data={
            "username": target_email,  # Typing email into username field
            "password": new_pw,
        },
        follow_redirects=False
    )
    assert resp_login_email.status_code == 303
    assert "session_token" in resp_login_email.headers["set-cookie"]

    print("\n[SUCCESS] User recovery, conflict resolution, and email login tested successfully!")

if __name__ == "__main__":
    test_user_email_recovery_and_signup_resilience()
