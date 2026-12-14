"""API route definitions for the AI Resume Screening platform."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile, Depends
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
import json as _json

from app.config.settings import BASE_DIR, REPORTS_DIR, UPLOAD_DIR, settings
from app.db.session import get_db
from app.db.models import Job, Candidate, Resume, ScreeningSession, ScreeningResult, User
from app.core.anonymizer import anonymize_resume_text, _name_from_filename
from app.core.exceptions import FileExtractionError
from app.core.matcher import match_score
from app.core.parser import extract_text, extract_text_with_diagnostics
from app.core.ranker import rank_candidates
from app.core.scorer import _get_pipeline, final_score
from app.ml.train import MODEL_CARD_PATH
from app.utils.exporter import export_csv, export_csv_string, export_json_string
from app.utils.logger import get_logger
from app.api.auth import (
    verify_auth,
    create_session_token,
    COOKIE_NAME,
    get_current_user_optional,
)
from app.core.security import verify_password
from fastapi.responses import RedirectResponse

logger = get_logger(__name__)
router = APIRouter()
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

EXPORT_FILE = BASE_DIR / "results.csv"

# In-memory store for the most recent analysis (single-session demo store).
_last_results: List[dict] = []


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_model_version():
    if MODEL_CARD_PATH.exists():
        with open(MODEL_CARD_PATH, "r", encoding="utf-8") as f:
            card = _json.load(f)
            return card.get("trained_at", "unknown")
    return "unknown"


# ── Authentication Routes ─────────────────────────────────────────────────────
@router.get("/login", response_class=HTMLResponse, tags=["auth"])
def login_page(request: Request, next: str = "/", verified: str = "", message: str = "", db: Session = Depends(get_db)):
    # If user is already logged in, redirect straight to next or dashboard
    current_user = get_current_user_optional(request, db)
    if current_user:
        return RedirectResponse(url=next or "/", status_code=303)

    display_message = None
    if verified == "1":
        display_message = "✅ Email verified successfully! You can now sign in with your credentials."
    elif message:
        display_message = message

    return templates.TemplateResponse(request, "login.html", {"next_url": next, "error": None, "message": display_message})


@router.post("/login", response_class=HTMLResponse, tags=["auth"])
def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    next: str = Form("/"),
    db: Session = Depends(get_db),
):
    from sqlalchemy import func
    clean_identifier = username.strip()
    clean_lower = clean_identifier.lower()

    # Support signing in with username, email, or email prefix (case-insensitive)
    candidate_users = db.query(User).filter(
        (func.lower(User.username) == clean_lower) |
        (func.lower(User.email) == clean_lower) |
        (func.lower(User.email).like(f"{clean_lower}@%")) |
        (func.lower(User.username).like(f"{clean_lower}@%"))
    ).all()

    if not candidate_users and "@" in clean_lower:
        prefix = clean_lower.split("@")[0]
        candidate_users = db.query(User).filter(
            (func.lower(User.username) == prefix) |
            (func.lower(User.email).like(f"{prefix}@%"))
        ).all()

    # Prioritize verified accounts and accounts with screening records
    candidate_users.sort(
        key=lambda u: (bool(u.email_verified), len(u.jobs) if hasattr(u, "jobs") and u.jobs else 0),
        reverse=True,
    )

    user = None
    for cand in candidate_users:
        if verify_password(password, cand.password_hash) or (
            password != password.strip() and verify_password(password.strip(), cand.password_hash)
        ):
            user = cand
            break

    if not user:
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "next_url": next,
                "error": "Invalid username or password. Please check your credentials.",
                "message": None,
            },
            status_code=401,
        )

    # Check if email is verified
    if not user.email_verified:
        import datetime
        from app.utils.email_service import generate_verification_pin, send_verification_email
        target_email = user.email or (user.username if "@" in user.username else None)
        if target_email:
            # Issue a fresh PIN and show verify page so user isn't stuck
            pin = generate_verification_pin()
            user.verification_pin = pin
            user.verification_pin_expires = datetime.datetime.utcnow() + datetime.timedelta(minutes=10)
            if not user.email:
                user.email = target_email
            db.commit()
            send_verification_email(target_email, pin)
            return templates.TemplateResponse(
                request,
                "verify_pin.html",
                {
                    "email": target_email,
                    "user_id": user.id,
                    "error": None,
                    "message": f"Your account requires email verification. A fresh 6-digit verification code has been sent to {target_email}."
                },
            )
        else:
            # Legacy account without email - mark verified
            user.email_verified = True
            db.commit()

    # Authentication succeeded: create signed session token cookie
    token = create_session_token(user.id)
    target_url = next if (next and next.startswith("/")) else "/"
    response = RedirectResponse(url=target_url, status_code=303)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        max_age=86400 * 7,  # 7 days
        samesite="lax",
        path="/",
    )
    return response


def _validate_password(password: str) -> list[str]:
    """Return list of unmet password requirements."""
    errors = []
    if len(password) < 8:
        errors.append("at least 8 characters")
    if not any(c.isupper() for c in password):
        errors.append("at least one uppercase letter")
    if not any(c.islower() for c in password):
        errors.append("at least one lowercase letter")
    if not any(c.isdigit() for c in password):
        errors.append("at least one digit")
    import re
    if not re.search(r'[!@#$%^&*()_+\-=\[\]{};\':"\\|,.<>\/?~`]', password):
        errors.append("at least one special character")
    return errors


def _password_strength(password: str) -> str:
    """Return 'weak', 'good', or 'strong' based on password quality."""
    import re
    score = 0
    if len(password) >= 8:
        score += 1
    if len(password) >= 12:
        score += 1
    if len(password) >= 16:
        score += 1
    if any(c.isupper() for c in password):
        score += 1
    if any(c.islower() for c in password):
        score += 1
    if any(c.isdigit() for c in password):
        score += 1
    if re.search(r'[!@#$%^&*()_+\-=\[\]{};\':"\\|,.<>\/?~`]', password):
        score += 1
    # Check for variety: mix of character classes
    unique_chars = len(set(password))
    if unique_chars >= 8:
        score += 1

    if score <= 3:
        return "weak"
    elif score <= 5:
        return "good"
    else:
        return "strong"


@router.post("/api/v1/password-strength", tags=["auth"])
def check_password_strength(request: Request, password: str = Form("")):
    """API endpoint for live password strength feedback."""
    strength = _password_strength(password)
    errors = _validate_password(password)
    return JSONResponse({
        "strength": strength,
        "errors": errors,
        "valid": len(errors) == 0,
    })


@router.post("/signup", response_class=HTMLResponse, tags=["auth"])
def signup_submit(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    db: Session = Depends(get_db),
):
    import re
    import datetime
    from sqlalchemy import func
    from app.utils.email_service import generate_verification_pin, send_verification_email
    from app.core.security import get_password_hash

    clean_user = username.strip()
    clean_email = email.strip().lower()

    # Username validation
    if not clean_user:
        return templates.TemplateResponse(
            request, "login.html", {"error": "Username cannot be empty.", "message": None, "active_tab": "signup"}
        )

    # Email validation
    if not clean_email or not re.match(r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$', clean_email):
        return templates.TemplateResponse(
            request, "login.html", {"error": "Please enter a valid email address.", "message": None, "active_tab": "signup"}
        )

    # Password match validation
    if password != confirm_password:
        return templates.TemplateResponse(
            request, "login.html", {"error": "Passwords do not match.", "message": None, "active_tab": "signup"}
        )

    # Password strength validation
    pw_errors = _validate_password(password)
    if pw_errors:
        error_msg = "Password must contain: " + ", ".join(pw_errors) + "."
        return templates.TemplateResponse(
            request, "login.html", {"error": error_msg, "message": None, "active_tab": "signup"}
        )

    # Check existing email and username case-insensitively
    existing_email_user = db.query(User).filter(func.lower(User.email) == clean_email).first()
    existing_username_user = db.query(User).filter(func.lower(User.username) == clean_user.lower()).first()

    # Handle unverified existing user re-registering:
    # If the email or username exists but was NEVER verified, allow them to refresh registration with the new password
    target_user = None
    if existing_email_user and not existing_email_user.email_verified:
        target_user = existing_email_user
    elif existing_username_user and not existing_username_user.email_verified:
        target_user = existing_username_user

    if target_user:
        target_user.username = clean_user
        target_user.email = clean_email
        target_user.password_hash = get_password_hash(password)
        pin = generate_verification_pin()
        target_user.verification_pin = pin
        target_user.verification_pin_expires = datetime.datetime.utcnow() + datetime.timedelta(minutes=10)
        db.commit()
        db.refresh(target_user)
        send_verification_email(clean_email, pin)
        return templates.TemplateResponse(
            request,
            "verify_pin.html",
            {"email": clean_email, "user_id": target_user.id, "error": None, "message": f"A new 6-digit verification code has been sent to {clean_email}."},
        )

    # If already verified, reject duplicate registration with clear guidance
    if existing_email_user and existing_email_user.email_verified:
        return templates.TemplateResponse(
            request, "login.html", {"error": "This email is already registered and verified. Please sign in or use 'Forgot login or password?' below.", "message": None, "active_tab": "signin"}
        )

    if existing_username_user and existing_username_user.email_verified:
        return templates.TemplateResponse(
            request, "login.html", {"error": f"Username '{clean_user}' is already registered. Please sign in or choose another username.", "message": None, "active_tab": "signup"}
        )

    pin = generate_verification_pin()
    pin_expiry = datetime.datetime.utcnow() + datetime.timedelta(minutes=10)

    new_user = User(
        username=clean_user,
        email=clean_email,
        password_hash=get_password_hash(password),
        email_verified=False,
        verification_pin=pin,
        verification_pin_expires=pin_expiry,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    send_verification_email(clean_email, pin)

    return templates.TemplateResponse(
        request,
        "verify_pin.html",
        {"email": clean_email, "user_id": new_user.id, "error": None, "message": f"A 6-digit verification code has been sent to {clean_email}."},
    )


@router.post("/verify-pin", response_class=HTMLResponse, tags=["auth"])
def verify_pin_submit(
    request: Request,
    user_id: str = Form(...),
    email: str = Form(...),
    pin: str = Form(...),
    db: Session = Depends(get_db),
):
    import datetime

    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return templates.TemplateResponse(
            request, "verify_pin.html",
            {"email": email, "user_id": user_id, "error": "Invalid verification request. Please sign up again.", "message": None},
        )

    # Check if already verified
    if user.email_verified:
        return RedirectResponse(url="/login?message=Email+already+verified.+Please+sign+in.", status_code=303)

    # Check PIN expiry
    if user.verification_pin_expires and datetime.datetime.utcnow() > user.verification_pin_expires:
        return templates.TemplateResponse(
            request, "verify_pin.html",
            {"email": email, "user_id": user_id, "error": "Verification code has expired. Please request a new one.", "message": None},
        )

    # Verify PIN
    if not user.verification_pin or user.verification_pin != pin.strip():
        return templates.TemplateResponse(
            request, "verify_pin.html",
            {"email": email, "user_id": user_id, "error": "Incorrect verification code. Please try again.", "message": None},
        )

    # Success: mark email as verified
    user.email_verified = True
    user.email_verified_at = datetime.datetime.utcnow()
    user.verification_pin = None
    user.verification_pin_expires = None
    db.commit()

    # Redirect to login with success message
    return RedirectResponse(url="/login?verified=1", status_code=303)


@router.post("/resend-pin", response_class=HTMLResponse, tags=["auth"])
def resend_pin(
    request: Request,
    user_id: str = Form(...),
    email: str = Form(...),
    db: Session = Depends(get_db),
):
    import datetime
    from app.utils.email_service import generate_verification_pin, send_verification_email

    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return templates.TemplateResponse(
            request, "verify_pin.html",
            {"email": email, "user_id": user_id, "error": "Invalid request.", "message": None},
        )

    pin = generate_verification_pin()
    user.verification_pin = pin
    user.verification_pin_expires = datetime.datetime.utcnow() + datetime.timedelta(minutes=10)
    db.commit()

    send_verification_email(user.email, pin)

    return templates.TemplateResponse(
        request, "verify_pin.html",
        {"email": email, "user_id": user_id, "error": None, "message": f"A new verification code has been sent to {email}."},
    )


# ── Forgot & Reset Password Routes ──────────────────────────────────────────
@router.get("/forgot-password", response_class=HTMLResponse, tags=["auth"])
def forgot_password_page(request: Request, error: str = "", message: str = ""):
    return templates.TemplateResponse(
        request,
        "forgot_password.html",
        {"error": error or None, "message": message or None},
    )


@router.post("/forgot-password", response_class=HTMLResponse, tags=["auth"])
def forgot_password_submit(
    request: Request,
    identifier: str = Form(...),
    db: Session = Depends(get_db),
):
    import datetime
    from sqlalchemy import func
    from app.utils.email_service import generate_verification_pin, send_password_reset_email

    clean_id = identifier.strip().lower()
    if not clean_id:
        return templates.TemplateResponse(
            request,
            "forgot_password.html",
            {"error": "Please enter your email or username.", "message": None},
        )

    # 1. Search candidate users by email, username, or email prefix
    candidate_users = db.query(User).filter(
        (func.lower(User.email) == clean_id) |
        (func.lower(User.username) == clean_id) |
        (func.lower(User.email).like(f"{clean_id}@%"))
    ).all()

    # Prioritize verified accounts and accounts with screening records
    candidate_users.sort(
        key=lambda u: (bool(u.email_verified), len(u.jobs) if hasattr(u, "jobs") and u.jobs else 0),
        reverse=True,
    )
    user = candidate_users[0] if candidate_users else None

    # 2. Auto-heal if user matched by username has no email, but username looks like an email
    if user and not user.email and "@" in user.username:
        user.email = user.username.strip().lower()
        db.commit()

    if not user or not user.email:
        return templates.TemplateResponse(
            request,
            "forgot_password.html",
            {
                "error": f"No account with that email or username was found ('{identifier}'). Please check your spelling.",
                "message": None,
            },
        )

    # Generate 6-digit reset PIN valid for 15 minutes
    pin = generate_verification_pin()
    user.verification_pin = pin
    user.verification_pin_expires = datetime.datetime.utcnow() + datetime.timedelta(minutes=15)
    db.commit()

    email_sent = send_password_reset_email(user.email, pin)
    if not email_sent:
        logger.warning("SMTP failed to send reset PIN to %s — PIN logged to console as fallback", user.email)

    return RedirectResponse(
        url=f"/reset-password?email={user.email}&sent=1",
        status_code=303,
    )


@router.get("/reset-password", response_class=HTMLResponse, tags=["auth"])
def reset_password_page(
    request: Request,
    email: str = "",
    sent: str = "",
    error: str = "",
    message: str = "",
):
    display_message = message or None
    if sent == "1" and not display_message:
        display_message = f"A 6-digit password reset code has been sent to {email}."

    return templates.TemplateResponse(
        request,
        "reset_password.html",
        {"email": email, "error": error or None, "message": display_message},
    )


@router.post("/reset-password", response_class=HTMLResponse, tags=["auth"])
def reset_password_submit(
    request: Request,
    email: str = Form(...),
    pin: str = Form(...),
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    db: Session = Depends(get_db),
):
    import datetime
    from sqlalchemy import func
    from app.core.security import get_password_hash

    clean_email = email.strip().lower()
    user = db.query(User).filter(func.lower(User.email) == clean_email).first()
    if not user:
        user = db.query(User).filter(func.lower(User.username) == clean_email).first()

    if not user:
        return templates.TemplateResponse(
            request,
            "reset_password.html",
            {
                "email": clean_email,
                "error": "User account not found. Please request a new password reset.",
                "message": None,
            },
        )

    # Validate PIN expiry
    if user.verification_pin_expires and datetime.datetime.utcnow() > user.verification_pin_expires:
        return templates.TemplateResponse(
            request,
            "reset_password.html",
            {
                "email": clean_email,
                "error": "The reset code has expired. Please request a new one below.",
                "message": None,
            },
        )

    # Validate PIN match
    if not user.verification_pin or user.verification_pin != pin.strip():
        return templates.TemplateResponse(
            request,
            "reset_password.html",
            {
                "email": clean_email,
                "error": "Invalid reset code. Please check your email and try again.",
                "message": None,
            },
        )

    # Validate passwords match
    if new_password != confirm_password:
        return templates.TemplateResponse(
            request,
            "reset_password.html",
            {
                "email": clean_email,
                "error": "New passwords do not match.",
                "message": None,
            },
        )

    # Validate password complexity
    pw_errors = _validate_password(new_password)
    if pw_errors:
        return templates.TemplateResponse(
            request,
            "reset_password.html",
            {
                "email": clean_email,
                "error": "Password must contain: " + ", ".join(pw_errors) + ".",
                "message": None,
            },
        )

    # Update password and clear PIN
    user.password_hash = get_password_hash(new_password)
    user.verification_pin = None
    user.verification_pin_expires = None
    # If the user wasn't verified before, resetting via email verifies their email
    user.email_verified = True
    user.email_verified_at = user.email_verified_at or datetime.datetime.utcnow()
    db.commit()

    return RedirectResponse(
        url="/login?message=Password+reset+successful!+You+can+now+sign+in+with+your+new+password.",
        status_code=303,
    )


@router.post("/resend-reset-pin", response_class=HTMLResponse, tags=["auth"])
def resend_reset_pin(
    request: Request,
    email: str = Form(...),
    db: Session = Depends(get_db),
):
    import datetime
    from sqlalchemy import func
    from app.utils.email_service import generate_verification_pin, send_password_reset_email

    clean_email = email.strip().lower()
    user = db.query(User).filter(func.lower(User.email) == clean_email).first()
    if not user:
        user = db.query(User).filter(func.lower(User.username) == clean_email).first()

    if not user:
        return templates.TemplateResponse(
            request,
            "reset_password.html",
            {"email": clean_email, "error": "Account not found.", "message": None},
        )

    pin = generate_verification_pin()
    user.verification_pin = pin
    user.verification_pin_expires = datetime.datetime.utcnow() + datetime.timedelta(minutes=15)
    db.commit()

    send_password_reset_email(user.email, pin)

    return templates.TemplateResponse(
        request,
        "reset_password.html",
        {
            "email": clean_email,
            "error": None,
            "message": f"A new reset code has been sent to {clean_email}.",
        },
    )


@router.get("/logout", tags=["auth"])
def logout():
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie(COOKIE_NAME, path="/")
    return response


# ── Pages ─────────────────────────────────────────────────────────────────────
@router.get("/", response_class=HTMLResponse, tags=["pages"])
def dashboard(request: Request, db: Session = Depends(get_db), user: User = Depends(verify_auth)):
    return templates.TemplateResponse(request, "dashboard.html", {"user": user})


@router.get("/records", response_class=HTMLResponse, tags=["screening"])
def records_page(request: Request, q: str = "", db: Session = Depends(get_db), user: User = Depends(verify_auth)):
    query_obj = db.query(ScreeningSession).filter(ScreeningSession.user_id == user.id)
    if q and q.strip():
        search_term = f"%{q.strip()}%"
        from app.db.models import Job, Candidate, ScreeningResult
        # Filter by job title, job description, or candidate name
        query_obj = query_obj.join(Job, ScreeningSession.job_id == Job.id).filter(
            (Job.title.ilike(search_term)) |
            (Job.description.ilike(search_term)) |
            (ScreeningSession.id.ilike(search_term))
        )
    sessions = query_obj.order_by(ScreeningSession.created_at.desc()).all()
    return templates.TemplateResponse(request, "records.html", {"sessions": sessions, "query": q, "user": user})


@router.get("/sessions/{session_id}", response_class=HTMLResponse, tags=["screening"])
def view_session(request: Request, session_id: str, db: Session = Depends(get_db), user: User = Depends(verify_auth)):
    session_obj = db.query(ScreeningSession).filter_by(id=session_id, user_id=user.id).first()
    if not session_obj:
        raise HTTPException(status_code=404, detail="Session not found")
    
    from app.core.ranker import grade_for_score

    results_list = []
    for r in sorted(session_obj.results, key=lambda x: x.rank if x.rank else 999):
        score_val = round(r.score, 1) if r.score is not None else 0.0
        grade_val = grade_for_score(score_val)
        status_val = "Shortlisted" if score_val >= settings.shortlist_threshold else "Rejected"

        results_list.append({
            "candidate_id": r.candidate.internal_id,
            "name": r.candidate.name,
            "filename": r.resume.safe_filename if r.resume else "",
            "contact_info": {
                "email": r.candidate.email or "",
                "phone": r.candidate.phone or "",
            },
            "score": score_val,
            "semantic_sim": round(r.semantic_sim, 3) if r.semantic_sim else 0.0,
            "keyword_ratio": round(r.keyword_ratio, 3) if r.keyword_ratio else 0.0,
            "length_ratio": round(r.length_ratio, 3) if r.length_ratio else 0.0,
            "ml_hire_probability": r.ml_hire_probability,
            "explanation": r.explanation,
            "is_anonymized": True,
            "rank": r.rank,
            "grade": grade_val,
            "status": status_val,
        })
    
    global _last_results
    _last_results = results_list

    return templates.TemplateResponse(
        request,
        "results.html",
        {"candidates": results_list, "total": len(results_list), "session": session_obj},
    )



# ── Core analyze endpoint ────────────────────────────────────────────────────
@router.post("/analyze", response_class=HTMLResponse, tags=["screening"])
async def analyze(
    request: Request,
    files: List[UploadFile],
    job: str = Form(..., min_length=20, description="Job description (>= 20 characters)"),
    db: Session = Depends(get_db),
    user: User = Depends(verify_auth)
):
    global _last_results

    if not files or all(f.filename == "" for f in files):
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            {"error": "Please upload at least one resume."},
        )

    if len(files) > settings.max_files_per_request:
        return templates.TemplateResponse(
            request,
            "dashboard.html",
            {"error": f"Maximum {settings.max_files_per_request} files allowed at once."},
        )

    job_obj = Job(user_id=user.id, title="Screening Job", description=job)
    db.add(job_obj)
    db.commit()

    session_obj = ScreeningSession(job_id=job_obj.id, user_id=user.id, model_version=get_model_version())
    db.add(session_obj)
    db.commit()

    results = [await _process_file(f, job_obj, session_obj, db) for f in files]
    results = [r for r in results if r is not None]

    ranked = rank_candidates(results)
    _last_results = ranked

    # Update ranks and final explanations in DB
    for r in ranked:
        if "result_id" in r:
            res_obj = db.get(ScreeningResult, r["result_id"])
            if res_obj:
                res_obj.rank = r["rank"]
                if "explanation" in r:
                    res_obj.explanation = r["explanation"]
    db.commit()

    return templates.TemplateResponse(
        request,
        "results.html",
        {"candidates": ranked, "total": len(ranked), "session": session_obj},
    )

async def _process_file(file: UploadFile, job_obj: Job, session_obj: ScreeningSession, db: Session) -> dict | None:
    suffix = Path(file.filename).suffix.lower()
    fallback_name = _name_from_filename(file.filename)

    if suffix not in settings.allowed_extensions:
        logger.warning("Skipping unsupported file extension: %s", suffix)
        return {"name": fallback_name, "filename": file.filename, "score": 0.0, "semantic_sim": 0.0, "keyword_ratio": 0.0,
                "length_ratio": 0.0, "ml_hire_probability": None, "explanation": None,
                "contact_info": {}, "error": f"Unsupported file type: {suffix}"}

    safe_name = f"{uuid.uuid4().hex}{suffix}"
    save_path = UPLOAD_DIR / safe_name
    size_bytes = 0

    try:
        header = await file.read(4)
        if suffix == ".pdf" and not header.startswith(b"%PDF"):
            raise ValueError("Invalid PDF file signature (MIME mismatch)")
        if suffix == ".docx" and not header.startswith(b"PK\x03\x04"):
            raise ValueError("Invalid DOCX file signature (MIME mismatch)")
        await file.seek(0)

        with open(save_path, "wb") as out:
            while chunk := await file.read(65_536):
                size_bytes += len(chunk)
                if size_bytes > settings.max_file_size_mb * 1024 * 1024:
                    raise ValueError(f"File {file.filename} exceeds {settings.max_file_size_mb} MB limit.")
                out.write(chunk)

        resume_text, diag = extract_text_with_diagnostics(save_path)

        if not resume_text.strip():
            err_msg = diag.error if (diag and diag.error) else "Could not extract text from file"
            logger.warning("No text extracted from %s (%s): %s", file.filename, safe_name, err_msg)
            return {
                "candidate_id": "N/A", "name": fallback_name, "filename": file.filename, "score": 0.0, "semantic_sim": 0.0,
                "keyword_ratio": 0.0, "length_ratio": 0.0,
                "ml_hire_probability": None, "explanation": None,
                "contact_info": {}, "error": err_msg,
            }

        # Anonymize candidate identity before NLP and ML scoring
        profile = anonymize_resume_text(resume_text, candidate_name=file.filename)
        cand_name = profile.extracted_name or profile.original_name or fallback_name

        sem, kw, lr = match_score(profile.sanitized_text, job_obj.description)
        score_result = final_score(sem, kw, lr, resume_text=profile.sanitized_text, job_description=job_obj.description)

        candidate = db.query(Candidate).filter_by(internal_id=profile.candidate_id).first()
        if not candidate:
            candidate = Candidate(
                internal_id=profile.candidate_id,
                name=cand_name,
                email=profile.extracted_contact.get("email"),
                phone=profile.extracted_contact.get("phone"),
            )
            db.add(candidate)
            db.commit()
        else:
            if profile.extracted_name and candidate.name != profile.extracted_name:
                candidate.name = profile.extracted_name
            if profile.extracted_contact.get("email"):
                candidate.email = profile.extracted_contact.get("email")
            if profile.extracted_contact.get("phone"):
                candidate.phone = profile.extracted_contact.get("phone")
            db.commit()

        resume_obj = Resume(
            candidate_id=candidate.id,
            safe_filename=file.filename,
            parsed_text=profile.sanitized_text
        )
        db.add(resume_obj)
        db.commit()

        result_obj = ScreeningResult(
            session_id=session_obj.id,
            candidate_id=candidate.id,
            resume_id=resume_obj.id,
            score=score_result["final_score"],
            semantic_sim=sem,
            keyword_ratio=kw,
            length_ratio=lr,
            ml_hire_probability=score_result["ml_hire_probability"],
            explanation=score_result["explanation"],
            model_version=session_obj.model_version,
        )
        db.add(result_obj)
        db.commit()

        logger.info(
            "Processed [%s] (%s) -> score=%.1f sem=%.2f kw=%.2f ml_p=%s (scrubbed %d identifiers)",
            profile.candidate_id, cand_name, score_result["final_score"], sem, kw,
            score_result["ml_hire_probability"], len(profile.redacted_items),
        )

        return {
            "candidate_id": profile.candidate_id,
            "name": cand_name,
            "filename": file.filename,
            "score": round(score_result["final_score"], 1),
            "semantic_sim": round(sem, 3),
            "keyword_ratio": round(kw, 3),
            "length_ratio": round(lr, 3),
            "ml_hire_probability": score_result["ml_hire_probability"],
            "explanation": score_result["explanation"],
            "is_anonymized": True,
            "redacted_fields": profile.redacted_items,
            "contact_info": profile.extracted_contact,
            "result_id": result_obj.id,
        }

    except ValueError as ve:
        return {"candidate_id": "N/A", "name": fallback_name, "filename": file.filename, "score": 0.0, "semantic_sim": 0.0, "keyword_ratio": 0.0,
                "length_ratio": 0.0, "ml_hire_probability": None, "explanation": None, "contact_info": {}, "error": str(ve)}
    except Exception as exc:
        logger.error("Error processing %s: %s", safe_name, exc)
        return {"candidate_id": "N/A", "name": fallback_name, "filename": file.filename, "score": 0.0, "semantic_sim": 0.0, "keyword_ratio": 0.0,
                "length_ratio": 0.0, "ml_hire_probability": None, "explanation": None, "contact_info": {}, "error": "Processing failed"}
    finally:
        if save_path.exists():
            save_path.unlink()


# ── Batch JSON prediction (programmatic API) ─────────────────────────────────
@router.post("/api/v1/predict", tags=["api"])
async def predict_batch(payload: dict, user: User = Depends(verify_auth)):
    """JSON API for batch scoring of raw resume text (no file upload).

    Body:
        {
          "resumes": ["resume text 1", "resume text 2"],
          "job_description": "...",
          "names": ["Alice", "Bob"]   # optional
        }
    """
    resumes = payload.get("resumes")
    job_description = payload.get("job_description")
    names = payload.get("names")

    if not resumes or not isinstance(resumes, list):
        raise HTTPException(status_code=422, detail="'resumes' must be a non-empty list of strings.")
    if not job_description or len(job_description) < 20:
        raise HTTPException(status_code=422, detail="'job_description' must be at least 20 characters.")
    if names and len(names) != len(resumes):
        raise HTTPException(status_code=422, detail="'names' must be the same length as 'resumes'.")

    results = []
    for i, resume_text in enumerate(resumes):
        name = names[i] if names else f"Candidate {i + 1}"
        profile = anonymize_resume_text(resume_text, candidate_name=name)

        sem, kw, lr = match_score(profile.sanitized_text, job_description)
        score_result = final_score(sem, kw, lr, resume_text=profile.sanitized_text, job_description=job_description)
        results.append({
            "candidate_id": profile.candidate_id,
            "name": name,
            "score": round(score_result["final_score"], 1),
            "semantic_sim": round(sem, 3),
            "keyword_ratio": round(kw, 3),
            "length_ratio": round(lr, 3),
            "ml_hire_probability": score_result["ml_hire_probability"],
            "explanation": score_result["explanation"],
            "is_anonymized": True,
            "redacted_fields": profile.redacted_items,
            "contact_info": profile.extracted_contact,
        })

    ranked = rank_candidates(results)
    return JSONResponse({"total": len(ranked), "candidates": ranked})


# ── Fairness & Bias Mitigation Audit Endpoint ────────────────────────────────
@router.get("/api/v1/fairness", tags=["fairness"])
def fairness_audit(user: User = Depends(verify_auth)):
    """Return the fairness audit, dataset demographic availability, and counterfactual test results."""
    from app.ml.fairness import audit_dataset_demographics, run_counterfactual_fairness_audit

    return JSONResponse({
        "dataset_demographics": audit_dataset_demographics(),
        "counterfactual_invariance": run_counterfactual_fairness_audit(),
        "bias_mitigation_policy": {
            "claim": "Bias mitigation and empirical evaluation; does not claim to eliminate hiring bias.",
            "direct_identifiers_scrubbed": [
                "Candidate Name", "Email Address", "Phone Number",
                "Physical Address & Zip Codes", "Personal Web Profiles", "Honorifics",
            ],
            "proxies_mitigated": [
                "Gendered Pronouns (he/she -> they)",
                "Explicit Demographic Declarations (DOB, marital status)",
            ],
            "features_retained": [
                "Experience (Years)", "Technical Skills", "Standardized Education Level",
                "Projects Count", "Professional Certifications", "Job Role Alignment",
            ],
        },
    })



# ── Candidate Email Notifications ────────────────────────────────────────────
@router.post("/api/v1/send-candidate-emails", tags=["screening"])
async def send_candidate_emails(request: Request, user: User = Depends(verify_auth), db: Session = Depends(get_db)):
    """Send notification emails to candidates (selection or motivational rejection).

    Body (JSON):
        {
          "emails": [
            {
              "to": "candidate@email.com",
              "name": "John Doe",
              "subject": "Congratulations! You've been shortlisted",
              "body": "<html>...</html>",
              "status": "selected"
            },
            ...
          ]
        }

    Returns JSON with per-email send status.
    """
    from app.utils.email_service import send_candidate_notification

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid JSON body.")

    email_list = payload.get("emails", [])
    if not email_list:
        raise HTTPException(status_code=422, detail="No emails to send.")

    results = []
    for item in email_list:
        to_addr = (item.get("to") or "").strip()
        subject = (item.get("subject") or "").strip()
        body = (item.get("body") or "").strip()
        name = (item.get("name") or "Candidate").strip()
        candidate_id = (item.get("candidate_id") or "").strip()

        if not to_addr or "@" not in to_addr:
            results.append({"to": to_addr, "name": name, "sent": False, "error": "Invalid email address"})
            continue
        if not subject:
            results.append({"to": to_addr, "name": name, "sent": False, "error": "Subject is empty"})
            continue
        if not body:
            results.append({"to": to_addr, "name": name, "sent": False, "error": "Body is empty"})
            continue

        success, err = send_candidate_notification(to_addr, subject, body)
        results.append({"to": to_addr, "name": name, "sent": success, "error": err})

        # If candidate_id is provided or candidate can be found, persist the email in DB
        try:
            cand = None
            if candidate_id:
                cand = db.query(Candidate).filter_by(internal_id=candidate_id).first()
            if not cand and name:
                cand = db.query(Candidate).filter(Candidate.name.ilike(name)).first()
            if cand and to_addr and cand.email != to_addr:
                cand.email = to_addr
                db.commit()
        except Exception as cand_db_err:
            logger.warning("Failed to update candidate email in DB: %s", cand_db_err)

    sent_count = sum(1 for r in results if r["sent"])
    return JSONResponse({
        "total": len(results),
        "sent": sent_count,
        "failed": len(results) - sent_count,
        "results": results,
    })


# ── Export ────────────────────────────────────────────────────────────────────
@router.get("/export", tags=["screening"])
def export(
    fmt: str = "csv",
    session_id: str | None = None,
    user: User = Depends(verify_auth),
    db: Session = Depends(get_db)
):
    export_data = None
    if session_id:
        session_obj = db.query(ScreeningSession).filter_by(id=session_id, user_id=user.id).first()
        if not session_obj:
            raise HTTPException(status_code=404, detail="Screening session not found or unauthorized.")
        
        from app.core.ranker import grade_for_score
        results_list = []
        for r in sorted(session_obj.results, key=lambda x: x.rank if x.rank else 999):
            score_val = round(r.score, 1) if r.score is not None else 0.0
            results_list.append({
                "candidate_id": r.candidate.internal_id,
                "name": r.candidate.name,
                "score": score_val,
                "semantic_sim": round(r.semantic_sim, 3) if r.semantic_sim else 0.0,
                "keyword_ratio": round(r.keyword_ratio, 3) if r.keyword_ratio else 0.0,
                "length_ratio": round(r.length_ratio, 3) if r.length_ratio else 0.0,
                "ml_hire_probability": r.ml_hire_probability,
                "explanation": r.explanation,
                "is_anonymized": True,
                "rank": r.rank,
                "grade": grade_for_score(score_val),
                "status": "Shortlisted" if score_val >= settings.shortlist_threshold else "Rejected"
            })
        export_data = results_list
    else:
        export_data = _last_results

    if not export_data:
        raise HTTPException(status_code=404, detail="No results to export. Run an analysis or provide a valid session_id.")

    if fmt == "json":
        return Response(
            content=export_json_string(export_data),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=hr_candidates.json"},
        )

    export_csv(export_data, str(EXPORT_FILE))
    return FileResponse(str(EXPORT_FILE), media_type="text/csv", filename="hr_candidates.csv")


# ── Health & model info ──────────────────────────────────────────────────────
@router.get("/health", tags=["monitoring"])
def health():
    pipeline = _get_pipeline()
    return JSONResponse({
        "status": "ok",
        "version": settings.app_version,
        "model_loaded": pipeline is not None,
    })


@router.get("/model-info", tags=["monitoring"])
def model_info(user: User = Depends(verify_auth)):
    """Returns technical metadata about the loaded ML screening model."""
    import os
    from app.core.scorer import get_model_version, get_cv_metrics
    meta = get_model_metadata()
    test_metrics = meta.get("test_metrics", {})
    return JSONResponse({
        "model_family": meta.get("best_model_name", "CatBoostClassifier"),
        "trained_at": meta.get("trained_at", "N/A"),
        "test_metrics": test_metrics,
        "cv_comparison_roc_auc": get_cv_metrics(),
        "model_version": get_model_version(),
    })


