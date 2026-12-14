import base64
from typing import Optional
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from fastapi import Depends, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from fastapi.security.utils import get_authorization_scheme_param
from sqlalchemy.orm import Session
from app.config.settings import settings
from app.db.session import get_db
from app.db.models import User
from app.core.security import verify_password

COOKIE_NAME = "session_token"
_serializer = URLSafeTimedSerializer(settings.secret_key)

def create_session_token(user_id: str) -> str:
    """Generate a signed session token containing the user's ID."""
    return _serializer.dumps({"user_id": user_id})

def verify_session_token(token: str, max_age: int = 86400 * 7) -> Optional[str]:
    """Verify signed session token and return user_id, or None if invalid/expired."""
    try:
        data = _serializer.loads(token, max_age=max_age)
        return data.get("user_id")
    except (BadSignature, SignatureExpired, Exception):
        return None

def get_current_user_optional(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    """Helper to retrieve user from session cookie or Authorization header without raising."""
    # 1. Check Session Cookie
    cookie_token = request.cookies.get(COOKIE_NAME)
    if cookie_token:
        user_id = verify_session_token(cookie_token)
        if user_id:
            user = db.query(User).filter(User.id == user_id).first()
            if user:
                return user

    # 2. Check Authorization header (HTTP Basic or Bearer)
    auth_header = request.headers.get("Authorization")
    if auth_header:
        scheme, param = get_authorization_scheme_param(auth_header)
        if scheme.lower() == "basic":
            try:
                decoded = base64.b64decode(param).decode("utf-8")
                username, _, password = decoded.partition(":")
                user = db.query(User).filter(User.username == username).first()
                if user and verify_password(password, user.password_hash):
                    return user
            except Exception:
                pass
        elif scheme.lower() == "bearer":
            user_id = verify_session_token(param)
            if user_id:
                user = db.query(User).filter(User.id == user_id).first()
                if user:
                    return user

    return None

def verify_auth(request: Request, db: Session = Depends(get_db)) -> User:
    """Authentication dependency.
    If authenticated, returns the User object.
    If unauthenticated:
      - For HTML browser requests (GET accepting text/html), redirects to /login.
      - For API / non-HTML requests, raises 401 Unauthorized without WWW-Authenticate Basic to prevent native browser dialog.
    """
    user = get_current_user_optional(request, db)
    if user:
        return user

    # Check if this is a browser navigation / HTML request
    accept_header = request.headers.get("Accept", "")
    is_html_request = "text/html" in accept_header and request.method == "GET"

    if is_html_request:
        # Redirect to custom login page with return url
        next_url = request.url.path
        if request.url.query:
            next_url = f"{next_url}?{request.url.query}"
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": f"/login?next={next_url}"}
        )

    # API / Post / JSON request: return clean 401 without browser modal trigger
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Please log in.",
    )

