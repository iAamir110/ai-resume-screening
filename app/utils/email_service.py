"""Email service for sending verification and password reset PINs.

Supports Gmail (smtp.gmail.com) and other SMTP providers.
- Port 587 (STARTTLS) with automatic fallback to Port 465 (SSL/TLS)
- Detects unconfigured / placeholder settings to prevent false crashes
- Logs fallback PIN to console / development mode when SMTP is unconfigured
"""
from __future__ import annotations

import os
import smtplib
import ssl
from pathlib import Path
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from app.utils.logger import get_logger

logger = get_logger(__name__)


def _load_dotenv_once() -> None:
    """Load .env into os.environ if not already done."""
    if os.environ.get("_RESUMEAI_DOTENV_LOADED"):
        return

    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return

    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(dotenv_path=env_path, override=True)
    except ImportError:
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val

    os.environ["_RESUMEAI_DOTENV_LOADED"] = "1"


def is_smtp_configured() -> bool:
    """Check if valid, non-placeholder SMTP credentials are configured in .env."""
    _load_dotenv_once()
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "").strip()

    if not smtp_host or not smtp_user or not smtp_password:
        return False

    # Check for placeholder markers
    placeholder_tokens = ("YOUR_GMAIL", "YOUR_16_CHAR", "YOUR_", "EXAMPLE.COM", "CHANGE_ME")
    if any(token in smtp_user.upper() or token in smtp_password.upper() for token in placeholder_tokens):
        return False

    return True


def generate_verification_pin(length: int = 6) -> str:
    """Generate a cryptographically adequate random numeric PIN."""
    import secrets
    return "".join(str(secrets.randbelow(10)) for _ in range(length))


def _deliver_smtp(to_email: str, subject: str, plain_body: str, html_body: str) -> tuple[bool, str | None]:
    """Attempt to send an email via SMTP with automatic port failover for Gmail."""
    _load_dotenv_once()
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587").strip() or "587")
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "").strip()
    from_email = os.getenv("SMTP_FROM", "").strip() or smtp_user or "noreply@resumeai.local"

    if not is_smtp_configured():
        return False, "SMTP credentials are not configured or still have placeholder values in .env"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = to_email
    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    # Attempt primary port first, then secondary port (587 <-> 465)
    ports_to_try = [smtp_port]
    if smtp_port == 587:
        ports_to_try.append(465)
    elif smtp_port == 465:
        ports_to_try.append(587)

    last_error = None
    for port in ports_to_try:
        try:
            context = ssl.create_default_context()
            if port == 465:
                with smtplib.SMTP_SSL(smtp_host, port, context=context, timeout=12) as server:
                    server.login(smtp_user, smtp_password)
                    server.sendmail(from_email, [to_email], msg.as_string())
            else:
                with smtplib.SMTP(smtp_host, port, timeout=12) as server:
                    server.ehlo()
                    server.starttls(context=context)
                    server.ehlo()
                    server.login(smtp_user, smtp_password)
                    server.sendmail(from_email, [to_email], msg.as_string())

            logger.info("Email delivered to %s via %s:%d", to_email, smtp_host, port)
            return True, None

        except smtplib.SMTPAuthenticationError as auth_err:
            last_error = f"Authentication failed for {smtp_user}. For Gmail, please use an App Password (not your normal Google password)."
            logger.error("Gmail SMTP auth error: %s", auth_err)
            break  # Auth error won't be fixed by changing port
        except Exception as exc:
            last_error = str(exc)
            logger.warning("SMTP delivery attempt failed on %s:%d: %s", smtp_host, port, exc)

    return False, last_error


def send_verification_email(to_email: str, pin: str) -> bool:
    """Send a verification PIN to the given email address.

    Returns True if the email was sent (or dev-mode logged), False on failure.
    """
    subject = "ResumeAI – Your Verification Code"
    plain_body = f"Your ResumeAI verification code is: {pin}\n\nThis code expires in 10 minutes."
    html_body = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                max-width: 460px; margin: 0 auto; background: #0f172a; color: #f8fafc;
                padding: 30px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.08);">
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="color: #6366f1; margin: 0; font-size: 1.5rem;">Resume<strong>AI</strong></h2>
            <p style="color: #94a3b8; font-size: 0.9rem; margin-top: 6px;">Email Verification Code</p>
        </div>
        <div style="background: rgba(99, 102, 241, 0.12); border: 1px solid rgba(99, 102, 241, 0.3);
                    border-radius: 10px; padding: 18px; text-align: center; margin: 20px 0;">
            <span style="font-size: 2.2rem; font-weight: 800; letter-spacing: 0.3em; color: #a5b4fc; font-family: monospace;">
                {pin}
            </span>
        </div>
        <p style="color: #94a3b8; font-size: 0.85rem; text-align: center; line-height: 1.5;">
            This code expires in <strong>10 minutes</strong>. Do not share it with anyone.
        </p>
    </div>
    """

    if not is_smtp_configured():
        _dev_mode_pin(to_email, pin, purpose="EMAIL VERIFICATION (UNCONFIGURED SMTP)")
        return False

    success, err = _deliver_smtp(to_email, subject, plain_body, html_body)
    if not success:
        _dev_mode_pin(to_email, pin, fallback=True, purpose="EMAIL VERIFICATION")
    return success


def send_password_reset_email(to_email: str, pin: str) -> bool:
    """Send a password reset PIN to the given email address.

    Returns True if the email was sent, False on failure.
    """
    subject = "ResumeAI – Password Reset Code"
    plain_body = f"Your ResumeAI password reset code is: {pin}\n\nThis code expires in 15 minutes."
    html_body = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                max-width: 460px; margin: 0 auto; background: #0f172a; color: #f8fafc;
                padding: 30px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.08);">
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="color: #6366f1; margin: 0; font-size: 1.5rem;">Resume<strong>AI</strong></h2>
            <p style="color: #94a3b8; font-size: 0.9rem; margin-top: 6px;">Password Reset Code</p>
        </div>
        <div style="background: rgba(99, 102, 241, 0.12); border: 1px solid rgba(99, 102, 241, 0.3);
                    border-radius: 10px; padding: 18px; text-align: center; margin: 20px 0;">
            <span style="font-size: 2.2rem; font-weight: 800; letter-spacing: 0.3em; color: #a5b4fc; font-family: monospace;">
                {pin}
            </span>
        </div>
        <p style="color: #94a3b8; font-size: 0.85rem; text-align: center; line-height: 1.5;">
            This code expires in <strong>15 minutes</strong>. If you did not request this, you can safely ignore this email.
        </p>
    </div>
    """

    if not is_smtp_configured():
        _dev_mode_pin(to_email, pin, purpose="PASSWORD RESET (UNCONFIGURED SMTP)")
        return False

    success, err = _deliver_smtp(to_email, subject, plain_body, html_body)
    if not success:
        _dev_mode_pin(to_email, pin, fallback=True, purpose="PASSWORD RESET")
    return success


def send_candidate_notification(to_email: str, subject: str, html_body: str, plain_body: str = "") -> tuple[bool, str | None]:
    """Send an HR notification email to a candidate (selection or rejection).

    Returns (success: bool, error_message: str | None).
    """
    import html as _html
    import re as _re

    # Prepare plain_body if not passed
    if not plain_body:
        plain_body = _re.sub(r'<[^>]+>', '', html_body)

    # Format html_body if it does not contain structural HTML tags (e.g. from plain textarea input)
    if "<p>" not in html_body.lower() and "<br" not in html_body.lower() and "<div>" not in html_body.lower():
        escaped = _html.escape(html_body)
        paragraphs = [p.replace("\n", "<br>") for p in escaped.split("\n\n") if p.strip()]
        formatted_content = "".join(f"<p style=\"margin: 0 0 16px 0; line-height: 1.6;\">{p}</p>" for p in paragraphs)
        html_body = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
                    max-width: 600px; margin: 0 auto; background: #ffffff; color: #1e293b;
                    padding: 32px 28px; border-radius: 10px; border: 1px solid #e2e8f0; font-size: 15px;">
            {formatted_content}
        </div>
        """

    if not is_smtp_configured():
        _dev_mode_candidate_email(to_email, subject, plain_body)
        return False, "SMTP not configured. Email logged to console (dev mode)."

    success, err = _deliver_smtp(to_email, subject, plain_body, html_body)
    if not success:
        _dev_mode_candidate_email(to_email, subject, plain_body)
    return success, err


def _dev_mode_candidate_email(to_email: str, subject: str, body_preview: str) -> None:
    """Log candidate email to console in dev/fallback mode."""
    separator = "=" * 60
    preview = body_preview[:300] + "..." if len(body_preview) > 300 else body_preview
    msg = (
        f"\n{separator}\n"
        f"  [DEV MODE] CANDIDATE EMAIL NOTIFICATION\n"
        f"  To      : {to_email}\n"
        f"  Subject : {subject}\n"
        f"  Preview : {preview}\n"
        f"{separator}\n"
    )
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", errors="replace").decode("ascii"), flush=True)
    logger.info("Candidate email (dev mode) to %s: %s", to_email, subject)


def _dev_mode_pin(to_email: str, pin: str, fallback: bool = False, purpose: str = "EMAIL VERIFICATION") -> None:
    """Print the verification PIN to stdout for dev/fallback use."""
    prefix = "[SMTP FAILED - FALLBACK]" if fallback else "[DEV MODE - NO SMTP]"
    separator = "=" * 60
    msg = (
        f"\n{separator}\n"
        f"  {prefix}: {purpose} PIN\n"
        f"  To      : {to_email}\n"
        f"  PIN     : {pin}\n"
        f"  Expires : 15 minutes from now\n"
        f"{separator}\n"
    )
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("ascii", errors="replace").decode("ascii"), flush=True)
    logger.warning("%s %s PIN for %s is: %s", prefix, purpose, to_email, pin)
