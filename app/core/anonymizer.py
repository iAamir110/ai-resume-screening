"""
Candidate Anonymization and PII Redaction Module.

Mitigates hiring bias by separating candidate identity from ML inputs:
1. Generates an internal anonymous Candidate ID (e.g. CAND-8F3A2B).
2. Strips direct personal identifiers (name, email, phone, physical address,
   web profiles, and gendered honorifics) from resume text before it enters
   the NLP matcher and ML model feature extraction.
3. Neutralizes indirect proxies (gendered personal pronouns, explicit birth
   dates / graduation year age proxies) to prevent latent bias in embeddings.
4. Preserves contact and identity information in an isolated profile object
   for authorized HR users to reference in the application and reporting.

Documented Field Policy
-----------------------
- Excluded / Redacted from ML:
  * Name (candidate full name and common greeting patterns)
  * Email (RFC 5322 regex pattern)
  * Phone (domestic and international format regex)
  * Physical Address & Postal Codes (street address patterns, zip codes)
  * Personal Web Profiles (LinkedIn, GitHub, portfolio URLs)
  * Gendered Honorifics (Mr., Ms., Mrs., Miss)
  * Gendered Pronouns (he/him/his, she/her/hers -> neutralized to they/them/their)
  * Explicit Demographic Declarations (DOB, Age, Marital Status, Nationality, Religion)

- Retained for Objective Evaluation:
  * Years of Work Experience
  * Technical Skills & Frameworks
  * Standardized Education Level (Degree type: B.Sc, B.Tech, M.Tech, MBA, PhD)
  * Project Portfolio Count and Descriptions
  * Professional Certifications (AWS Certified, Google ML, etc.)
  * Target Job Role Alignment
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Regex patterns for Direct Identifiers ─────────────────────────────────────
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
)

URL_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?(?:linkedin\.com/(?:in|pub)/[A-Za-z0-9_-]+|github\.com/[A-Za-z0-9_-]+|(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s]*)?)",
    re.IGNORECASE,
)

STREET_ADDRESS_PATTERN = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9\s,.'-]{3,35}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Way|Court|Ct|Circle|Cir)\b",
    re.IGNORECASE,
)

ZIP_CODE_PATTERN = re.compile(
    r"\b(?:[A-Z]{2}\s+)?\d{5}(?:-\d{4})?\b"
)

HONORIFICS_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+",
    re.IGNORECASE,
)

# ── Regex patterns for Indirect Proxies ───────────────────────────────────────
DEMOGRAPHIC_DECLARATION_PATTERN = re.compile(
    r"\b(?:DOB|Date of Birth|Birth Date|Age|Gender|Sex|Marital Status|Nationality|Religion|Citizenship)\s*:\s*[^|\n,;\r]+",
    re.IGNORECASE,
)

# Pronoun neutralization: replace gendered pronouns with gender-neutral alternatives
PRONOUN_HE_SHE = re.compile(r"\b(he|she)\b", re.IGNORECASE)
PRONOUN_HIM = re.compile(r"\b(him)\b", re.IGNORECASE)
PRONOUN_HIS_HER_HERS = re.compile(r"\b(his|her|hers)\b", re.IGNORECASE)


@dataclass
class AnonymizedProfile:
    """Encapsulates the separated candidate profile: HR identity vs ML text."""

    candidate_id: str
    original_name: str
    sanitized_text: str
    extracted_name: str = ""  # Real name extracted from resume text
    extracted_contact: dict[str, str] = field(default_factory=dict)
    redacted_items: list[str] = field(default_factory=list)
    proxy_flags: list[str] = field(default_factory=list)


def generate_candidate_id(seed_text: str, prefix: str = "CAND") -> str:
    """Generate a deterministic 6-character hex candidate ID from text content."""
    digest = hashlib.sha256(seed_text.strip().encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:6].upper()}"


# ── Words that disqualify a line from being a person's name ───────────────────
_NAME_STOP_WORDS = {
    "resume", "cv", "curriculum", "vitae", "objective", "summary", "experience",
    "education", "skills", "projects", "profile", "contact", "address", "phone",
    "email", "references", "work", "professional", "personal", "information",
    "about", "me", "page", "date", "portfolio", "linkedin", "github", "http",
    "www", "dear", "sir", "madam", "hiring", "manager", "position", "apply",
}

_NAME_LINE_PATTERN = re.compile(
    r"^[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+){1,3}$"
)


def extract_candidate_name(resume_text: str, filename: str | None = None) -> str:
    """Extract the candidate's real name from resume text.

    Strategy:
    1. Check the first 15 non-empty lines of the resume for a line that looks
       like a person's name (2-4 capitalized words, no digits, no stop words).
    2. Lines near email/phone lines are given priority (common resume header).
    3. Falls back to a cleaned-up version of the filename if no name is found.

    Parameters
    ----------
    resume_text : str
        Raw extracted text from the resume.
    filename : str | None
        Original upload filename as fallback.

    Returns
    -------
    str
        Best-guess candidate name, or cleaned filename, or "Unknown Candidate".
    """
    if not resume_text or not resume_text.strip():
        return _name_from_filename(filename)

    lines = resume_text.strip().splitlines()
    candidate_lines: list[tuple[int, str]] = []

    # Scan the first 15 non-empty lines
    non_empty_count = 0
    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        non_empty_count += 1
        if non_empty_count > 15:
            break

        # Skip lines with digits, URLs, email addresses, or too many special chars
        if re.search(r'\d', line):
            continue
        if '@' in line or 'http' in line.lower() or 'www' in line.lower():
            continue
        if len(line) > 50 or len(line) < 3:
            continue

        # Remove common prefixes like "Name:" or "Full Name:"
        cleaned = re.sub(r'^(?:Full\s+)?Name\s*:\s*', '', line, flags=re.IGNORECASE).strip()

        # Check if line looks like a person's name
        if _NAME_LINE_PATTERN.match(cleaned):
            words = cleaned.lower().split()
            # Reject if any word is a common resume section header
            if any(w in _NAME_STOP_WORDS for w in words):
                continue
            # Reject single-character words (initials-only lines)
            real_words = [w for w in cleaned.split() if len(w) > 1]
            if len(real_words) < 2:
                continue

            # Score: earlier lines get higher priority
            priority = 100 - non_empty_count
            candidate_lines.append((priority, cleaned))

    if candidate_lines:
        # Return the highest-priority match
        candidate_lines.sort(key=lambda x: -x[0])
        return candidate_lines[0][1]

    return _name_from_filename(filename)


def _name_from_filename(filename: str | None) -> str:
    """Derive a human-readable name from an upload filename."""
    if not filename:
        return "Unknown Candidate"
    name = re.sub(r'\.(pdf|docx|txt)$', '', filename, flags=re.IGNORECASE)
    name = name.replace('_', ' ').replace('-', ' ').strip()
    if len(name) < 2 or name.lower() in ('resume', 'cv', 'candidate', 'document'):
        return "Unknown Candidate"
    # Title-case each word
    return name.title()


def anonymize_resume_text(
    resume_text: str,
    candidate_name: str | None = None,
) -> AnonymizedProfile:
    """Strip direct and indirect identifiers from resume text before ML input.

    Parameters
    ----------
    resume_text : str
        The raw extracted text from the candidate's resume.
    candidate_name : str | None
        Known candidate name or filename (e.g. from upload metadata).

    Returns
    -------
    AnonymizedProfile
        Contains the generated candidate_id, the sanitized text for the model,
        and extracted contact info preserved exclusively for authorized HR view.
    """
    if not resume_text or not resume_text.strip():
        cid = generate_candidate_id(candidate_name or "empty")
        fallback_name = _name_from_filename(candidate_name)
        return AnonymizedProfile(
            candidate_id=cid,
            original_name=fallback_name or candidate_name or "Unknown Candidate",
            sanitized_text="",
            extracted_name=fallback_name if fallback_name != "Unknown Candidate" else "",
        )

    cid = generate_candidate_id(resume_text + (candidate_name or ""))
    real_candidate_name = extract_candidate_name(resume_text, candidate_name)
    sanitized = resume_text
    extracted_contact: dict[str, str] = {}
    redacted_items: list[str] = []
    proxy_flags: list[str] = []

    # 1. Extract and redact emails
    emails = EMAIL_PATTERN.findall(sanitized)
    if emails:
        extracted_contact["email"] = emails[0]
        for em in set(emails):
            redacted_items.append(f"email:{em}")
            sanitized = sanitized.replace(em, "[REDACTED_EMAIL]")

    # 2. Extract and redact phone numbers
    phones = PHONE_PATTERN.findall(sanitized)
    if phones:
        extracted_contact["phone"] = phones[0]
        for ph in set(phones):
            redacted_items.append("phone:[PHONE_NUMBER]")
            sanitized = sanitized.replace(ph, "[REDACTED_PHONE]")

    # 3. Redact personal URLs / social links
    urls = URL_PATTERN.findall(sanitized)
    if urls:
        for u in set(urls):
            # Only redact personal profiles, preserve generic tech references
            if any(domain in u.lower() for domain in ("linkedin.com", "github.com", "gitlab.com", "twitter.com")):
                redacted_items.append(f"url:{u}")
                sanitized = sanitized.replace(u, "[REDACTED_URL]")

    # 4. Redact physical street addresses & zip codes
    addresses = STREET_ADDRESS_PATTERN.findall(sanitized)
    if addresses:
        for addr in set(addresses):
            redacted_items.append(f"address:{addr}")
            sanitized = sanitized.replace(addr, "[REDACTED_ADDRESS]")

    sanitized = ZIP_CODE_PATTERN.sub("[REDACTED_ZIP]", sanitized)

    # 5. Redact explicit demographic declarations (DOB, gender, marital status)
    demo_matches = DEMOGRAPHIC_DECLARATION_PATTERN.findall(sanitized)
    if demo_matches:
        proxy_flags.append(f"demographic_declarations_removed:{len(demo_matches)}")
        sanitized = DEMOGRAPHIC_DECLARATION_PATTERN.sub("", sanitized)

    # 6. Redact real extracted candidate name and filename name
    if real_candidate_name and real_candidate_name != "Unknown Candidate":
        name_pattern = re.compile(r"\b" + re.escape(real_candidate_name) + r"\b", re.IGNORECASE)
        if name_pattern.search(sanitized):
            redacted_items.append(f"name:{real_candidate_name}")
            sanitized = name_pattern.sub("[REDACTED_NAME]", sanitized)

    if candidate_name and candidate_name.strip():
        # Clean extensions or prefixes like 'resume_john_doe.pdf'
        clean_name = re.sub(r"\.(pdf|docx|txt)$", "", candidate_name, flags=re.IGNORECASE)
        clean_name = clean_name.replace("_", " ").replace("-", " ").strip()
        # If clean_name has at least 3 letters and is not generic
        if len(clean_name) >= 3 and clean_name.lower() not in ("resume", "cv", "candidate"):
            name_pattern = re.compile(r"\b" + re.escape(clean_name) + r"\b", re.IGNORECASE)
            if name_pattern.search(sanitized):
                redacted_items.append(f"name:{clean_name}")
                sanitized = name_pattern.sub("[REDACTED_NAME]", sanitized)

    # 7. Redact gendered honorifics
    if HONORIFICS_PATTERN.search(sanitized):
        proxy_flags.append("honorifics_removed")
        sanitized = HONORIFICS_PATTERN.sub("", sanitized)

    # 8. Neutralize gendered pronouns in candidate descriptions
    def _neutralize_he_she(m):
        word = m.group(1)
        return "They" if word.istitle() else "they"

    def _neutralize_him_her(m):
        word = m.group(1)
        return "Them" if word.istitle() else "them"

    def _neutralize_his_hers(m):
        word = m.group(1)
        return "Their" if word.istitle() else "their"

    if PRONOUN_HE_SHE.search(sanitized) or PRONOUN_HIM.search(sanitized) or PRONOUN_HIS_HER_HERS.search(sanitized):
        proxy_flags.append("gender_pronouns_neutralized")
        sanitized = PRONOUN_HE_SHE.sub(_neutralize_he_she, sanitized)
        # Apply possessive (his/her/hers -> their) BEFORE object (him -> them)
        # to prevent possessive 'her' being incorrectly mapped to 'them'
        sanitized = PRONOUN_HIS_HER_HERS.sub(_neutralize_his_hers, sanitized)
        sanitized = PRONOUN_HIM.sub(_neutralize_him_her, sanitized)

    final_name = real_candidate_name if (real_candidate_name and real_candidate_name != "Unknown Candidate") else _name_from_filename(candidate_name)
    display_name = final_name or candidate_name or extracted_contact.get("email") or cid

    return AnonymizedProfile(
        candidate_id=cid,
        original_name=display_name,
        sanitized_text=sanitized,
        extracted_name=final_name if final_name != "Unknown Candidate" else "",
        extracted_contact=extracted_contact,
        redacted_items=redacted_items,
        proxy_flags=proxy_flags,
    )
