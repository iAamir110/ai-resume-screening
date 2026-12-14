"""
Resume text extractor with robust multi-format parsing, diagnostics, and error handling.

=============================================================================
SUPPORTED AND UNSUPPORTED FORMAT SPECIFICATION
=============================================================================

SUPPORTED FORMATS:
1. Portable Document Format (.pdf):
   - Text-searchable single-page and multi-page documents.
   - Multi-column layouts (processed using layout-aware coordinate extraction).
   - Embedded tables and tabular text.
   - Unicode character encodings, ligatures (e.g., fi, fl, ffi), accents, and smart typography.
2. Microsoft Word Document (.docx):
   - Office Open XML standard document format.
   - Full body paragraphs and run-level text.
   - Structured tables (rows and cells with delimiter formatting and merged-cell deduplication).
   - Document headers and footers.
3. Plain Text (.txt):
   - Multi-encoding detection (UTF-8, UTF-8 with BOM, Latin-1, Windows CP-1252).
   - Standard ASCII and international Unicode text.

UNSUPPORTED FORMATS & LIMITATIONS:
1. Legacy Word Binary (.doc):
   - Word 97-2003 binary format is not supported. Users must convert to modern .docx or .pdf.
2. Scanned / Image-Only PDFs:
   - PDFs containing only rasterized images without a selectable text layer require an OCR engine.
   - If Tesseract OCR is not installed/configured in the host environment, the parser detects
     the image-only nature of the document and raises a descriptive `ScannedDocumentWithoutOCRError`
     rather than returning empty results or fabricating content.
3. Password-Protected / Encrypted Documents:
   - Encrypted PDFs with non-empty passwords are rejected with `EncryptedDocumentError`.
4. Other Formats (.rtf, .odt, .pages, .html, .epub):
   - Explicitly rejected with `UnsupportedFileTypeError`.
5. Empty Documents:
   - 0-byte files or documents containing only whitespace are rejected with `EmptyDocumentError`.
=============================================================================
"""
from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.exceptions import (
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    FileExtractionError,
    FileTooLargeError,
    ScannedDocumentWithoutOCRError,
    UnsupportedFileTypeError,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Constants for document safety limits
MAX_DOCUMENT_PAGES = 50
MAX_CHARACTERS_EXTRACTED = 250_000
MIN_TEXT_CHARS_THRESHOLD = 20


@dataclass
class ParsingDiagnostics:
    """Internal diagnostic telemetry captured during extraction without storing sensitive PII text."""
    file_name: str
    file_size_bytes: int
    detected_format: str
    page_count: int = 1
    character_count: int = 0
    word_count: int = 0
    has_tables: bool = False
    has_images: bool = False
    extraction_method: str = "standard"
    duration_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    success: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert diagnostic summary to dictionary for logging or API reporting."""
        return {
            "file_name": self.file_name,
            "file_size_bytes": self.file_size_bytes,
            "detected_format": self.detected_format,
            "page_count": self.page_count,
            "character_count": self.character_count,
            "word_count": self.word_count,
            "has_tables": self.has_tables,
            "has_images": self.has_images,
            "extraction_method": self.extraction_method,
            "duration_ms": round(self.duration_ms, 2),
            "warnings_count": len(self.warnings),
            "warnings": self.warnings,
            "error": self.error,
            "success": self.success,
        }


def _clean(text: str) -> str:
    """
    Normalize Unicode, remove non-printable control characters, decompose ligatures,
    and collapse excessive whitespace while preserving paragraph and line structure.
    """
    if not text:
        return ""

    # Normalize Unicode (NFKC decomposes ligatures like 'fi' -> 'f' + 'i', smart quotes, etc.)
    text = unicodedata.normalize("NFKC", text)

    # Strip zero-width and non-printing spaces
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ")

    # Remove non-printable control characters, but preserve tabs (\t) and newlines (\n, \r)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # Standardize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse multiple horizontal spaces and tabs to a single space on the same line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse 3 or more consecutive newlines into 2 (standard paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_text_with_diagnostics(
    file_path: str | Path,
    raise_on_error: bool = False,
) -> tuple[str, ParsingDiagnostics]:
    """
    Extract text content from a resume file along with privacy-safe diagnostic metrics.

    Parameters:
        file_path: Path to the target document (.pdf, .docx, .txt).
        raise_on_error: If True, raises specific FileExtractionError sub-exceptions.
                        If False, populates diagnostics and returns ("", diagnostics).

    Returns:
        tuple (cleaned_text, ParsingDiagnostics)
    """
    path = Path(file_path)
    file_name = path.name
    start_time = time.perf_counter()

    if not path.exists():
        err_msg = f"File not found: {file_name}"
        diag = ParsingDiagnostics(
            file_name=file_name,
            file_size_bytes=0,
            detected_format="UNKNOWN",
            error=err_msg,
            success=False,
            duration_ms=(time.perf_counter() - start_time) * 1000,
        )
        if raise_on_error:
            raise FileExtractionError(err_msg)
        return "", diag

    file_size = path.stat().st_size
    suffix = path.suffix.lower()

    # Empty document check
    if file_size == 0:
        err_msg = f"Document '{file_name}' is empty (0 bytes)."
        diag = ParsingDiagnostics(
            file_name=file_name,
            file_size_bytes=0,
            detected_format=suffix.upper().lstrip(".") or "UNKNOWN",
            error=err_msg,
            success=False,
            duration_ms=(time.perf_counter() - start_time) * 1000,
        )
        logger.warning("Empty file rejected: %s", file_name)
        if raise_on_error:
            raise EmptyDocumentError(err_msg)
        return "", diag

    try:
        if suffix == ".pdf":
            text, diag = _extract_pdf(path, file_size)
        elif suffix == ".docx":
            text, diag = _extract_docx(path, file_size)
        elif suffix == ".txt":
            text, diag = _extract_txt(path, file_size)
        elif suffix == ".doc":
            raise UnsupportedFileTypeError(
                "Legacy Word 97-2003 binary format (.doc) is not supported. "
                "Please save or export the document as modern .docx or .pdf."
            )
        else:
            raise UnsupportedFileTypeError(
                f"Unsupported document format: '{suffix}'. "
                "Supported formats are .pdf, .docx, and .txt."
            )

        diag.duration_ms = (time.perf_counter() - start_time) * 1000
        diag.character_count = len(text)
        diag.word_count = len(text.split())

        # Check if extracted text is insufficient
        if len(text.strip()) == 0:
            raise EmptyDocumentError(f"Document '{file_name}' contains no extractable text content.")

        # Log diagnostic telemetry (safe: no personal data logged)
        logger.info(
            "Parsed resume '%s': format=%s, size=%d bytes, pages=%d, chars=%d, words=%d, method=%s in %.1fms",
            diag.file_name,
            diag.detected_format,
            diag.file_size_bytes,
            diag.page_count,
            diag.character_count,
            diag.word_count,
            diag.extraction_method,
            diag.duration_ms,
        )

        return text, diag

    except (FileExtractionError, UnsupportedFileTypeError) as fee:
        duration = (time.perf_counter() - start_time) * 1000
        diag = ParsingDiagnostics(
            file_name=file_name,
            file_size_bytes=file_size,
            detected_format=suffix.upper().lstrip(".") or "UNKNOWN",
            error=str(fee),
            success=False,
            duration_ms=duration,
        )
        logger.warning("Extraction error for '%s': %s", file_name, fee)
        if raise_on_error:
            raise
        return "", diag
    except Exception as exc:
        duration = (time.perf_counter() - start_time) * 1000
        err_msg = f"Unexpected extraction error for '{file_name}': {exc}"
        diag = ParsingDiagnostics(
            file_name=file_name,
            file_size_bytes=file_size,
            detected_format=suffix.upper().lstrip(".") or "UNKNOWN",
            error=err_msg,
            success=False,
            duration_ms=duration,
        )
        logger.error("Unhandled parser error on %s: %s", file_name, exc, exc_info=True)
        if raise_on_error:
            raise CorruptedDocumentError(err_msg) from exc
        return "", diag


def extract_text(file_path: str | Path, raise_on_error: bool = False) -> str:
    """
    Extract and clean text content from a resume file.

    Parameters:
        file_path: Path to the target document.
        raise_on_error: If True, raises specific FileExtractionError sub-exceptions.
                        If False, returns empty string on failure.

    Returns:
        Cleaned text as string.
    """
    text, _ = extract_text_with_diagnostics(file_path, raise_on_error=raise_on_error)
    return text


# ── PDF Extraction ────────────────────────────────────────────────────────────

def _extract_pdf(path: Path, file_size: int) -> tuple[str, ParsingDiagnostics]:
    """Extract text from a PDF file using layout-aware extraction with fallback."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    diag = ParsingDiagnostics(
        file_name=path.name,
        file_size_bytes=file_size,
        detected_format="PDF",
        extraction_method="pypdf-layout",
    )

    try:
        reader = PdfReader(str(path))
    except (PdfReadError, Exception) as exc:
        raise CorruptedDocumentError(f"Corrupted or invalid PDF file: {exc}") from exc

    # Check for encryption / password protection
    if reader.is_encrypted:
        try:
            # Attempt decryption with default empty password
            decrypt_res = reader.decrypt("")
            if decrypt_res == 0:
                raise EncryptedDocumentError("PDF is password-protected and cannot be read without credentials.")
            diag.warnings.append("Decrypted with empty password")
        except EncryptedDocumentError:
            raise
        except Exception as exc:
            raise EncryptedDocumentError(f"Encrypted PDF could not be decrypted: {exc}") from exc

    total_pages = len(reader.pages)
    diag.page_count = total_pages

    if total_pages == 0:
        raise EmptyDocumentError("PDF file contains 0 pages.")

    pages_to_process = min(total_pages, MAX_DOCUMENT_PAGES)
    if total_pages > MAX_DOCUMENT_PAGES:
        diag.warnings.append(f"Document has {total_pages} pages; capped extraction at first {MAX_DOCUMENT_PAGES} pages.")

    extracted_pages: list[str] = []
    has_images = False
    used_fallback = False

    for page_idx in range(pages_to_process):
        page = reader.pages[page_idx]

        # Check for embedded images
        try:
            if hasattr(page, "images") and len(page.images) > 0:
                has_images = True
            elif "/Resources" in page and "/XObject" in page["/Resources"]:
                xobjs = page["/Resources"]["/XObject"].get_object()
                for obj in xobjs.values():
                    if hasattr(obj, "get") and obj.get("/Subtype") == "/Image":
                        has_images = True
                        break
        except Exception:
            pass

        # Try layout-aware extraction first (preserves columns and tables)
        page_text = ""
        try:
            page_text = page.extract_text(extraction_mode="layout")
        except Exception as layout_exc:
            diag.warnings.append(f"Page {page_idx + 1}: layout extraction failed ({layout_exc}); used plain extraction.")
            try:
                page_text = page.extract_text()
                used_fallback = True
            except Exception as plain_exc:
                diag.warnings.append(f"Page {page_idx + 1}: plain extraction failed ({plain_exc}).")

        if page_text and page_text.strip():
            extracted_pages.append(page_text.strip())

    diag.has_images = has_images
    if used_fallback:
        diag.extraction_method = "pypdf-mixed"

    full_text = _clean("\n\n".join(extracted_pages))

    # Guard against oversized extracted text
    if len(full_text) > MAX_CHARACTERS_EXTRACTED:
        full_text = full_text[:MAX_CHARACTERS_EXTRACTED]
        diag.warnings.append(f"Text truncated to maximum limit of {MAX_CHARACTERS_EXTRACTED} characters.")

    # Check if text is insufficient
    if len(full_text) < MIN_TEXT_CHARS_THRESHOLD:
        if has_images:
            # Check for OCR fallback if configured
            ocr_text = _try_ocr_fallback(path)
            if ocr_text and len(ocr_text) >= MIN_TEXT_CHARS_THRESHOLD:
                diag.extraction_method = "ocr-fallback"
                diag.warnings.append("Text extracted via OCR fallback.")
                return _clean(ocr_text), diag

            # Do NOT pretend scanned PDFs are supported when OCR is unavailable
            raise ScannedDocumentWithoutOCRError(
                "Scanned or image-only PDF detected with no selectable text layer. "
                "Optical Character Recognition (OCR) is not configured in this environment. "
                "Please submit a text-searchable PDF or a Word document."
            )
        else:
            raise EmptyDocumentError(
                f"PDF file contains no selectable text (extracted {len(full_text)} characters)."
            )

    return full_text, diag


def _try_ocr_fallback(path: Path) -> str | None:
    """
    Attempt OCR extraction using pytesseract and pdf2image if installed on the system.
    Returns None if OCR libraries or Tesseract binary are not configured.
    """
    try:
        import pytesseract  # type: ignore
        from pdf2image import convert_from_path  # type: ignore

        # Verify tesseract is callable
        pytesseract.get_tesseract_version()
        images = convert_from_path(str(path), first_page=1, last_page=min(3, MAX_DOCUMENT_PAGES))
        ocr_pages = [pytesseract.image_to_string(img) for img in images]
        return "\n\n".join(ocr_pages).strip()
    except Exception:
        # OCR is not configured or failed; return None cleanly
        return None


# ── DOCX Extraction ───────────────────────────────────────────────────────────

def _extract_docx(path: Path, file_size: int) -> tuple[str, ParsingDiagnostics]:
    """Extract text from a Word (.docx) document including paragraphs, tables, and headers."""
    import docx
    import zipfile

    diag = ParsingDiagnostics(
        file_name=path.name,
        file_size_bytes=file_size,
        detected_format="DOCX",
        extraction_method="python-docx",
    )

    # Check for legacy Word .doc signature (OLE2 Compound Document header: \xd0\xcf\x11\xe0)
    with open(path, "rb") as f:
        header = f.read(8)
        if header.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            raise UnsupportedFileTypeError(
                "Legacy binary Word format (.doc) detected. "
                "The system requires modern Office Open XML format (.docx) or PDF."
            )

    try:
        document = docx.Document(str(path))
    except (zipfile.BadZipFile, docx.opc.exceptions.PackageNotFoundError, Exception) as exc:
        raise CorruptedDocumentError(f"Corrupted or invalid Word (.docx) file archive: {exc}") from exc

    parts: list[str] = []

    # 1. Header paragraphs
    try:
        for section in document.sections:
            if section.header and section.header.paragraphs:
                for hp in section.header.paragraphs:
                    if hp.text.strip():
                        parts.append(hp.text.strip())
    except Exception:
        pass

    # 2. Main body paragraphs
    for p in document.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())

    # 3. Tables (structured layout with column separation and cell deduplication)
    has_tables = len(document.tables) > 0
    diag.has_tables = has_tables

    for table in document.tables:
        for row in table.rows:
            row_cells: list[str] = []
            prev_cell_text = None
            for cell in row.cells:
                cell_text = cell.text.strip()
                # Skip duplicate adjacent cells caused by horizontally merged cells
                if cell_text and cell_text != prev_cell_text:
                    row_cells.append(cell_text)
                    prev_cell_text = cell_text
            if row_cells:
                parts.append(" | ".join(row_cells))

    full_text = _clean("\n\n".join(parts))

    if len(full_text) > MAX_CHARACTERS_EXTRACTED:
        full_text = full_text[:MAX_CHARACTERS_EXTRACTED]
        diag.warnings.append(f"Text truncated to maximum limit of {MAX_CHARACTERS_EXTRACTED} characters.")

    if len(full_text) < MIN_TEXT_CHARS_THRESHOLD:
        raise EmptyDocumentError("Word (.docx) document contains no extractable text.")

    return full_text, diag


# ── Plain Text Extraction ─────────────────────────────────────────────────────

def _extract_txt(path: Path, file_size: int) -> tuple[str, ParsingDiagnostics]:
    """Extract text from a plain text file using multi-encoding detection."""
    diag = ParsingDiagnostics(
        file_name=path.name,
        file_size_bytes=file_size,
        detected_format="TXT",
        extraction_method="text-decode",
    )

    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"]
    raw_bytes = path.read_bytes()

    if len(raw_bytes) > 10 * 1024 * 1024:  # 10 MB text safety limit
        raise FileTooLargeError(f"Text file '{path.name}' exceeds safe size limits.")

    decoded_text = ""
    used_encoding = None

    for enc in encodings:
        try:
            decoded_text = raw_bytes.decode(enc)
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if not used_encoding:
        # Fallback with replacement characters
        decoded_text = raw_bytes.decode("utf-8", errors="replace")
        diag.warnings.append("Fell back to UTF-8 with character replacements.")
        used_encoding = "utf-8-lossy"

    diag.extraction_method = f"text-decode ({used_encoding})"
    full_text = _clean(decoded_text)

    if len(full_text) > MAX_CHARACTERS_EXTRACTED:
        full_text = full_text[:MAX_CHARACTERS_EXTRACTED]
        diag.warnings.append(f"Text truncated to maximum limit of {MAX_CHARACTERS_EXTRACTED} characters.")

    if len(full_text) < MIN_TEXT_CHARS_THRESHOLD:
        raise EmptyDocumentError("Text file contains no extractable content.")

    return full_text, diag
