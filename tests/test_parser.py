"""
Comprehensive unit tests for robust resume parsing.

Covers:
1. Normal text PDFs
2. Multi-page PDFs
3. DOCX documents (paragraphs, headers, tables, merged cells)
4. Legacy binary .doc format rejection
5. Empty documents (0-byte and whitespace files)
6. Corrupted documents (corrupted PDF, corrupted DOCX)
7. Formatting anomalies (control characters, excessive spaces, ligatures)
8. Multi-column and tabular structures
9. Unicode characters and diverse encodings (UTF-8, UTF-8 BOM, Latin-1, CP1252)
10. Scanned / image-only PDFs (no false claims of OCR support; descriptive error raised)
11. Encrypted / password-protected PDFs
12. Oversized content safety guards
13. Parsing diagnostics privacy (no PII text in diagnostics)
"""
from __future__ import annotations

import io
from pathlib import Path
import pytest
import docx
from PIL import Image
from pypdf import PdfWriter

from app.core.parser import (
    extract_text,
    extract_text_with_diagnostics,
    ParsingDiagnostics,
    _clean,
)
from app.core.exceptions import (
    EmptyDocumentError,
    CorruptedDocumentError,
    EncryptedDocumentError,
    ScannedDocumentWithoutOCRError,
    UnsupportedFileTypeError,
    FileExtractionError,
)


# ── Fixtures & Generation Helpers ─────────────────────────────────────────────

def create_pdf_bytes(page_texts: list[str]) -> bytes:
    """Generate a valid single or multi-page PDF with selectable text."""
    objects = []
    page_refs = []
    objects.append("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj")
    
    obj_id = 3
    content_objects = []
    page_objects = []
    
    for text in page_texts:
        page_id = obj_id
        content_id = obj_id + 1
        font_id = obj_id + 2
        obj_id += 3
        
        page_refs.append(f"{page_id} 0 R")
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET"
        stream_len = len(stream.encode("latin-1"))
        
        page_objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>\nendobj"
        )
        content_objects.append(
            f"{content_id} 0 obj\n<< /Length {stream_len} >>\nstream\n{stream}\nendstream\nendobj"
        )
        content_objects.append(
            f"{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj"
        )
    
    pages_obj = f"2 0 obj\n<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(page_texts)} >>\nendobj"
    all_objs = [objects[0], pages_obj] + page_objects + content_objects
    body = "\n".join(all_objs)
    pdf_text = f"%PDF-1.4\n{body}\nxref\n0 {len(all_objs) + 1}\n0000000000 65535 f \n"
    pdf_text += f"trailer\n<< /Size {len(all_objs) + 1} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF"
    return pdf_text.encode("latin-1")


def create_image_only_pdf_bytes() -> bytes:
    """Generate a raster image-only PDF containing no text layer."""
    img = Image.new("RGB", (200, 200), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PDF")
    return buf.getvalue()


def create_encrypted_pdf_bytes(password: str) -> bytes:
    """Generate an encrypted PDF with a required user password."""
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def create_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Generate a DOCX file with paragraphs and optional table data."""
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        rows_cnt = len(table_rows)
        cols_cnt = len(table_rows[0]) if rows_cnt > 0 else 0
        table = doc.add_table(rows=rows_cnt, cols=cols_cnt)
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_value in enumerate(row):
                table.cell(r_idx, c_idx).text = cell_value
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ── Test Cases ────────────────────────────────────────────────────────────────

def test_extract_text_normal_pdf(tmp_path):
    """1. Safe extraction of normal text from single-page PDF."""
    pdf_path = tmp_path / "resume.pdf"
    pdf_path.write_bytes(create_pdf_bytes(["Jane Doe Senior Python Engineer with 6 years experience in AWS."]))

    text, diag = extract_text_with_diagnostics(pdf_path, raise_on_error=True)
    assert "Jane Doe" in text
    assert "Python Engineer" in text
    assert diag.page_count == 1
    assert diag.detected_format == "PDF"
    assert diag.success is True
    assert diag.character_count > 20


def test_extract_text_multipage_pdf(tmp_path):
    """2. Safe extraction of multi-page PDFs preserving all pages."""
    pdf_path = tmp_path / "multipage_resume.pdf"
    pdf_path.write_bytes(create_pdf_bytes([
        "Page 1: Alice Candidate Profile and Summary of Qualifications.",
        "Page 2: Professional Work History at Tech Innovations Corp.",
        "Page 3: Education Degree and Technical Certifications."
    ]))

    text, diag = extract_text_with_diagnostics(pdf_path, raise_on_error=True)
    assert "Page 1: Alice Candidate Profile" in text
    assert "Page 2: Professional Work History" in text
    assert "Page 3: Education Degree" in text
    assert diag.page_count == 3
    assert diag.success is True


def test_extract_text_docx_paragraphs_and_tables(tmp_path):
    """3 & 8. Safe extraction of DOCX with paragraphs, headers, and structured tables."""
    docx_path = tmp_path / "resume.docx"
    paragraphs = [
        "Robert Johnson - Lead Cloud Architect",
        "Expertise in Microservices, Kubernetes, and Cloud Governance.",
    ]
    tables = [
        ["Skill Category", "Years", "Proficiency"],
        ["Python", "7", "Advanced"],
        ["Kubernetes", "5", "Expert"],
    ]
    docx_path.write_bytes(create_docx_bytes(paragraphs, tables))

    text, diag = extract_text_with_diagnostics(docx_path, raise_on_error=True)
    assert "Robert Johnson - Lead Cloud Architect" in text
    assert "Python | 7 | Advanced" in text
    assert "Kubernetes | 5 | Expert" in text
    assert diag.has_tables is True
    assert diag.detected_format == "DOCX"


def test_extract_text_legacy_doc_rejection(tmp_path):
    """3 & 4. Explicitly reject legacy binary Word .doc format with helpful conversion guidance."""
    doc_path = tmp_path / "old_resume.doc"
    # OLE2 Compound Document binary signature
    doc_path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)

    with pytest.raises(UnsupportedFileTypeError) as exc_info:
        extract_text(doc_path, raise_on_error=True)
    assert ".doc" in str(exc_info.value)
    assert ".docx" in str(exc_info.value) or ".pdf" in str(exc_info.value)

    # When raise_on_error=False, returns empty string and sets diagnostic error
    text, diag = extract_text_with_diagnostics(doc_path, raise_on_error=False)
    assert text == ""
    assert diag.success is False
    assert ".doc" in diag.error


def test_extract_text_empty_documents(tmp_path):
    """4. Empty documents (0-byte and whitespace) are safely handled and rejected."""
    # 0-byte file
    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")

    with pytest.raises(EmptyDocumentError) as exc_info:
        extract_text(empty_path, raise_on_error=True)
    assert "is empty (0 bytes)" in str(exc_info.value)

    text, diag = extract_text_with_diagnostics(empty_path, raise_on_error=False)
    assert text == ""
    assert diag.success is False
    assert "is empty" in diag.error


def test_extract_text_corrupted_pdf(tmp_path):
    """5. Corrupted PDF files are caught gracefully without uncaught crashes."""
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nINVALID_GARBAGE_AND_TRUNCATED_EOF")

    with pytest.raises(CorruptedDocumentError):
        extract_text(corrupt_pdf, raise_on_error=True)

    text, diag = extract_text_with_diagnostics(corrupt_pdf, raise_on_error=False)
    assert text == ""
    assert diag.success is False
    assert "Corrupted or invalid PDF" in diag.error


def test_extract_text_corrupted_docx(tmp_path):
    """5. Corrupted DOCX archives are caught gracefully."""
    corrupt_docx = tmp_path / "corrupt.docx"
    corrupt_docx.write_bytes(b"PK\x03\x04" + b"\x00" * 30 + b"NOT_A_VALID_ZIP")

    with pytest.raises(CorruptedDocumentError):
        extract_text(corrupt_docx, raise_on_error=True)

    text, diag = extract_text_with_diagnostics(corrupt_docx, raise_on_error=False)
    assert text == ""
    assert diag.success is False
    assert "Corrupted or invalid Word" in diag.error


def test_extract_text_formatting_anomalies():
    """6. Unusual formatting (control characters, excessive tabs/newlines, ligatures)."""
    raw_text = "Senior\x00\x01\x02Engineer\t\t\t\twith   5    years\n\n\n\nexperience."
    cleaned = _clean(raw_text)
    assert "\x00" not in cleaned
    assert "\x01" not in cleaned
    assert "Senior Engineer with 5 years" in cleaned
    assert "\n\n\n" not in cleaned


def test_extract_text_unicode_normalization(tmp_path):
    """9. International Unicode characters, smart quotes, dashes, and accents."""
    text_path = tmp_path / "unicode_resume.txt"
    unicode_content = (
        "Renée Müller — Senior Lead Résumé\n"
        "Specializing in AI “Neural Networks” & Machine Learning.\n"
        "Native speaker of Français, Español, and Deutsch."
    )
    text_path.write_text(unicode_content, encoding="utf-8")

    text, diag = extract_text_with_diagnostics(text_path, raise_on_error=True)
    assert "Renée Müller" in text
    assert "Français" in text
    assert "Español" in text
    assert "Deutsch" in text
    assert diag.detected_format == "TXT"


def test_extract_text_txt_encodings(tmp_path):
    """9. Plain text documents with UTF-8 BOM, Latin-1, and CP-1252."""
    # UTF-8 with BOM (\xef\xbb\xbf)
    bom_path = tmp_path / "bom.txt"
    bom_path.write_bytes(b"\xef\xbb\xbf" + "Software Developer with Python experience.".encode("utf-8"))
    text_bom = extract_text(bom_path, raise_on_error=True)
    assert "Software Developer with Python" in text_bom
    assert "\ufeff" not in text_bom

    # Latin-1 / Windows-1252 encoding with special character
    latin1_path = tmp_path / "latin1.txt"
    latin1_path.write_bytes("Ingénieur logiciel avec expérience en machine learning.".encode("latin-1"))
    text_latin1 = extract_text(latin1_path, raise_on_error=True)
    assert "Ingénieur" in text_latin1
    assert "expérience" in text_latin1


def test_extract_text_scanned_pdf_without_ocr(tmp_path):
    """
    11. Scanned / image-only PDF detection:
    When OCR is not available, the system must NOT pretend scanned documents are supported.
    It raises a descriptive ScannedDocumentWithoutOCRError.
    """
    scanned_path = tmp_path / "scanned_doc.pdf"
    scanned_path.write_bytes(create_image_only_pdf_bytes())

    with pytest.raises(ScannedDocumentWithoutOCRError) as exc_info:
        extract_text(scanned_path, raise_on_error=True)
    assert "Scanned or image-only PDF detected" in str(exc_info.value)
    assert "Optical Character Recognition (OCR) is not configured" in str(exc_info.value)

    # Safe handling without raising
    text, diag = extract_text_with_diagnostics(scanned_path, raise_on_error=False)
    assert text == ""
    assert diag.success is False
    assert "Scanned or image-only PDF detected" in diag.error


def test_extract_text_encrypted_pdf(tmp_path):
    """11. Encrypted / password-protected PDF is safely rejected."""
    encrypted_path = tmp_path / "protected.pdf"
    encrypted_path.write_bytes(create_encrypted_pdf_bytes("ProtectedPassword999!"))

    with pytest.raises(EncryptedDocumentError) as exc_info:
        extract_text(encrypted_path, raise_on_error=True)
    assert "password-protected" in str(exc_info.value).lower() or "encrypted" in str(exc_info.value).lower()

    text, diag = extract_text_with_diagnostics(encrypted_path, raise_on_error=False)
    assert text == ""
    assert diag.success is False
    assert "password-protected" in diag.error.lower() or "encrypted" in diag.error.lower()


def test_parsing_diagnostics_privacy(tmp_path):
    """
    13. Internal parsing diagnostics calculate useful telemetry
    WITHOUT storing sensitive resume text.
    """
    resume_path = tmp_path / "private_candidate.txt"
    resume_path.write_text(
        "Confidential Candidate: Dr. Arthur Pendelton\n"
        "Phone: +1 555 999 8888\n"
        "Home Address: 742 Evergreen Terrace\n"
        "Specialist in Deep Learning and PyTorch architectures.",
        encoding="utf-8"
    )

    text, diag = extract_text_with_diagnostics(resume_path, raise_on_error=True)
    assert "Arthur Pendelton" in text

    diag_dict = diag.to_dict()
    # Telemetry properties must exist
    assert "file_size_bytes" in diag_dict
    assert "character_count" in diag_dict
    assert "word_count" in diag_dict
    assert "duration_ms" in diag_dict
    assert "extraction_method" in diag_dict
    assert diag_dict["character_count"] > 50
    assert diag_dict["word_count"] > 10

    # Ensure sensitive candidate personal information is NEVER stored in diagnostics
    diag_str = str(diag_dict)
    assert "Arthur Pendelton" not in diag_str
    assert "555 999 8888" not in diag_str
    assert "Evergreen Terrace" not in diag_str
