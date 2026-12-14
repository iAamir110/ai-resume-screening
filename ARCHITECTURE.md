# Architecture Documentation — AI Resume Screening Platform

## 1. System Overview

The **Explainable AI Resume Screening Platform** is a research and academic Final Year Project (FYP) that automates candidate ranking while maintaining rigorous fairness guarantees, transparent machine learning explanations, secure document handling, and database persistence.

The core philosophy separates direct identity markers from legitimate qualifications, scoring resumes through a dual-signal paradigm:
1. **Unsupervised Semantic & Keyword Fit (NLP)**: Sentence transformer embeddings + lexical overlap.
2. **Supervised Historical Alignment (ML)**: Trained tabular classifier predicting recruiter hire decisions based on structured resume signals.
3. **Model-Grounded XAI**: Local SHAP feature attributions, missing skills analysis, and human-readable narratives.

```
                           ┌────────────────────────┐
                           │   Resume Upload (UI)   │
                           │   (.pdf, .docx, .txt)  │
                           └───────────┬────────────┘
                                       │
                                       ▼
                           ┌────────────────────────┐
                           │  Streaming Validation  │
                           │  (MIME / Size / UUID)  │
                           └───────────┬────────────┘
                                       │
                                       ▼
                           ┌────────────────────────┐
                           │   Document Parser      │
                           │  (PyPDF / python-docx) │
                           └───────────┬────────────┘
                                       │
                                       ▼
                           ┌────────────────────────┐
                           │ PII Anonymizer Layer   │
                           │ (Redaction & CAND-ID)  │
                           └───────────┬────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
        ┌───────────────────────┐             ┌───────────────────────┐
        │  Semantic & NLP Match │             │  Feature Extraction   │
        │ (SentenceTransformer) │             │  (Enrichment Lookup)  │
        └───────────┬───────────┘             └───────────┬───────────┘
                    │                                     │
                    │         ┌───────────────────────┐   │
                    │         │ Supervised ML Model   │◄──┘
                    │         │ (Logistic Regression) │
                    │         └───────────┬───────────┘
                    │                     │
                    │                     ▼
                    │         ┌───────────────────────┐
                    │         │  SHAP Explainability  │
                    │         │ (Feature Attribution) │
                    │         └───────────┬───────────┘
                    │                     │
                    └──────────┬──────────┘
                               │
                               ▼
                   ┌─────────────────────────┐
                   │  Blended Final Scorer   │
                   │  50% NLP + 50% ML Model │
                   └───────────┬─────────────┘
                               │
                               ▼
                   ┌─────────────────────────┐
                   │ Candidate Ranker & DB   │
                   │ (SQLite / Persistence)  │
                   └─────────────────────────┘
```

---

## 2. Core Subsystems

### 2.1 Web & API Layer (`app/main.py`, `app/api/`)
* **Framework**: FastAPI with asynchronous endpoints, Jinja2 templating, and static asset streaming.
* **Authentication**: HTTP Basic Authentication (`verify_auth`) with bcrypt password hashing against the SQLite `users` table.
* **Security Controls**:
  * Cross-User Isolation: User A cannot inspect or export screening sessions created by User B.
  * Streaming Upload Protection: Chunked disk streaming aborts if file exceeds `MAX_FILE_SIZE_MB` (5 MB default).
  * Safe Storage: Uploaded files are assigned random hex UUIDs to eliminate path traversal vulnerabilities.
  * MIME Verification: Magic byte signatures (`%PDF`, `PK\x03\x04`) verified prior to file dispatch.

### 2.2 Document Parsing Engine (`app/core/parser.py`)
* **PDF Parser**: `pypdf` with `extraction_mode="layout"` preserving columns, tabular boundaries, and page reading orders.
* **Word Parser**: `python-docx` parsing body paragraphs, header sections, and tabular data with cell deduplication.
* **Plain Text**: Multi-encoding decoder (`utf-8`, `utf-8-sig` with BOM handling, `latin-1`, `cp1252`).
* **Format Boundaries**:
  * Scanned image-only PDFs: honest detection without OCR fabrication (`ScannedDocumentWithoutOCRError`).
  * Encrypted PDFs: rejected safely (`EncryptedDocumentError`).
  * Legacy `.doc` (Word 97–2003): detected via OLE2 signature and rejected with conversion instructions.
  * Empty / Corrupted: guarded against with `EmptyDocumentError` and `CorruptedDocumentError`.
* **Telemetry**: Non-PII telemetry collection via `ParsingDiagnostics` (duration, format, character count, page count).

### 2.3 Privacy & Fairness Layer (`app/core/anonymizer.py`, `app/ml/fairness.py`)
* **PII Redaction**: Regular expressions and heuristic token scrubbers remove candidate names, email addresses, phone numbers, postal addresses, personal web links, and honorifics.
* **Pronoun Normalization**: Gendered pronouns (`he`, `she`, `him`, `her`) mapped to gender-neutral equivalents (`they`, `them`).
* **Counterfactual Invariance**: The pipeline guarantees $0.0\text{ pt}$ score variance when evaluating candidate profiles perturbed solely by demographic archetypes.

### 2.4 Feature Extraction & Enrichment (`app/core/feature_extraction.py`, `app/ml/enrichment.py`)
* **Vocabulary Matching**: Maps unstructured resume text into canonical skills from a 400-term technical vocabulary.
* **Role Taxonomy**: 1,389 job title variants mapped onto 4 canonical target roles (`Software Engineer`, `Data Scientist`, `AI Researcher`, `Cybersecurity Analyst`).
* **Education Taxonomy**: 50 degree phrasings normalized onto standardized tiers (`B.Tech`, `B.Sc`, `M.Tech`, `MBA`, `PhD`).

### 2.5 Scoring, Ranking & Explainability (`app/core/scorer.py`, `app/core/ranker.py`, `app/ml/explainability.py`)
* **Score Composition**:
  $$\text{Final Score} = 0.50 \times \text{NLP Score} + 0.50 \times (\text{ML Hire Probability} \times 100)$$
* **NLP Component**:
  $$\text{NLP Score} = 0.55 \times \text{Semantic Sim} + 0.35 \times \text{Keyword Ratio} + 0.10 \times \text{Length Ratio}$$
* **SHAP Explainability**: Tree/Linear SHAP attribution calculates positive and negative feature drivers relative to training baseline distributions.
* **Skills Gap Analysis**: Identifies explicit matching versus missing required competencies.

### 2.6 Persistence Layer (`app/db/`)
* **Engine**: SQLAlchemy 2.0 ORM with SQLite backend (`hr_screening.db`).
* **Models**:
  * `User`: Credentials and user identification.
  * `Job`: Job title, description, and required qualifications.
  * `Candidate`: Internal identifier (`CAND-XXXX`) and optional contact metadata.
  * `Resume`: Sanitized text and secure filename references.
  * `ScreeningSession`: Grouping entity capturing model version, timestamp, and user owner.
  * `ScreeningResult`: Per-candidate scores, ranks, semantic metrics, and serialized JSON explanations.
