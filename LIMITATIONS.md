# System Limitations & Honest AI Disclosures

This document details the known limitations, scope constraints, and boundary conditions of the AI Resume Screening platform. In accordance with ethical machine learning and academic standards, these disclosures ensure users and evaluators do not make unfounded assumptions regarding system capabilities.

---

## 1. Machine Learning & Dataset Limitations

### 1.1 Synthetic Dataset Characteristics
* The primary modeling dataset (`AI_Resume_Screening.csv`) consists of **1,000 synthetically generated records**.
* The near-perfect classification scores ($F_1 \approx 0.99$, $\text{ROC-AUC} \approx 0.999$) are direct reflections of clean, algorithmic generation rules in the synthetic dataset.
* In real-world enterprise recruitment environments, candidate resumes contain colloquialisms, misspellings, varied typography, non-standard section headers, and subjective recruiter preferences, resulting in significantly lower real-world predictive accuracy.

### 1.2 Unstructured Text to Feature Gap
* The ML classifier was trained on structured tabular columns (`Years of Experience`, `Skills Count`, `Education`, `Job Role`).
* Because resumes are submitted as free-form unstructured text, the system uses heuristic extraction backed by mined taxonomies (`enrichment_lookup.json`). While these taxonomies improve feature extraction over simple regex, heuristic parsing can still miscount skills or misidentify job role titles that do not align with common patterns.

---

## 2. Fairness & Bias Disclosures

### 2.1 Bias Mitigation vs. Elimination
* **This system does NOT claim to eliminate hiring bias.**
* Algorithmic fairness in this system focuses on **identifier separation**, **PII redaction**, and **counterfactual score invariance**.
* Even though names, emails, phones, and gendered pronouns are scrubbed, latent proxy signals (such as graduating years indicating age, or specific regional educational institutions) may still exist in unstructured resume text.

### 2.2 Lack of Demographic Benchmark Labels
* The source dataset contains no demographic labels (gender, race, ethnicity, age).
* Group fairness metrics such as **Disparate Impact Ratio (80% Rule)** or **Equal Opportunity Difference** cannot be calculated on the base dataset without inventing synthetic demographic assignments. To maintain academic honesty, labels are not fabricated. A reproducible testing suite is provided for future benchmark datasets that include consented demographic labels.

---

## 3. Document Parsing & Format Limitations

### 3.1 Scanned and Image-Only PDFs
* The system parses text-searchable PDFs and DOCX files.
* **Scanned or raster image-only PDFs are NOT supported out-of-the-box unless external OCR software (Tesseract) is installed and configured on the host machine.**
* The parser actively detects image-only PDFs without a text layer and raises a clear `ScannedDocumentWithoutOCRError` rather than returning empty strings or fabricating extracted text.

### 3.2 Legacy Word `.doc` Files
* Word 97–2003 binary formats (`.doc`) are not supported due to security vulnerabilities and lack of modern XML structure. Users must save or convert them to modern `.docx` or `.pdf`.

### 3.3 Multi-column Layouts and Tables
* While `pypdf` layout-mode and `python-docx` tabular extractors capture table rows and multi-column text in logical reading blocks, complex graphic-heavy resumes (e.g. multi-layered infographics or multi-level nested tables) may suffer partial layout distortion.

---

## 4. Operational & Deployment Safeguards

* **File Size Caps:** Uploads are capped at $5\text{ MB}$ per file and $20\text{ files}$ per screening request to guard against memory exhaustion.
* **Document Length Bounds:** Document page counts are capped at 50 pages, and extracted text is truncated at 250,000 characters to prevent denial-of-service attempts.
* **Human-in-the-Loop Requirement:** This platform is designed strictly as an assistive ranking and explanation aid for HR professionals; it must never be deployed to autonomously reject candidates without human review.
