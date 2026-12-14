# Explainable AI Resume Screening Platform

An academic and research-oriented Final Year Project (FYP) providing transparent, fairness-aware, and model-grounded candidate resume screening for Human Resources teams.

The platform blends **unsupervised semantic NLP matching** (SentenceTransformers + lexical analysis) with a **supervised machine learning classifier** (Logistic Regression / Random Forest / Gradient Boosting trained on recruiter decision data), generating local **SHAP feature attributions**, missing skills diagnostics, and persistent screening sessions.

---

## Key Features

* **Dual-Signal Scoring**: Blends semantic sentence embeddings and keyword overlap (50%) with calibrated ML hire-probability predictions (50%).
* **Explainable AI (XAI)**: SHAP-based feature importance attributions, matched vs. missing skills analysis, and plain-language decision explanations.
* **Privacy & Fairness Guard**: Automated PII scrubbing (names, emails, phone numbers, addresses, gendered pronouns) guaranteeing $0.0\text{ pt}$ score variance under counterfactual demographic perturbations.
* **Robust Multi-Format Parsing**: Layout-aware extraction for `.pdf`, structured row/cell parsing for `.docx`, and multi-encoding decoding for `.txt`.
* **Persistent HR Workflow**: SQLite database storing jobs, candidates, resumes, screening sessions, rankings, and explanations across server restarts.
* **Role-Based Cross-User Isolation**: User-specific job and screening results access controls.
* **Production-Grade Controls**: Streaming upload file size limits, MIME magic byte validation, and UUID file renaming.

---

## System Requirements & Prerequisites

* **Python**: 3.10, 3.11, 3.12, or 3.14 (Virtual environment strongly recommended)
* **OS**: Linux, macOS, or Windows
* **Memory**: Minimum 4 GB RAM (to load Transformer models in memory)

---

## Installation & Setup

### 1. Clone & Set Up Virtual Environment

```bash
# Clone the repository
git clone https://github.com/your-username/ai-resume-screening.git
cd ai-resume-screening

# Create and activate virtual environment
# On Linux/macOS:
python3 -m venv .venv
source .venv/bin/activate

# On Windows (PowerShell):
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Environment Configuration

```bash
# Copy example configuration
cp .env.example .env

# (Optional) Adjust default settings in .env as needed
```

---

## Data Pipeline & Model Training

Before serving the web application, build the enrichment lookup, prepare data splits, and train the ML classifier:

```bash
# 1. Preprocess raw data and build enrichment taxonomies
python -m app.cli preprocess

# 2. Train the machine learning model
python -m app.cli train
```

---

## Running the Application

### Local Development Server

```bash
# Launch FastAPI via CLI
python -m app.cli serve --reload

# Or directly with Uvicorn:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser at **[http://localhost:8000](http://localhost:8000)**.

* **Default Admin Username:** `admin`
* **Default Admin Password:** `admin` (or configured via `API_PASSWORD` in `.env`)
* **Interactive API Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)

### Docker Deployment

```bash
# Build and run containerized application
docker compose up --build -d

# Verify container health
docker compose ps
```

---

## Running Tests

Run the complete test suite across all subsystems:

```bash
# Run all unit, regression, and integration tests
pytest -v

# Run specific test modules:
pytest tests/test_core.py -v                   # Core NLP matching & feature extraction
pytest tests/test_parser.py -v                 # Robust document parsing (.pdf, .docx, .txt)
pytest tests/test_api.py -v                    # HTTP endpoints & security validation
pytest tests/test_fairness.py -v               # Anonymization & counterfactual invariance
pytest tests/test_explainability.py -v         # SHAP attributions & explanation synthesis
pytest tests/test_persistence_workflow.py -v   # SQLite persistence & session restart
pytest tests/test_integration_workflow.py -v   # End-to-end user workflow
```

---

## Running ML & Fairness Evaluations

Generate reproducible benchmark reports:

```bash
# Generate full classification & ranking evaluation metrics
python -m app.cli evaluate

# Output reports written to:
# - reports/full_evaluation.md
# - reports/full_evaluation.json

# Run empirical fairness and counterfactual invariance audit
python -m app.cli audit-fairness

# Output reports written to:
# - reports/fairness_audit.md
# - reports/fairness_audit.json
```

---

## CLI Utilities

```bash
# Score a single resume against a job description
python -m app.cli score --resume path/to/resume.pdf --job path/to/job.txt

# Batch score an entire folder of resumes
python -m app.cli batch --dir path/to/resumes/ --job path/to/job.txt --output results.csv
```

---

## Documentation Index

* **[ARCHITECTURE.md](file:///e:/ai_resume_screening/ARCHITECTURE.md)**: System design, data flow diagrams, pipeline components, and database schemas.
* **[MODEL_CARD.md](file:///e:/ai_resume_screening/MODEL_CARD.md)**: Model architecture, hyperparameters, cross-validation metrics, and intended use.
* **[EVALUATION.md](file:///e:/ai_resume_screening/EVALUATION.md)**: Full classification benchmarks, information retrieval ($P@K$, $NDCG@K$, $MRR$) benchmarks, and confusion matrices.
* **[LIMITATIONS.md](file:///e:/ai_resume_screening/LIMITATIONS.md)**: Honest disclosure regarding synthetic dataset limits, parser edge cases, and ethical boundaries.

---

## Academic Attributions & Datasets

1. **`AI_Resume_Screening.csv`**: Primary synthetic tabular dataset used for supervised classifier training.
2. **`resume_data.csv`** & **`jobss.csv`**: Auxiliary corpora mined to create the technical skills vocabulary.
3. **`UpdatedResumeDataSet.csv`**, **`Resume.csv`**, & **`training_data.csv`**: Auxiliary corpora mined to compile job-role and education taxonomy maps.
4. **SentenceTransformers**: `all-MiniLM-L6-v2` licensed under Apache 2.0.
5. **SHAP**: Lundberg & Lee (NeurIPS 2017) Unified Approach to Interpreting Model Predictions.

---

## Ethical Disclosure & License

This project is developed for educational and research purposes as a university Final Year Project (FYP). It is distributed under the MIT License. It does **not** make claims of eliminating hiring discrimination; it implements active bias mitigation, identity separation, and transparent explanations to assist human recruiters.
