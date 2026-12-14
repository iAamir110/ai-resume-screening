# Model Card — Recruiter Decision Classifier

## Model Details
* **Model Name:** Explainable Resume Screening Classifier
* **Model Family:** Logistic Regression (L2 regularized, L-BFGS solver, $C=10.0$)
* **Model Version:** Trained and calibrated with scikit-learn pipeline (serialized to `model/artifacts/resume_screening_model.joblib`)
* **Pipeline Components:**
  1. `ColumnTransformer`:
     * Numeric features: `SimpleImputer(strategy='median')` followed by `StandardScaler()`. Outliers clipped using IQR bounds estimated solely from the training split.
     * Categorical features: `SimpleImputer(strategy='most_frequent')` followed by `OneHotEncoder(handle_unknown='ignore')`.
  2. `Classifier`: Calibrated Logistic Regression yielding calibrated $P(\text{Hire})$ probabilities.

---

## Intended Use
* **Primary Intended Use:** Academic and research demonstration of explainable and fairness-aware candidate ranking in human-in-the-loop HR screening workflows.
* **Intended Users:** HR recruiters, talent acquisition researchers, and academic evaluators.
* **Out-of-Scope Uses:** Autonomous hiring decisions without human review. The model is an assistive scoring signal (50% weight), not a sole decision maker.

---

## Training Data & Lineage
* **Primary Dataset:** `AI_Resume_Screening.csv` (1,000 synthetic rows).
  * Target variable: `Recruiter Decision` (`Hire` / `Reject`).
  * Features used:
    * `Years of Experience` (Numeric)
    * `Skills Count` (Numeric)
    * `Projects Count` (Numeric)
    * `Education` (Categorical: PhD, M.Tech, MBA, B.Tech, B.Sc)
    * `Job Role` (Categorical: AI Researcher, Data Scientist, Cybersecurity Analyst, Software Engineer)
    * `Certifications` (Categorical: AWS Certified, Google ML, Deep Learning Specialization, etc.)
  * **Leakage Prevention:** `AI Score (0-100)` perfectly correlates with recruiter decision in the synthetic source; it is **strictly excluded** from the classifier training feature set.
* **Auxiliary Datasets (Enrichment Only):**
  * `resume_data.csv` (9,544 rows), `jobss.csv` (500 rows), `UpdatedResumeDataSet.csv` (962 rows), `Resume.csv` (2,484 rows), and `training_data.csv` (853 rows) mined to compile the 400-skill vocabulary and taxonomy mappings.

---

## Performance & Evaluation Metrics

### Validation Set (100 rows — 81 Hire, 19 Reject)
* **Accuracy:** 0.9700
* **Precision:** 1.0000
* **Recall:** 0.9630
* **F1-Score:** 0.9811
* **ROC-AUC:** 1.0000

### Hold-out Test Set (201 rows — 163 Hire, 38 Reject)
* **Accuracy:** 0.9851
* **Precision:** 1.0000
* **Recall:** 0.9816
* **F1-Score:** 0.9907
* **ROC-AUC:** 0.9997

### Cross-Validation Comparison (5-fold CV ROC-AUC)
* **Logistic Regression:** 0.9976 (Selected)
* **Random Forest:** 0.9934
* **Gradient Boosting:** 0.9946

---

## Explainability (XAI)
* **Framework:** Local SHAP (SHapley Additive exPlanations) values computed on each inference row using a representative background sample.
* **Transparency:** Positive drivers (e.g. high skills count, relevant certifications) and negative drivers (e.g. experience gap) are surfaced per candidate alongside narrative summaries.

---

## Ethical & Fairness Considerations
* **PII Redaction:** Direct identifiers (names, emails, phones, addresses) are stripped before scoring.
* **Demographic Invariance:** Evaluated via counterfactual perturbation audits showing $0.0\text{ pt}$ score variance across identity variants.
* **Synthetic Data Warning:** The high test metrics reflect the structured nature of the synthetic source dataset. Real-world HR data exhibits substantially higher noise, ambiguity, and historical bias.
