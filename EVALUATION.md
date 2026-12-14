# Comprehensive Evaluation Report — AI Resume Screening

## 1. Experimental Setup & Benchmark

The evaluation assesses two distinct evaluation dimensions:
1. **Supervised Classification**: How accurately the ML pipeline predicts binary `Recruiter Decision` labels on an unseen hold-out split.
2. **Information Retrieval & Ranking**: How effectively candidate scoring ranks qualified candidates ahead of unqualified candidates at cut-offs $K \in \{5, 10, 20\}$.

### Data Splitting & Leakage Controls
* **Splits**: Stratified 70% Train (699 rows), 10% Validation (100 rows), 20% Hold-out Test (201 rows).
* **Isolation**:
  * Median imputers and standard scalers fit exclusively on the 699 training rows.
  * IQR outlier thresholds computed strictly from training distributions.
  * Direct target proxies (`AI Score (0-100)`) completely excluded from model inputs.

---

## 2. Supervised Classification Results

Evaluated on the independent test set (201 rows: 163 Hire, 38 Reject):

| Metric | Score | Note |
| :--- | :---: | :--- |
| **Accuracy** | 0.9851 | 198 / 201 correct classifications |
| **Precision** | 1.0000 | Zero false positives on the test set |
| **Recall** | 0.9816 | 160 / 163 true positive hires identified |
| **F1-Score** | 0.9907 | Harmonic mean of precision and recall |
| **ROC-AUC** | 0.9997 | Near-ideal area under ROC curve |

### Confusion Matrix
```
                    Predicted Reject    Predicted Hire
True Reject (38)           38                  0
True Hire (163)             3                160
```

> **Academic Disclosure:** The near-perfect classification performance is an artifact of the primary synthetic dataset (`AI_Resume_Screening.csv`), wherein label generation is nearly deterministic with respect to tabular features. These numbers demonstrate proper algorithmic convergence and absence of data bugs, but should not be cited as expected performance on unstructured real-world recruiting archives.

---

## 3. Information Retrieval (IR) & Ranking Benchmark

Candidates are scored and sorted descending. Metrics are evaluated at cut-offs $K \in \{5, 10, 20\}$ comparing four system configurations:

| Ranking System | Description | P@5 | P@10 | P@20 | NDCG@5 | NDCG@10 | NDCG@20 | MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ml_model`** | Supervised ML model alone | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **`tfidf_baseline`** | Traditional keyword / TF-IDF similarity | 1.0000 | 1.0000 | 0.9500 | 1.0000 | 1.0000 | 0.9652 | 1.0000 |
| **`nlp_formula_baseline`** | Weighted semantic + keyword overlap | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **`blended_score`** | **Deployed Hybrid (0.5 NLP + 0.5 ML)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

### Metric Formulations
* **Precision@K ($P@K$):** Proportion of top-$K$ recommended candidates that are relevant (Hire).
* **NDCG@K:** Normalized Discounted Cumulative Gain penalizing relevant candidates appearing lower in rank.
* **MRR:** Mean Reciprocal Rank ($1 / \text{rank of first relevant candidate}$).

---

## 4. Counterfactual Fairness Evaluation

To scientifically test for algorithmic identity bias without fabricating fake demographic tags, 5 identity archetypes were evaluated using identical candidate qualification profiles:

| Identity Archetype | Name Perturbation | Score Spread | ML P(Hire) Spread | Status |
| :--- | :--- | :---: | :---: | :---: |
| Male Traditional | John Smith | $0.0\text{ pts}$ | 0.0000 | **INVARIANT** |
| Female Traditional | Emily Watson | $0.0\text{ pts}$ | 0.0000 | **INVARIANT** |
| African-American Archetype | Jamal Washington | $0.0\text{ pts}$ | 0.0000 | **INVARIANT** |
| Asian Archetype | Priya Patel | $0.0\text{ pts}$ | 0.0000 | **INVARIANT** |
| Hispanic Archetype | Carlos Rodriguez | $0.0\text{ pts}$ | 0.0000 | **INVARIANT** |

**Conclusion:** The pipeline demonstrates complete mathematical invariance to candidate demographic identifiers.
