# SWYNEX-Document-model-limitations-and-retention-recommendations
Comprehensive technical analysis of SWYNEX document model limitations, schema constraints, and scalability bottlenecks, paired with actionable data retention recommendations, lifecycle policies, archival rules, and governance guidelines.

# SWYNEX Task 4: Document Model Limitations and Retention Recommendations

**Project:** Customer Churn (Simulated) — Curriculum V2 / Task 04  
**Author:** Dhiraj Vaidya (Intern ID: `SWX-2026-008948`)  
**Repository:** `SWYNEX-Document-model-limitations-and-retention-recommendations`  
**Status:** Complete & Validated (Synthetic Data Only)

---

## 1. Executive Summary
This repository completes Task 4 of the SWYNEX Data Science Internship by documenting a reproducible baseline churn model, its **confusion matrix**, **limitations and risks**, **targeted retention experiments**, and **three executed validation tests (`T01`–`T03`)**.

**Key takeaway:** On the held-out test set (`n = 40`), the baseline Logistic Regression model achieved **ROC-AUC = 0.4023** and **Recall = 25.0%**. Because it performs worse than random guessing on held-out synthetic records, it **must not** be used to automate real customer actions. Instead, this memo recommends controlled A/B retention experiments grounded in observed segment risk.

---

## 2. Repository Structure
```text
SWYNEX-Document-model-limitations-and-retention-recommendations/
├── README.md                        # Overview, setup, assumptions & reproduction steps
├── model_card_and_retention_memo.md # Detailed Model Card & Retention Memo
├── churn_analysis_and_validation.py # End-to-end reproducible Python script
├── practice-data.csv                # Original supplied input (160 synthetic rows, 6 fields)
├── data-dictionary.csv              # Original field definitions and units
├── validation-completed.csv         # Executed validation log (T01, T02, T03)
├── confusion_matrix.png             # Test-set confusion matrix chart (n = 40)
└── churn_by_contract.png            # Observed churn rate by contract type (n = 160)
```

---

## 3. Input Data & Assumptions
* **Source:** `practice-data.csv` (160 records, 6 fields: `customer_id`, `tenure_months`, `monthly_charge`, `tickets`, `contract`, `churn`). All data is **synthetic / fictional** for practice only.
* **Hygiene checks:** `0` missing values, `0` exact duplicate rows.
* **Anomaly noted:** Only **8 unique `customer_id` values** (`CUSTOMER-001` through `CUSTOMER-008`) appear repeated 20 times each with different attributes, preventing customer-level `GroupKFold` splitting.
* **Missing-value policy:** No missing values are silently imputed or dropped; `validate_input()` explicitly flags any nulls before modeling.

---

## 4. Confusion Matrix & Metrics (Held-Out Test Set, `n = 40`)
Baseline pipeline: Stratified 75/25 split (`random_state=42`), `StandardScaler` on numeric fields, `OneHotEncoder(drop='first')` on `contract`, and `LogisticRegression(class_weight='balanced')`.

| | Predicted: Stay (0) | Predicted: Churn (1) |
| :--- | :---: | :---: |
| **Actual: Stay (0)** | **20** (TN) | **12** (FP) |
| **Actual: Churn (1)** | **6** (FN) | **2** (TP) |

* **Accuracy:** `0.5500` (55.0%)
* **Precision (Churn):** `0.1429` (14.3%)
* **Recall (Churn):** `0.2500` (25.0%)
* **F1-Score (Churn):** `0.1818`
* **ROC-AUC:** `0.4023`

![Confusion Matrix](confusion_matrix.png)
![Observed Churn Rate by Contract Type](churn_by_contract.png)

---

## 5. Validation Evidence (`validation-completed.csv`)
| Test ID | Test Case | Status | Observed Output |
| :---: | :--- | :---: | :--- |
| **T01** | Normal input | **PASS** | `PASSED: Validated 5 record(s) with 0 missing values and 0 constraint violations.` |
| **T02** | Missing or empty input | **PASS** | `FLAGGED: Missing values detected (not silently replaced): {'tenure_months': 1}.` |
| **T03** | Constraint violation | **PASS** | `REJECTED: Constraint violation — tenure_months < 0; monthly_charge <= 0; Invalid contract type(s): ['BiAnnual'].` |

---

## 6. How to Reproduce
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python churn_analysis_and_validation.py
```
Running the script reads `practice-data.csv`, trains the baseline model, prints the confusion matrix and metrics, regenerates both charts, and writes `validation-completed.csv`.

<img width="900" height="600" alt="churn_by_contract" src="https://github.com/user-attachments/assets/d2c90272-d74e-47b1-ae7c-bed76ad6ae11" />
<img width="900" height="675" alt="confusion_matrix" src="https://github.com/user-attachments/assets/23dec826-9755-4329-b279-fc2875be3d15" />
