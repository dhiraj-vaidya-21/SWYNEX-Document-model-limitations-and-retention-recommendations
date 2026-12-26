# Model Card & Retention Memo — Customer Churn (Simulated)

**Curriculum V2 / Task 04** | **Data Classification:** Synthetic Practice Data Only (`n = 160`)

---

## Part 1: Model Card

### 1.1 Model Details
* **Model Type:** `LogisticRegression(class_weight='balanced', random_state=42)`
* **Preprocessing:** `StandardScaler` (`tenure_months`, `monthly_charge`, `tickets`) + `OneHotEncoder(drop='first', handle_unknown='ignore')` (`contract`)
* **Split:** Stratified 75% train (`n = 120`) / 25% test (`n = 40`), `random_state=42`
* **Target Balance:** `128` Stay (`0`, 80.0%) vs. `32` Churn (`1`, 20.0%)
* **Intended Use:** Educational workflow demonstration for evaluating limitations and validation checks. **Not approved for production decisioning.**

### 1.2 Performance Summary (Test Set, `n = 40`)
| Metric | Value |
| :--- | :---: |
| True Negatives (TN) | 20 |
| False Positives (FP) | 12 |
| False Negatives (FN) | 6 |
| True Positives (TP) | 2 |
| Accuracy | 0.5500 |
| Precision (Churn) | 0.1429 |
| Recall (Churn) | 0.2500 |
| F1-Score (Churn) | 0.1818 |
| ROC-AUC | 0.4023 |

### 1.3 Key Limitations & Risks
1. **Near-random / inverted signal:** Test ROC-AUC (`0.4023`) is below `0.50`, meaning the model fails to separate churners from retained customers on unseen data.
2. **Small sample variance:** With only `160` total rows and `8` churners in the test set, a single misclassified customer changes recall by **12.5 percentage points**.
3. **Synthetic ID repetition:** Only `8` unique `customer_id` values (`CUSTOMER-001`–`CUSTOMER-008`) appear repeated `20` times each, ruling out realistic longitudinal modeling or `GroupKFold` splitting.
4. **Cost of errors:** `12` false positives risk wasting retention discounts on loyal users; `6` false negatives miss at-risk customers entirely.
5. **Unobserved variables:** Missing payment history, product usage frequency, NPS/CSAT sentiment, competitor pricing, and timestamps needed to detect seasonal or temporal drift.

---

## Part 2: Retention Memo (Targeted Retention Experiments)

Because individual churn scores are unreliable, retention actions should be run as **controlled A/B experiments** targeted at descriptive risk segments:

| Experiment | Target Segment | Hypothesis | Primary Metric | Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **1. Early-Tenure Onboarding** | `tenure_months < 18` | Churners average lower tenure (`25.7` vs. `31.6` months); structured check-ins reduce early drop-off. | 90-day retention rate | Support hours per customer |
| **2. High-Ticket Escalation** | `tickets >= 5` | Churners average more support tickets (`4.16` vs. `3.68`); priority resolution curbs frustration-driven churn. | 60-day churn rate & repeat tickets | Average handle time |
| **3. Quarterly-to-Annual Nudge** | `contract == 'Quarterly'` | Quarterly plans show the highest observed churn (`21.8%` vs. `18.5%` Annual); small loyalty perks encourage longer commitment. | Annual conversion & 6-month retention | Net revenue per user (no over-discounting) |
