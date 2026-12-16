# Evaluation Report — AI-Powered Lead Scoring & Conversion Intelligence

## 1. Synthetic Dataset Disclosure & Generation Methodology

All data used in this project is **100% synthetic** (`data/enquiries.csv`, 2,000 rows, fixed `RANDOM_SEED = 42`). No real student records or PII are used.

### Data Generating Process (No Target Leakage)
1. **Pre-admission observables** (`course`, `source`, `location`, `response_time_hours`, `follow_ups`, `enquiry_age_days`, `student_interest_level`, `counselling_attended`, `demo_class_attended`, `fee_discussion_status`) are sampled using realistic coaching institute distributions and operational correlations.
2. **Latent conversion log-odds (`z`)** combines domain effects:
   - Counselling (`+0.85`), demo class (`+1.05`), and their interaction (`+0.30`)
   - Fee discussion progress (`Completed: +0.88`, `In Progress: +0.28`, `Requested Scholarship: -0.10`, `Not Started: -0.45`)
   - Student interest (`High: +0.72`, `Medium: 0.00`, `Low: -0.78`)
   - Response time decay (`-0.42 * ln(1 + response_time_hours)`)
   - Non-linear follow-up saturation (`+0.30 * min(follow_ups, 4) - 0.14 * max(follow_ups - 4, 0)`)
   - Enquiry age decay (`-0.024 * enquiry_age_days`), plus source, course, and market effects.
3. **Controlled non-determinism**: Unobserved family/student heterogeneity is modeled as `epsilon ~ Normal(0, 0.95^2)`, and `outcome` (`Joined` / `Not Joined`) is sampled via `Bernoulli(sigmoid(z + epsilon))`.
4. **Missingness**: ~1.5%–3.4% missing values are injected into `response_time_hours`, `location`, `student_interest_level`, and `fee_discussion_status` *after* outcome generation.

**Overall Dataset Split (Stratified 80/20):**
- Total: `2,000` rows (`781 Joined [39.05%]`, `1,219 Not Joined [60.95%]`)
- Training Set (`data/train.csv`): `1,600` rows (`625 Joined [39.06%]`, `975 Not Joined [60.94%]`, imbalance ratio `1.56:1`)
- Untouched Test Set (`data/test.csv`): `400` rows (`156 Joined [39.00%]`, `244 Not Joined [61.00%]`)

---

## 2. Training Cross-Validation & Leak-Free Threshold Selection

All preprocessing (`SimpleImputer` + `StandardScaler` for numeric features; `SimpleImputer(fill_value="Missing")` + `OneHotEncoder(handle_unknown="ignore")` for categorical features) was wrapped inside `sklearn.pipeline.Pipeline` and evaluated via **5-fold Stratified Cross-Validation** on `data/train.csv` only.

Classification thresholds were tuned strictly on 5-fold CV out-of-fold probabilities to maximize F1-score, preventing test-set leakage.

| Model | CV Tuned Threshold | CV PR-AUC | CV ROC-AUC | CV F1 | CV Accuracy | Weighted Selection Score |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.40 | 0.7425 | 0.8141 | 0.7012 | 0.7512 | 0.7626 |
| Decision Tree | 0.38 | 0.7020 | 0.7904 | 0.6830 | 0.7331 | 0.7357 |
| **Random Forest (Selected)** | **0.34** | **0.7482** | **0.8230** | **0.7140** | **0.7431** | **0.7707** |
| Gradient Boosting | 0.37 | 0.7322 | 0.8136 | 0.7018 | 0.7525 | 0.7589 |

---

## 3. Untouched Test-Set Evaluation (`n = 400`, `Joined = 156`)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | Misclass Cost / 100 Req |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-Class Baseline | N/A | 0.6100 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3900 | 0.3900 | $3,900.00 |
| Logistic Regression | 0.40 | 0.7475 | 0.6590 | 0.7308 | 0.6930 | 0.8324 | 0.7695 | 0.1606 | $1,109.00 |
| Decision Tree | 0.38 | 0.7400 | 0.6398 | 0.7628 | 0.6959 | 0.7977 | 0.7085 | 0.1737 | $992.00 |
| **Random Forest ★** | **0.34** | **0.7400** | **0.6313** | **0.8013** | **0.7062** | **0.8361** | **0.7635** | **0.1619** | **$848.00** |
| Gradient Boosting | 0.37 | 0.7350 | 0.6488 | 0.6987 | 0.6728 | 0.8235 | 0.7568 | 0.1655 | $1,234.00 |

### Why Random Forest Was Chosen (Business Criteria, Not Raw Accuracy)
Although Logistic Regression achieved `0.7475` accuracy (`+0.75%` over Random Forest's `0.7400`), **Random Forest** is the superior business choice:
1. **Highest Ranking Power (`ROC-AUC = 0.8361`) and Best F1 (`0.7062`)**: Better separates high-intent from low-intent leads across the 0–100 score range.
2. **Highest Admission Capture (`Recall = 0.8013`)**: Correctly identifies `125` out of `156` true enrollments (`TP=125, FN=31`), vs. `114` for Logistic Regression (`FN=42`).
3. **Lowest Business Misclassification Cost (`$848.00` vs. `$1,109.00` per 100 requests)**: Because missing a real enrollment (`FN`) costs far more than an extra follow-up (`FP`), Random Forest saves **`$261.00 / 100 requests`** over Logistic Regression and **`$3,052.00 / 100 requests`** over the Majority Baseline.

### Best Model Confusion Matrix (Random Forest, Test Set)
- **True Negatives (`TN`)**: `171`
- **False Positives (`FP`)**: `73`
- **False Negatives (`FN`)**: `31`
- **True Positives (`TP`)**: `125`

![ROC and PR Curves](reports/roc_pr_curves.png)
![Confusion Matrix](reports/confusion_matrix.png)

---

## 4. Global Explainability — Permutation Feature Importance (Test Set PR-AUC Drop)

| Rank | Feature | Mean PR-AUC Drop | Std Dev |
|---:|---|---:|---:|
| 1 | `demo_class_attended` | 0.13208 | 0.02946 |
| 2 | `counselling_attended` | 0.06716 | 0.02044 |
| 3 | `student_interest_level` | 0.03492 | 0.01257 |
| 4 | `response_time_hours` | 0.02276 | 0.00928 |
| 5 | `enquiry_age_days` | 0.01346 | 0.00274 |
| 6 | `source` | 0.00837 | 0.01064 |
| 7 | `fee_discussion_status` | 0.00732 | 0.00921 |
| 8 | `course` | 0.00280 | 0.00190 |
| 9 | `follow_ups` | 0.00010 | 0.00322 |
| 10 | `location` | -0.00057 | 0.00272 |

![Feature Importance](reports/feature_importance.png)

---

## 5. Prediction Cost & Business Cost Analysis (Per 100 Requests)

### A. Monetary API / Infrastructure Cost
- **API Cost per 100 requests**: **`$0.00`**
- Inference runs 100% locally via the serialized scikit-learn `RandomForestClassifier` pipeline (`57.81 ms` for a 100-row batch; `5,098.51 ms` for 100 sequential single-row calls). No paid external LLM or cloud ML APIs are called.
- *Scope note*: Server hosting, container orchestration, and electricity costs are excluded.

### B. Business Misclassification Cost
Explicit domain assumptions:
- **False Positive (`FP`) = `$4.00`**: Estimated wasted counsellor follow-up and demo coordination labor when a non-converting lead is flagged as `Joined`.
- **False Negative (`FN`) = `$100.00`**: Estimated missed net tuition contribution margin when a genuinely converting student is missed (`Not Joined` prediction).

Using test-set confusion matrix rates scaled to 100 requests:
- **Majority-Class Baseline**: `0 FP ($0.00) + 39.0 FN ($3,900.00) = $3,900.00 / 100 requests`
- **Random Forest (Selected)**: `18.25 FP ($73.00) + 7.75 FN ($775.00) = $848.00 / 100 requests`
- **Net Business Value**: **`$3,052.00` expected misclassification cost reduction per 100 scored enquiries** compared to the majority baseline.
