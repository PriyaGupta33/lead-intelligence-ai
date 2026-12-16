# 4ARKS — AI-Powered Lead Scoring & Conversion Intelligence

An end-to-end machine learning system, REST API, and SaaS-style Streamlit analytics dashboard that predicts whether coaching institute student enquiries will convert into admissions (`Joined` vs. `Not Joined`).

> **Synthetic Data Disclosure:** This project uses **100% synthetic data** (`2,000` records generated via `data_generator.py` with `RANDOM_SEED = 42`). No real student data or PII is used.

---

## 1. Problem Statement

Coaching institutes receive thousands of enquiries from website forms, paid ads, referrals, walk-ins, and education fairs. Without intelligent triage, admissions counsellors either respond too slowly to high-intent students or spend disproportionate time chasing low-intent leads.

**Lead Intelligence AI** equips admissions teams with:
- A calibrated **0–100 Lead Score** predicting admission likelihood.
- A clear **Potential Tier** (`High`, `Medium`, `Low`).
- **Three model-driven reasons** explaining why the lead received that score.
- A **Recommended Next Action** tailored to the lead's pipeline stage.
- **What-If Sensitivity Analysis** showing how response time or follow-ups affect the model's prediction (explicitly marked as model-based, non-causal).

---

## 2. System Architecture

```text
+-----------------------+       +-------------------------------+
|  data_generator.py    | ----> |  data/enquiries.csv (2,000)   |
|  (Seed=42, Stochastic)|       +---------------+---------------+
+-----------------------+                       |
                                                v (80/20 Stratified Split)
+-----------------------+       +-------------------------------+
|  train_model.py       | ----> |  models/best_model.joblib     |
|  5-Fold Stratified CV |       |  models/model_metadata.json   |
|  CV Threshold Tuning  |       +---------------+---------------+
+-----------------------+                       |
          |                                     v
          v                     +-------------------------------+
+-----------------------+       |  lead_scoring.py              |
|  evaluate.py          |       |  - Input validation           |
|  Untouched Test Eval  |       |  - Perturbation explainability|
|  Cost & ROC/PR Plots  |       |  - Action & What-If engine    |
+-----------------------+       +-------+---------------+-------+
                                        |               |
                        +---------------+               +---------------+
                        v                                               v
        +-------------------------------+               +-------------------------------+
        |  app.py (Flask REST API)      |               |  dashboard.py (Streamlit UI)  |
        |  GET  /health                 |               |  A. Overview KPIs & Charts    |
        |  POST /score                  |               |  B. Lead Explorer             |
        |  POST /batch-score            |               |  C. Score New Lead + What-If  |
        +-------------------------------+               |  D. Model Performance & Cost  |
                                                        +-------------------------------+
```

### Project Structure

```text
Lead_Intelligence_AI/
├── config.py                  # Paths, feature schema, bounds, business cost assumptions
├── data_generator.py          # Reproducible 2,000-row synthetic enquiry generator
├── train_model.py             # Stratified split, 5-fold CV, threshold tuning, model selection
├── evaluate.py                # Untouched test-set evaluation, plots, latency & cost analysis
├── lead_scoring.py            # Reusable scorer, validator, perturbation explanations, what-if
├── app.py                     # Flask REST API (/health, /score, /batch-score)
├── dashboard.py               # 4-tab SaaS-style Streamlit dashboard
├── evaluation_report.md       # Detailed ML & business evaluation report
├── demo_script.md             # 3–5 minute technical presentation script
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── enquiries.csv          # Full synthetic dataset (2,000 rows)
│   ├── train.csv              # Stratified training split (1,600 rows)
│   └── test.csv               # Untouched evaluation split (400 rows)
├── models/
│   ├── best_model.joblib      # Selected scikit-learn Pipeline (Random Forest)
│   ├── model_metadata.json    # CV results, threshold, catalog, explainability background
│   ├── evaluation_results.json# Test-set metrics, ROC/PR curves, permutation importance
│   └── *.joblib               # Saved candidate models for evaluation comparison
├── reports/
│   ├── roc_pr_curves.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── tests/
    └── test_project.py        # Unit & integration tests (dataset, scorer, Flask API)
```

---

## 3. Dataset Details

- **Rows:** `2,000` (`781 Joined [39.05%]`, `1,219 Not Joined [60.95%]`)
- **Mandatory Fields:** `enquiry_id`, `course`, `source`, `response_time_hours`, `follow_ups`, `location`, `outcome`
- **Additional Pre-Admission Features:** `enquiry_age_days`, `student_interest_level`, `counselling_attended`, `demo_class_attended`, `fee_discussion_status`
- **Outcome Generation:** Outcomes are generated stochastically using a domain-grounded latent log-odds equation plus unobserved Gaussian noise (`Normal(0, 0.95^2)`) passed through a sigmoid and sampled via Bernoulli trial—ensuring realistic uncertainty and zero target leakage. Small missingness (~1.5%–3.4%) is injected post-outcome into optional operational fields.

---

## 4. Installation (Windows PowerShell)

```powershell
# 1. Clone or open project directory
cd C:\Users\HP\OneDrive\Desktop\Lead_Intelligence_AI

# 2. (Optional) Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment configuration
Copy-Item .env.example .env
```

---

## 5. Running the Pipeline, API, and Dashboard

```powershell
# Step 1: Generate synthetic dataset (2,000 rows, seed=42)
python data_generator.py

# Step 2: Train 4 models with 5-fold Stratified CV & select best model
python train_model.py

# Step 3: Evaluate all models on untouched test set & compute business cost
python evaluate.py

# Step 4: Run automated test suite
python -m unittest discover -s tests -v

# Step 5: Start Flask API (Terminal 1)
python app.py

# Step 6: Start Streamlit Dashboard (Terminal 2)
streamlit run dashboard.py
```

### Streamlit Community Cloud Deployment

1. Main file path: `dashboard.py`
2. `requirements.txt` pins the exact ML dependency versions (`scikit-learn==1.8.0`, `numpy==2.3.5`, `scipy==1.16.3`, `joblib==1.5.3`, `pandas==2.3.3`) matching the serialized `.joblib` models.
3. Because Streamlit Community Cloud ignores `runtime.txt` and `.python-version`, select **Python 3.13** in **Advanced settings → Python version** when deploying (if an existing app is already running on Python 3.14, delete and redeploy it with Python 3.13 selected).

---

## 6. API Examples

### Health Check — `GET /health`
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/health" -Method Get
```

### Single Lead Score — `POST /score`
```powershell
$body = @{
    course = "JEE Advanced"
    source = "Referral"
    location = "Kota"
    response_time_hours = 0.8
    follow_ups = 3
    enquiry_age_days = 3
    student_interest_level = "High"
    counselling_attended = "Yes"
    demo_class_attended = "Yes"
    fee_discussion_status = "Completed"
    include_what_if = $true
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:5000/score" -Method Post -ContentType "application/json" -Body $body
```

Example response structure:
```json
{
  "lead_score": 88,
  "potential": "High",
  "reasons": [
    "Completed demo class (+17.8 pts)",
    "Attended counselling session (+10.5 pts)",
    "Fee discussion status: Completed (+6.4 pts)"
  ],
  "recommended_action": "Send admission enrollment link and confirm batch onboarding within 24 hours",
  "predicted_probability": 0.8796,
  "predicted_label": "Joined",
  "threshold_used": 0.34,
  "model_used": "Random Forest"
}
```

### Batch Scoring — `POST /batch-score`
```powershell
$batch = @{
    enquiries = @(
        @{ enquiry_id = "ENQ-9001"; course = "NEET UG"; source = "Walk-in"; counselling_attended = "Yes"; demo_class_attended = "Yes" },
        @{ enquiry_id = "ENQ-9002"; course = "CAT MBA"; source = "Instagram"; response_time_hours = 36.0; follow_ups = 0 }
    )
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Uri "http://127.0.0.1:5000/batch-score" -Method Post -ContentType "application/json" -Body $batch
```

---

## 7. Model Evaluation Summary (Untouched Test Set, `n = 400`)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Misclass Cost / 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-Class Baseline | N/A | 0.6100 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3900 | $3,900.00 |
| Logistic Regression | 0.40 | 0.7475 | 0.6590 | 0.7308 | 0.6930 | 0.8324 | 0.7695 | $1,109.00 |
| Decision Tree | 0.38 | 0.7400 | 0.6398 | 0.7628 | 0.6959 | 0.7977 | 0.7085 | $992.00 |
| **Random Forest ★** | **0.34** | **0.7400** | **0.6313** | **0.8013** | **0.7062** | **0.8361** | **0.7635** | **$848.00** |
| Gradient Boosting | 0.37 | 0.7350 | 0.6488 | 0.6987 | 0.6728 | 0.8235 | 0.7568 | $1,234.00 |

- **Monetary API Cost per 100 requests:** `$0.00` (local inference; hosting and electricity excluded).
- **Business Misclassification Cost Assumptions:** `FP = $4.00` (counsellor time), `FN = $100.00` (lost admission contribution). Random Forest reduces expected misclassification cost by **`$3,052.00 / 100 requests`** vs. the majority baseline.

See [evaluation_report.md](evaluation_report.md) for full details and plots.

---

## 8. Limitations

1. **Synthetic Data Distribution:** Relationships reflect domain assumptions rather than historical CRM logs from a live institute.
2. **Associational What-If Analysis:** Perturbing `response_time_hours` or `follow_ups` shows model sensitivity under ceteris paribus assumptions, not causal treatment effects.
3. **Static Snapshot Features:** Temporal interaction sequences (e.g., exact timestamps of multiple calls or counselor sentiment notes) are aggregated into static counts.
4. **No Automated Drift Monitoring:** Retraining is currently manual via `train_model.py`.

---

## 9. Future Improvements

- Train and recalibrate on real CRM conversion logs with time-based (temporal) train/test splits.
- Add probability calibration (`CalibratedClassifierCV` isotonic/sigmoid) and SHAP TreeExplainer comparison.
- Integrate NLP embeddings from counsellor call notes and WhatsApp enquiry transcripts.
- Add scheduled drift detection (PSI / PR-AUC degradation alerts) and CRM webhook integration.
