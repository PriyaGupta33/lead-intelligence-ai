# 3–5 Minute Presentation Script — Lead Intelligence AI

**Target Duration:** ~4 minutes  
**Audience:** 4ARKS AI/ML Engineering Reviewers / Hiring Team

---

### 1. Problem & Business Context (0:00 – 0:40)
> "Hi everyone. Today I'm walking through **Lead Intelligence AI**, an end-to-end lead scoring and conversion intelligence system built from scratch for a coaching institute's admissions team.
>
> Coaching institutes receive hundreds of student enquiries across Google Ads, Instagram, website forms, referrals, and walk-ins. When counsellors treat every lead identically, high-intent students wait too long for a callback while counsellors burn hours chasing low-intent enquiries.
>
> This system solves that by scoring every enquiry from **0 to 100**, categorizing it into **High, Medium, or Low potential**, surfacing **three model-driven reasons** behind the score, and recommending the **next best action** for the counsellor—exposed via both a production-style Flask REST API and an interactive Streamlit SaaS dashboard."

---

### 2. Honest Synthetic Data & Zero-Leakage Design (0:40 – 1:25)
> "Because real student records aren't available here, I generated a **100% synthetic dataset of 2,000 enquiries** with a fixed random seed (`42`) in `data_generator.py`.
>
> Two engineering principles guided the data design:
> 1. **No target leakage and no deterministic shortcuts**: Outcomes (`Joined` at 39.05% vs `Not Joined` at 60.95%) are sampled from a logistic latent log-odds equation combining realistic domain drivers—response speed, counselling attendance, demo class completion, fee discussion progress, acquisition source, and non-linear follow-up saturation—*plus* calibrated Gaussian noise representing unobserved real-world factors like family budget or competing offers.
> 2. **Realistic operational messiness**: After generating outcomes, I injected ~2–3% missing values into fields like `response_time_hours` and `fee_discussion_status`, so the ML pipeline genuinely has to handle missing data."

---

### 3. Modeling Pipeline, Threshold Tuning & Business Selection (1:25 – 2:30)
> "On the modeling side, I did a stratified 80/20 split—1,600 training rows and 400 untouched test rows—and built a leakage-free `ColumnTransformer` inside scikit-learn `Pipeline`s: median imputation and scaling for numeric features, and `'Missing'` imputation plus `OneHotEncoder(handle_unknown='ignore')` for categoricals so unseen categories in production never crash the service.
>
> I compared four models using **5-fold Stratified Cross-Validation** on the training data: Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. Crucially, I tuned each model's binary classification threshold strictly on CV out-of-fold probabilities rather than peeking at the test set.
>
> On the untouched test set, the majority-class baseline gets 61.0% accuracy with 0% recall. Logistic Regression actually edged out Random Forest slightly on raw accuracy (`74.75%` vs `74.00%`), **but** I selected **Random Forest** based on business criteria: it achieved the highest **ROC-AUC (`0.8361`)**, highest **F1 (`0.7062`)**, and highest **Recall (`80.13%`)**—catching 125 of 156 true admissions. Under our documented cost assumptions—where missing an admission (`FN = $100`) costs 25x more than an extra follow-up (`FP = $4`)—Random Forest delivers the lowest misclassification cost at **`$848` per 100 requests**, versus `$1,109` for Logistic Regression and `$3,900` for the baseline."

---

### 4. Explainability, What-If Analysis, API & Dashboard (2:30 – 3:40)
> "A score alone isn't actionable for a counsellor, so `lead_scoring.py` computes **local model-driven attributions** for every enquiry by perturbing each feature against a stratified training background sample in a single vectorized batch. The top 3 reasons always reflect both the student's actual input values and the trained Random Forest's probability shifts—never random templates.
>
> I also included **What-If sensitivity analysis** showing how changing `response_time_hours` or `follow_ups` shifts the predicted score, along with an explicit disclaimer that this is model-based correlation sensitivity, not a guaranteed causal effect.
>
> Everything is wired into a **Flask API** (`/health`, `/score`, `/batch-score`) with strict schema validation—safely imputing omitted optional fields and unseen categories while rejecting invalid types or negative values with clean `400` errors—and a **4-tab Streamlit SaaS dashboard** covering Overview KPIs, Lead Explorer, Real-Time Lead Scoring with What-If charts, and Model Performance diagnostics."

---

### 5. Cost, Verification & Wrap-Up (3:40 – 4:15)
> "Finally, because inference runs locally in scikit-learn without paid external APIs, monetary API cost is **`$0.00` per 100 requests** (with hosting and electricity excluded), executing a 100-lead batch in ~58 milliseconds.
>
> All unit and integration tests—covering reproducibility, missing/unseen categories, invalid inputs, and Flask endpoints—pass. Thank you, and I'd be happy to walk through any part of the code or live dashboard."
