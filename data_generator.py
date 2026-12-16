"""Reproducible synthetic dataset generator for coaching institute student enquiries.

DISCLAIMER:
This script generates 100% synthetic data for educational and engineering evaluation
purposes. No real student records or PII are used.

Outcome Generation Methodology (No Target Leakage / Non-Deterministic):
1. All observable pre-admission features (course, source, location, response time,
   follow-ups, interest level, counselling attendance, demo class attendance, fee
   discussion status, and enquiry age) are sampled using realistic domain
   correlations.
2. A latent conversion log-odds score `z` is computed from domain-grounded effects
   (e.g., faster response time, counselling/demo attendance, fee discussion progress,
   referral/walk-in intent, moderate follow-ups, and enquiry decay over time).
3. Unobserved student and family heterogeneity (budget constraints, competing offers,
   exam readiness, parent preferences) is modeled via Gaussian latent noise
   `epsilon ~ Normal(0, 0.95^2)`.
4. Conversion probability `p = sigmoid(z + epsilon)` is sampled via Bernoulli trial
   to yield `Joined` or `Not Joined`, ensuring realistic uncertainty and non-deterministic
   outcomes.
5. Small realistic missingness (~2-3%) is injected into optional operational fields
   after outcome generation to exercise missing-value imputation pipelines.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    DATASET_SIZE,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    RANDOM_SEED,
    RAW_DATA_PATH,
    VALID_COURSES,
    VALID_FEE_STATUSES,
    VALID_INTEREST_LEVELS,
    VALID_LOCATIONS,
    VALID_SOURCES,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_enquiries(
    n_samples: int = DATASET_SIZE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a reproducible synthetic dataset of coaching institute enquiries."""
    rng = np.random.default_rng(seed)

    course_probs = [0.24, 0.24, 0.16, 0.14, 0.10, 0.12]
    source_probs = [0.25, 0.22, 0.20, 0.15, 0.10, 0.08]
    location_probs = [0.20, 0.16, 0.14, 0.12, 0.11, 0.10, 0.09, 0.08]

    courses = rng.choice(VALID_COURSES, size=n_samples, p=course_probs)
    sources = rng.choice(VALID_SOURCES, size=n_samples, p=source_probs)
    locations = rng.choice(VALID_LOCATIONS, size=n_samples, p=location_probs)

    # Interest level varies realistically by acquisition source + randomness
    interest_levels = np.empty(n_samples, dtype=object)
    for i, src in enumerate(sources):
        if src in ("Referral", "Walk-in"):
            probs = [0.15, 0.42, 0.43]
        elif src in ("Website", "Google Ads"):
            probs = [0.24, 0.48, 0.28]
        else:
            probs = [0.36, 0.44, 0.20]
        interest_levels[i] = rng.choice(VALID_INTEREST_LEVELS, p=probs)

    # Response time in hours: right-skewed, faster for Walk-in / Referral
    base_log_mean = np.where(
        np.isin(sources, ["Walk-in", "Referral"]),
        0.95,
        np.where(sources == "Website", 1.50, 1.85),
    )
    response_time_hours = np.round(
        np.clip(rng.lognormal(mean=base_log_mean, sigma=0.95), 0.2, 96.0),
        1,
    )

    # Enquiry age in days (1 to 45 days)
    enquiry_age_days = rng.integers(1, 46, size=n_samples)

    # Follow-ups: 0 to 8, slightly higher when interest is Medium/High and age > 3
    follow_up_lambda = (
        1.4
        + np.where(interest_levels == "High", 1.1, np.where(interest_levels == "Medium", 0.5, -0.2))
        + np.minimum(enquiry_age_days / 15.0, 1.5)
    )
    follow_ups = np.clip(rng.poisson(lam=follow_up_lambda), 0, 8).astype(int)

    # Counselling attended: influenced by faster response, follow-ups, interest, walk-in
    counselling_logit = (
        -0.55
        - 0.28 * np.log1p(response_time_hours)
        + 0.22 * np.minimum(follow_ups, 4)
        + np.where(interest_levels == "High", 0.90, np.where(interest_levels == "Low", -0.80, 0.0))
        + np.where(sources == "Walk-in", 0.95, 0.0)
        + rng.normal(0.0, 0.60, size=n_samples)
    )
    counselling_attended = np.where(
        rng.random(n_samples) < _sigmoid(counselling_logit), "Yes", "No"
    )

    # Demo class attended: influenced by counselling, interest, response speed
    demo_logit = (
        -1.05
        + 1.05 * (counselling_attended == "Yes")
        - 0.18 * np.log1p(response_time_hours)
        + 0.14 * np.minimum(follow_ups, 4)
        + np.where(interest_levels == "High", 0.75, np.where(interest_levels == "Low", -0.70, 0.0))
        + rng.normal(0.0, 0.65, size=n_samples)
    )
    demo_class_attended = np.where(
        rng.random(n_samples) < _sigmoid(demo_logit), "Yes", "No"
    )

    # Fee discussion status: realistic progression after counselling/demo
    fee_status = np.empty(n_samples, dtype=object)
    for i in range(n_samples):
        if counselling_attended[i] == "Yes" and demo_class_attended[i] == "Yes":
            probs = [0.12, 0.33, 0.37, 0.18]
        elif counselling_attended[i] == "Yes" or demo_class_attended[i] == "Yes":
            probs = [0.28, 0.37, 0.20, 0.15]
        else:
            probs = [0.64, 0.22, 0.06, 0.08]
        fee_status[i] = rng.choice(VALID_FEE_STATUSES, p=probs)

    # Latent conversion log-odds (purely pre-admission features + controlled noise)
    course_effect = pd.Series(courses).map(
        {
            "Foundation (Class 9-10)": 0.20,
            "NEET UG": 0.10,
            "JEE Advanced": 0.05,
            "GATE CS": -0.05,
            "CAT MBA": -0.10,
            "UPSC CSE": -0.15,
        }
    ).to_numpy()

    source_effect = pd.Series(sources).map(
        {
            "Referral": 0.62,
            "Walk-in": 0.52,
            "Website": 0.15,
            "Google Ads": 0.00,
            "Education Fair": -0.12,
            "Instagram": -0.35,
        }
    ).to_numpy()

    location_effect = pd.Series(locations).map(
        {
            "Kota": 0.22,
            "Delhi NCR": 0.12,
            "Bengaluru": 0.05,
            "Mumbai": 0.05,
            "Pune": 0.00,
            "Jaipur": 0.02,
            "Lucknow": -0.08,
            "Patna": -0.10,
        }
    ).to_numpy()

    fee_effect = pd.Series(fee_status).map(
        {
            "Completed": 0.88,
            "In Progress": 0.28,
            "Requested Scholarship": -0.10,
            "Not Started": -0.45,
        }
    ).to_numpy()

    interest_effect = pd.Series(interest_levels).map(
        {"High": 0.72, "Medium": 0.00, "Low": -0.78}
    ).to_numpy()

    # Non-linear follow-up effect: helpful up to 4, slight fatigue beyond 4
    followup_effect = 0.30 * np.minimum(follow_ups, 4) - 0.14 * np.maximum(follow_ups - 4, 0)

    latent_z = (
        -1.35
        + 0.85 * (counselling_attended == "Yes")
        + 1.05 * (demo_class_attended == "Yes")
        + 0.30 * ((counselling_attended == "Yes") & (demo_class_attended == "Yes"))
        + fee_effect
        + interest_effect
        - 0.42 * np.log1p(response_time_hours)
        + followup_effect
        - 0.024 * enquiry_age_days
        + source_effect
        + course_effect
        + location_effect
    )

    # Unobserved real-world student factors (non-deterministic stochasticity)
    unobserved_noise = rng.normal(0.0, 0.95, size=n_samples)
    conversion_prob = _sigmoid(latent_z + unobserved_noise)
    outcomes = np.where(
        rng.random(n_samples) < conversion_prob, POSITIVE_CLASS, NEGATIVE_CLASS
    )

    df = pd.DataFrame(
        {
            "enquiry_id": [f"ENQ-{i:04d}" for i in range(1, n_samples + 1)],
            "course": courses,
            "source": sources,
            "location": locations,
            "response_time_hours": response_time_hours,
            "follow_ups": follow_ups,
            "enquiry_age_days": enquiry_age_days,
            "student_interest_level": interest_levels,
            "counselling_attended": counselling_attended,
            "demo_class_attended": demo_class_attended,
            "fee_discussion_status": fee_status,
            "outcome": outcomes,
        }
    )

    # Inject small realistic missingness (~2-3%) into optional operational fields
    missing_specs = {
        "response_time_hours": 0.030,
        "location": 0.020,
        "student_interest_level": 0.025,
        "fee_discussion_status": 0.025,
    }
    for col, rate in missing_specs.items():
        mask = rng.random(n_samples) < rate
        df.loc[mask, col] = np.nan

    return df


def save_dataset(df: pd.DataFrame, output_path: Path = RAW_DATA_PATH) -> Path:
    """Persist generated dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic coaching enquiries dataset.")
    parser.add_argument("--rows", type=int, default=DATASET_SIZE, help="Number of synthetic enquiries.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for reproducibility.")
    parser.add_argument("--output", type=Path, default=RAW_DATA_PATH, help="Output CSV path.")
    args = parser.parse_args()

    df = generate_synthetic_enquiries(n_samples=args.rows, seed=args.seed)
    saved_path = save_dataset(df, args.output)

    joined_count = int((df["outcome"] == POSITIVE_CLASS).sum())
    not_joined_count = int((df["outcome"] == NEGATIVE_CLASS).sum())
    conv_rate = joined_count / len(df) * 100.0

    print("=" * 64)
    print("SYNTHETIC DATASET GENERATED (100% Synthetic, Reproducible)")
    print("=" * 64)
    print(f"Saved to          : {saved_path}")
    print(f"Total rows        : {len(df)}")
    print(f"Seed              : {args.seed}")
    print(f"Joined            : {joined_count} ({conv_rate:.2f}%)")
    print(f"Not Joined        : {not_joined_count} ({100.0 - conv_rate:.2f}%)")
    print("Missing values    :")
    missing = df.isna().sum()
    for col, cnt in missing[missing > 0].items():
        print(f"  - {col}: {cnt} ({cnt / len(df) * 100:.2f}%)")
    print("=" * 64)


if __name__ == "__main__":
    main()
