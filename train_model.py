"""Training pipeline for coaching institute lead conversion prediction.

Implements:
- Stratified 80/20 train/test split (test set saved untouched for evaluation).
- Class imbalance analysis on the training set.
- Leakage-free ColumnTransformer preprocessing (median imputation + scaling for
  numeric features; constant 'Missing' imputation + OneHotEncoder(handle_unknown='ignore')
  for categorical features).
- 5-fold Stratified Cross-Validation comparing:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. Gradient Boosting
- Decision threshold selection strictly using 5-fold CV out-of-fold probabilities
  (never touching the held-out test set).
- Business-justified model selection using CV PR-AUC, ROC-AUC, F1, and calibration.
"""

from __future__ import annotations

import json
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import (
    ALL_FEATURES,
    API_COST_PER_100_REQUESTS_USD,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    DATA_DIR,
    FALSE_NEGATIVE_COST_USD,
    FALSE_POSITIVE_COST_USD,
    HIGH_POTENTIAL_MIN_SCORE,
    ID_COL,
    MEDIUM_POTENTIAL_MIN_SCORE,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    POSITIVE_CLASS,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)


def build_preprocessor() -> ColumnTransformer:
    """Create leakage-free preprocessing pipeline for numeric & categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_models(seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Return the four candidate classifiers required for comparison."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=seed,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=25,
            random_state=seed,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=9,
            min_samples_leaf=10,
            random_state=seed,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=160,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=seed,
        ),
    }


def select_optimal_threshold_cv(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, float]:
    """Select classification threshold maximizing F1 on CV out-of-fold predictions.

    Only training CV predictions are used, preventing any test-set leakage.
    """
    best_threshold = 0.50
    best_f1 = -1.0
    for thresh in np.arange(0.20, 0.81, 0.01):
        preds = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_threshold = float(round(thresh, 2))
    return best_threshold, best_f1


def compute_metrics_dict(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute binary classification and probability metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def train_and_select_model(
    data_path: str | bytes = RAW_DATA_PATH,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run stratified split, 5-fold CV, threshold tuning, model selection, and saving."""
    df = pd.read_csv(data_path)

    X = df[ALL_FEATURES].copy()
    y = (df[TARGET_COL] == POSITIVE_CLASS).astype(int).to_numpy()

    # Stratified train/test split; test set remains strictly untouched during CV/selection
    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=TEST_SIZE,
        stratify=y,
        random_state=seed,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    X_train = train_df[ALL_FEATURES].copy()
    y_train = (train_df[TARGET_COL] == POSITIVE_CLASS).astype(int).to_numpy()

    # Class imbalance analysis on training data
    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    imbalance_ratio = round(neg_count / max(pos_count, 1), 3)
    positive_rate = round(pos_count / len(y_train), 4)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    candidates = get_candidate_models(seed=seed)

    cv_results: dict[str, dict[str, Any]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        # Out-of-fold probabilities strictly on training set
        oof_probs = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        opt_threshold, _ = select_optimal_threshold_cv(y_train, oof_probs)
        metrics_tuned = compute_metrics_dict(y_train, oof_probs, opt_threshold)
        metrics_default = compute_metrics_dict(y_train, oof_probs, 0.50)

        # Composite selection score: prioritizes PR-AUC (imbalanced ranking),
        # ROC-AUC, F1 at tuned threshold, and calibrated probabilities (1 - Brier)
        selection_score = round(
            0.35 * metrics_tuned["pr_auc"]
            + 0.30 * metrics_tuned["roc_auc"]
            + 0.25 * metrics_tuned["f1"]
            + 0.10 * (1.0 - metrics_tuned["brier_score"]),
            4,
        )

        # Fit final pipeline on full training data (never on test set)
        pipeline.fit(X_train, y_train)
        trained_pipelines[model_name] = pipeline

        # Persist individual model for downstream test-set comparison in evaluate.py
        safe_slug = model_name.lower().replace(" ", "_")
        joblib.dump(pipeline, MODELS_DIR / f"{safe_slug}.joblib")

        cv_results[model_name] = {
            "tuned_threshold": opt_threshold,
            "cv_metrics_tuned": metrics_tuned,
            "cv_metrics_at_0_50": metrics_default,
            "selection_score": selection_score,
        }

    # Select best model strictly from training CV results
    best_model_name = max(
        cv_results.keys(),
        key=lambda name: cv_results[name]["selection_score"],
    )
    best_pipeline = trained_pipelines[best_model_name]
    best_threshold = cv_results[best_model_name]["tuned_threshold"]

    # Save best model artifact
    joblib.dump(best_pipeline, MODEL_PATH)

    # Save compact stratified background sample (for fast local perturbation explanations)
    bg_sample_df, _ = train_test_split(
        X_train,
        train_size=40,
        stratify=y_train,
        random_state=seed,
    )
    background_records = json.loads(bg_sample_df.to_json(orient="records"))

    # Save observed training category values & numeric medians for reference
    category_catalog = {
        col: sorted([str(v) for v in X_train[col].dropna().unique().tolist()])
        for col in CATEGORICAL_FEATURES
    }
    numeric_medians = {
        col: round(float(X_train[col].median()), 2) for col in NUMERIC_FEATURES
    }

    metadata = {
        "best_model_name": best_model_name,
        "best_threshold": best_threshold,
        "random_seed": seed,
        "cv_folds": CV_FOLDS,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "class_imbalance": {
            "positive_class": POSITIVE_CLASS,
            "positive_count": pos_count,
            "negative_count": neg_count,
            "positive_rate": positive_rate,
            "imbalance_ratio_neg_to_pos": imbalance_ratio,
        },
        "selection_criteria": (
            "Weighted CV OOF score: 0.35*PR-AUC + 0.30*ROC-AUC + 0.25*F1 + "
            "0.10*(1-Brier), prioritizing ranking quality under class imbalance, "
            "lead conversion recall/precision balance, and probability calibration "
            "for 0-100 lead scoring."
        ),
        "score_tiers": {
            "High": f">= {HIGH_POTENTIAL_MIN_SCORE}",
            "Medium": f"{MEDIUM_POTENTIAL_MIN_SCORE} - {HIGH_POTENTIAL_MIN_SCORE - 1}",
            "Low": f"< {MEDIUM_POTENTIAL_MIN_SCORE}",
        },
        "business_cost_assumptions": {
            "api_cost_per_100_requests_usd": API_COST_PER_100_REQUESTS_USD,
            "false_positive_cost_usd": FALSE_POSITIVE_COST_USD,
            "false_negative_cost_usd": FALSE_NEGATIVE_COST_USD,
            "note": "Local ML inference uses $0 paid APIs; hosting & electricity excluded.",
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "all": ALL_FEATURES,
        },
        "category_catalog": category_catalog,
        "numeric_medians": numeric_medians,
        "cv_results": cv_results,
        "explainability_background": background_records,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main() -> None:
    metadata = train_and_select_model()
    print("=" * 72)
    print("5-FOLD STRATIFIED CV TRAINING COMPLETE (NO TEST SET USED)")
    print("=" * 72)
    imb = metadata["class_imbalance"]
    print(
        f"Training samples: {metadata['train_size']} | "
        f"Joined: {imb['positive_count']} ({imb['positive_rate']*100:.2f}%) | "
        f"Imbalance ratio: {imb['imbalance_ratio_neg_to_pos']}:1"
    )
    print("-" * 72)
    for name, res in metadata["cv_results"].items():
        m = res["cv_metrics_tuned"]
        print(
            f"{name:20s} | Thresh={res['tuned_threshold']:.2f} | "
            f"PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"F1={m['f1']:.4f} | Acc={m['accuracy']:.4f} | Sel={res['selection_score']:.4f}"
        )
    print("-" * 72)
    print(f"Selected Best Model : {metadata['best_model_name']}")
    print(f"Tuned CV Threshold  : {metadata['best_threshold']:.2f}")
    print(f"Saved Model         : {MODEL_PATH}")
    print(f"Saved Metadata      : {METADATA_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
