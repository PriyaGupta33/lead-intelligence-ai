"""Evaluation script for comparing all trained models on the untouched test set.

Evaluates:
- Majority-class baseline
- Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting
  using thresholds selected strictly during 5-fold training CV.
- Untouched test-set metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC,
  Brier Score, and Confusion Matrix.
- Permutation feature importance on the best model.
- Business cost analysis per 100 requests (monetary API cost vs. business
  misclassification cost).
- Static plots in `reports/` and structured JSON in `models/evaluation_results.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import (
    ALL_FEATURES,
    API_COST_PER_100_REQUESTS_USD,
    EVALUATION_RESULTS_PATH,
    FALSE_NEGATIVE_COST_USD,
    FALSE_POSITIVE_COST_USD,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    POSITIVE_CLASS,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET_COL,
    TEST_DATA_PATH,
)


def compute_business_cost_per_100(
    tn: int, fp: int, fn: int, tp: int
) -> dict[str, float]:
    """Compute expected misclassification cost per 100 requests."""
    total = max(tn + fp + fn + tp, 1)
    fp_rate = fp / total
    fn_rate = fn / total
    fp_cost_100 = round(100.0 * fp_rate * FALSE_POSITIVE_COST_USD, 2)
    fn_cost_100 = round(100.0 * fn_rate * FALSE_NEGATIVE_COST_USD, 2)
    total_misclass_100 = round(fp_cost_100 + fn_cost_100, 2)
    return {
        "api_infrastructure_cost_per_100_usd": API_COST_PER_100_REQUESTS_USD,
        "fp_cost_per_100_usd": fp_cost_100,
        "fn_cost_per_100_usd": fn_cost_100,
        "total_misclassification_cost_per_100_usd": total_misclass_100,
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(v), 4) for v in x[idx]], [round(float(v), 4) for v in y[idx]]


def evaluate_all_models() -> dict[str, Any]:
    """Run full evaluation on the untouched test set and export artifacts."""
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    test_df = pd.read_csv(TEST_DATA_PATH)
    X_test = test_df[ALL_FEATURES].copy()
    y_test = (test_df[TARGET_COL] == POSITIVE_CLASS).astype(int).to_numpy()

    n_test = len(y_test)
    pos_rate = float(y_test.mean())

    # 1. Majority-class baseline (always predicts 0 = Not Joined)
    baseline_pred = np.zeros_like(y_test)
    baseline_prob = np.full(n_test, fill_value=0.0, dtype=float)
    b_tn, b_fp, b_fn, b_tp = confusion_matrix(y_test, baseline_pred, labels=[0, 1]).ravel()
    baseline_result = {
        "threshold": None,
        "accuracy": round(float(accuracy_score(y_test, baseline_pred)), 4),
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "roc_auc": 0.5,
        "pr_auc": round(pos_rate, 4),
        "brier_score": round(float(brier_score_loss(y_test, baseline_prob)), 4),
        "confusion_matrix": {"tn": int(b_tn), "fp": int(b_fp), "fn": int(b_fn), "tp": int(b_tp)},
        "business_cost": compute_business_cost_per_100(int(b_tn), int(b_fp), int(b_fn), int(b_tp)),
    }

    # 2. Evaluate all 4 candidate models on untouched test set
    test_results: dict[str, dict[str, Any]] = {}
    roc_curves: dict[str, dict[str, list[float]]] = {}
    pr_curves: dict[str, dict[str, list[float]]] = {}

    for model_name, cv_info in metadata["cv_results"].items():
        safe_slug = model_name.lower().replace(" ", "_")
        model_file = MODELS_DIR / f"{safe_slug}.joblib"
        pipeline = joblib.load(model_file)
        threshold = float(cv_info["tuned_threshold"])

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

        test_results[model_name] = {
            "threshold": threshold,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "business_cost": compute_business_cost_per_100(int(tn), int(fp), int(fn), int(tp)),
        }

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
        rec_ds, prec_ds = _downsample_curve(rec, prec)
        roc_curves[model_name] = {"fpr": fpr_ds, "tpr": tpr_ds}
        pr_curves[model_name] = {"recall": rec_ds, "precision": prec_ds}

    # 3. Permutation Feature Importance + Latency Benchmark for Best Model
    best_model_name = metadata["best_model_name"]
    best_pipeline = joblib.load(MODEL_PATH)

    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=15,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    feature_importance = [
        {
            "feature": feat,
            "importance_mean": round(float(perm.importances_mean[idx]), 5),
            "importance_std": round(float(perm.importances_std[idx]), 5),
        }
        for idx, feat in enumerate(ALL_FEATURES)
    ]
    feature_importance.sort(key=lambda item: item["importance_mean"], reverse=True)

    # Measure inference latency for 100 requests (single batch of 100 + 100 individual calls)
    sample_100 = X_test.iloc[:100].copy()
    t0 = time.perf_counter()
    _ = best_pipeline.predict_proba(sample_100)
    batch_100_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    single_rows = [X_test.iloc[[i % len(X_test)]] for i in range(100)]
    t1 = time.perf_counter()
    for row_df in single_rows:
        _ = best_pipeline.predict_proba(row_df)
    sequential_100_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    evaluation_payload = {
        "test_size": n_test,
        "test_positive_count": int(y_test.sum()),
        "test_negative_count": int(n_test - y_test.sum()),
        "test_positive_rate": round(pos_rate, 4),
        "best_model_name": best_model_name,
        "majority_baseline": baseline_result,
        "models": test_results,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "feature_importance": feature_importance,
        "latency_benchmark": {
            "batch_100_requests_ms": batch_100_ms,
            "sequential_100_requests_ms": sequential_100_ms,
        },
        "cost_assumptions": {
            "api_cost_per_100_requests_usd": API_COST_PER_100_REQUESTS_USD,
            "false_positive_cost_usd": FALSE_POSITIVE_COST_USD,
            "false_negative_cost_usd": FALSE_NEGATIVE_COST_USD,
            "excluded_costs": "Local compute hosting and electricity are excluded.",
        },
    }

    with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    _generate_report_charts(evaluation_payload)
    return evaluation_payload


def _generate_report_charts(eval_data: dict[str, Any]) -> None:
    """Create static PNG figures in `reports/` for documentation and offline review."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. ROC & PR curves side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, curve in eval_data["roc_curves"].items():
        auc_val = eval_data["models"][name]["roc_auc"]
        axes[0].plot(curve["fpr"], curve["tpr"], lw=2, label=f"{name} (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random (0.500)")
    axes[0].set_title("Test-Set ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)

    for name, curve in eval_data["pr_curves"].items():
        pr_val = eval_data["models"][name]["pr_auc"]
        axes[1].plot(curve["recall"], curve["precision"], lw=2, label=f"{name} (AP={pr_val:.3f})")
    base_rate = eval_data["test_positive_rate"]
    axes[1].axhline(base_rate, color="k", linestyle="--", lw=1, label=f"Baseline ({base_rate:.3f})")
    axes[1].set_title("Test-Set Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "roc_pr_curves.png", dpi=160)
    plt.close(fig)

    # 2. Confusion matrix for Best Model
    best_name = eval_data["best_model_name"]
    cm_dict = eval_data["models"][best_name]["confusion_matrix"]
    cm_arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: Not Joined", "Pred: Joined"],
        yticklabels=["Actual: Not Joined", "Actual: Joined"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_name} (Test Set)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 3. Permutation Feature Importance
    fi_df = pd.DataFrame(eval_data["feature_importance"]).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(fi_df["feature"], fi_df["importance_mean"], xerr=fi_df["importance_std"], color="#2563EB", alpha=0.88)
    ax.set_title(f"Permutation Feature Importance (PR-AUC Drop) — {best_name}")
    ax.set_xlabel("Mean Decrease in Average Precision")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)


def main() -> None:
    res = evaluate_all_models()
    print("=" * 84)
    print(f"UNTOUCHED TEST SET EVALUATION (n={res['test_size']}, Joined={res['test_positive_count']})")
    print("=" * 84)
    b = res["majority_baseline"]
    print(
        f"{'Majority Baseline':20s} | Thresh= N/A | Acc={b['accuracy']:.4f} | "
        f"Prec={b['precision']:.4f} | Rec={b['recall']:.4f} | F1={b['f1']:.4f} | "
        f"ROC={b['roc_auc']:.4f} | PR={b['pr_auc']:.4f} | "
        f"Cost/100=${b['business_cost']['total_misclassification_cost_per_100_usd']:.2f}"
    )
    print("-" * 84)
    for name, m in res["models"].items():
        tag = " *" if name == res["best_model_name"] else ""
        print(
            f"{name + tag:20s} | Thresh={m['threshold']:.2f} | Acc={m['accuracy']:.4f} | "
            f"Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | F1={m['f1']:.4f} | "
            f"ROC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | "
            f"Cost/100=${m['business_cost']['total_misclassification_cost_per_100_usd']:.2f}"
        )
    print("-" * 84)
    best_cm = res["models"][res["best_model_name"]]["confusion_matrix"]
    print(
        f"Best Model ({res['best_model_name']}) Confusion Matrix: "
        f"TN={best_cm['tn']}, FP={best_cm['fp']}, FN={best_cm['fn']}, TP={best_cm['tp']}"
    )
    print(
        f"Inference Latency (100 req): Batch={res['latency_benchmark']['batch_100_requests_ms']} ms | "
        f"Sequential={res['latency_benchmark']['sequential_100_requests_ms']} ms | "
        f"API Cost/100=${res['cost_assumptions']['api_cost_per_100_requests_usd']:.2f}"
    )
    print("=" * 84)


if __name__ == "__main__":
    main()
