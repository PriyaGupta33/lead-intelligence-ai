"""Reusable lead scoring, model-driven explainability, and what-if analysis module."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    HIGH_POTENTIAL_MIN_SCORE,
    MEDIUM_POTENTIAL_MIN_SCORE,
    METADATA_PATH,
    MODEL_PATH,
    NEGATIVE_CLASS,
    NUMERIC_BOUNDS,
    NUMERIC_FEATURES,
    POSITIVE_CLASS,
    REQUIRED_API_FIELDS,
    VALID_FEE_STATUSES,
    VALID_INTEREST_LEVELS,
    VALID_YES_NO,
)


class LeadValidationError(ValueError):
    """Raised when an input enquiry payload fails schema or value validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


_CASE_MAP_YES_NO = {v.lower(): v for v in VALID_YES_NO}
_CASE_MAP_INTEREST = {v.lower(): v for v in VALID_INTEREST_LEVELS}
_CASE_MAP_FEE = {v.lower(): v for v in VALID_FEE_STATUSES}
_ALLOWED_INPUT_KEYS = set(ALL_FEATURES) | {"enquiry_id"}


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def validate_and_normalize_enquiry(
    payload: Any,
    category_catalog: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate an enquiry dictionary and return normalized record + unseen warnings.

    - Rejects non-dicts, missing required fields, wrong types, booleans in numeric
      fields, out-of-range numbers, invalid enum options, and unknown keys.
    - Safely converts omitted or None optional fields to np.nan for pipeline imputation.
    - Allows unseen valid strings for open categorical fields (course, source, location)
      while emitting a clear warning note.
    """
    if not isinstance(payload, dict):
        raise LeadValidationError(["Request payload must be a JSON object."])

    errors: list[str] = []
    warnings: list[str] = []

    unknown_keys = sorted(set(payload.keys()) - _ALLOWED_INPUT_KEYS)
    if unknown_keys:
        errors.append(f"Unsupported field(s): {', '.join(unknown_keys)}.")

    # Required string fields
    normalized: dict[str, Any] = {}
    for req in REQUIRED_API_FIELDS:
        if req not in payload or _is_missing(payload[req]):
            errors.append(f"'{req}' is required.")
        elif not isinstance(payload[req], str) or not payload[req].strip():
            errors.append(f"'{req}' must be a non-empty string.")
        else:
            val = payload[req].strip()
            normalized[req] = val
            if category_catalog and val not in category_catalog.get(req, []):
                warnings.append(f"Unseen {req} category '{val}' handled via fallback encoding.")

    # Optional open string field: location
    loc_raw = payload.get("location")
    if _is_missing(loc_raw):
        normalized["location"] = np.nan
    elif not isinstance(loc_raw, str) or not loc_raw.strip():
        errors.append("'location' must be a non-empty string when provided.")
    else:
        loc_val = loc_raw.strip()
        normalized["location"] = loc_val
        if category_catalog and loc_val not in category_catalog.get("location", []):
            warnings.append(f"Unseen location category '{loc_val}' handled via fallback encoding.")

    # Optional structured enum fields
    enum_specs = [
        ("student_interest_level", _CASE_MAP_INTEREST, VALID_INTEREST_LEVELS),
        ("counselling_attended", _CASE_MAP_YES_NO, VALID_YES_NO),
        ("demo_class_attended", _CASE_MAP_YES_NO, VALID_YES_NO),
        ("fee_discussion_status", _CASE_MAP_FEE, VALID_FEE_STATUSES),
    ]
    for field, case_map, valid_list in enum_specs:
        raw_val = payload.get(field)
        if _is_missing(raw_val):
            normalized[field] = np.nan
        elif not isinstance(raw_val, str) or raw_val.strip().lower() not in case_map:
            errors.append(f"'{field}' must be one of {valid_list} (or omitted/null).")
        else:
            normalized[field] = case_map[raw_val.strip().lower()]

    # Optional numeric fields
    int_only_fields = {"follow_ups", "enquiry_age_days"}
    for num_field in NUMERIC_FEATURES:
        raw_val = payload.get(num_field)
        low, high = NUMERIC_BOUNDS[num_field]
        if _is_missing(raw_val):
            normalized[num_field] = np.nan
            continue
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            errors.append(f"'{num_field}' must be a number between {low} and {high}.")
            continue
        if math.isnan(float(raw_val)) or math.isinf(float(raw_val)):
            errors.append(f"'{num_field}' must be a finite number.")
            continue
        if num_field in int_only_fields and isinstance(raw_val, float) and not raw_val.is_integer():
            errors.append(f"'{num_field}' must be a whole integer between {low} and {high}.")
            continue
        num_val = int(raw_val) if num_field in int_only_fields else float(raw_val)
        if num_val < low or num_val > high:
            errors.append(f"'{num_field}' must be between {low} and {high}.")
            continue
        normalized[num_field] = num_val

    if errors:
        raise LeadValidationError(errors)

    return normalized, warnings


class LeadScorer:
    """Loads the trained pipeline & metadata to score, explain, and run what-if analysis."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.pipeline = joblib.load(self.model_path)
        clf = self.pipeline.named_steps.get("classifier")
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.best_model_name: str = self.metadata["best_model_name"]
        self.threshold: float = float(self.metadata["best_threshold"])
        self.category_catalog: dict[str, list[str]] = self.metadata["category_catalog"]
        self.background_df = pd.DataFrame(self.metadata["explainability_background"])[ALL_FEATURES]

    @staticmethod
    def categorize_potential(lead_score: int) -> str:
        """Map 0-100 score to High, Medium, or Low potential."""
        if lead_score >= HIGH_POTENTIAL_MIN_SCORE:
            return "High"
        if lead_score >= MEDIUM_POTENTIAL_MIN_SCORE:
            return "Medium"
        return "Low"

    def _predict_probability(self, row_df: pd.DataFrame) -> float:
        prob = float(self.pipeline.predict_proba(row_df)[0, 1])
        return min(max(prob, 0.0), 1.0)

    def _compute_feature_contributions(
        self,
        row_df: pd.DataFrame,
        base_prob: float,
    ) -> list[dict[str, Any]]:
        """Compute exact model-based feature attributions via background perturbation.

        For each feature, replaces its value with the stratified training background
        distribution and measures `p(x) - E[p(x_{-i}, bg_i)]` using the actual trained
        pipeline. Evaluated in a single vectorized predict_proba batch.
        """
        n_bg = len(self.background_df)
        blocks = []
        for feat in ALL_FEATURES:
            block = pd.concat([row_df] * n_bg, ignore_index=True)
            block[feat] = self.background_df[feat].values
            blocks.append(block)

        all_cf_df = pd.concat(blocks, ignore_index=True)
        cf_probs = self.pipeline.predict_proba(all_cf_df)[:, 1]

        contributions: list[dict[str, Any]] = []
        raw_row = row_df.iloc[0].to_dict()
        for idx, feat in enumerate(ALL_FEATURES):
            start = idx * n_bg
            end = start + n_bg
            mean_cf_prob = float(np.mean(cf_probs[start:end]))
            delta = base_prob - mean_cf_prob
            contributions.append(
                {
                    "feature": feat,
                    "value": raw_row[feat],
                    "delta_prob": delta,
                    "abs_delta": abs(delta),
                }
            )
        return contributions

    @staticmethod
    def _format_reason(feature: str, value: Any, delta_prob: float) -> str:
        """Convert a feature's actual input value + model attribution into plain English."""
        pts = round(delta_prob * 100.0, 1)
        sign = "+" if pts >= 0 else ""
        pts_str = f"{sign}{pts:.1f} pts"

        if _is_missing(value):
            return f"{feature.replace('_', ' ').title()} was not provided (imputed; {pts_str})"

        if feature == "response_time_hours":
            hrs = float(value)
            if delta_prob >= 0:
                return f"Responded quickly ({hrs:.1f} hrs) ({pts_str})"
            return f"Slow initial response ({hrs:.1f} hrs) reduced score ({pts_str})"

        if feature == "counselling_attended":
            if value == "Yes":
                return f"Attended counselling session ({pts_str})"
            return f"Has not attended counselling yet ({pts_str})"

        if feature == "demo_class_attended":
            if value == "Yes":
                return f"Completed demo class ({pts_str})"
            return f"Demo class not yet attended ({pts_str})"

        if feature == "fee_discussion_status":
            if delta_prob >= 0:
                return f"Fee discussion status: {value} ({pts_str})"
            return f"Fee discussion '{value}' weighed down score ({pts_str})"

        if feature == "student_interest_level":
            if delta_prob >= 0:
                return f"{value} student interest level ({pts_str})"
            return f"{value} student interest level lowered score ({pts_str})"

        if feature == "follow_ups":
            cnt = int(value)
            if delta_prob >= 0:
                return f"Consistent counsellor follow-up ({cnt} touchpoints) ({pts_str})"
            if cnt == 0:
                return f"No follow-ups recorded yet ({pts_str})"
            return f"Follow-up count ({cnt}) indicates friction ({pts_str})"

        if feature == "enquiry_age_days":
            days = int(value)
            if delta_prob >= 0:
                return f"Recent active enquiry ({days} days old) ({pts_str})"
            return f"Aging enquiry ({days} days old) reduced score ({pts_str})"

        if feature == "source":
            if delta_prob >= 0:
                return f"High-intent acquisition source: {value} ({pts_str})"
            return f"Lower-converting source channel: {value} ({pts_str})"

        if feature == "course":
            if delta_prob >= 0:
                return f"Strong historical conversion in {value} ({pts_str})"
            return f"Lower historical conversion rate in {value} ({pts_str})"

        if feature == "location":
            if delta_prob >= 0:
                return f"Strong conversion market: {value} ({pts_str})"
            return f"Lower conversion trend in {value} ({pts_str})"

        return f"{feature}: {value} ({pts_str})"

    def _select_top_three_reasons(
        self,
        contributions: list[dict[str, Any]],
        lead_score: int,
    ) -> list[str]:
        """Select 3 most informative model-driven reasons aligned with the score."""
        non_missing = [c for c in contributions if not _is_missing(c["value"])]
        pool = non_missing if len(non_missing) >= 3 else contributions

        if lead_score >= MEDIUM_POTENTIAL_MIN_SCORE:
            positives = sorted(
                [c for c in pool if c["delta_prob"] > 0],
                key=lambda x: x["delta_prob"],
                reverse=True,
            )
            others = sorted(
                [c for c in pool if c["delta_prob"] <= 0],
                key=lambda x: x["abs_delta"],
                reverse=True,
            )
            ordered = positives + others
        else:
            negatives = sorted(
                [c for c in pool if c["delta_prob"] < 0],
                key=lambda x: x["delta_prob"],
            )
            others = sorted(
                [c for c in pool if c["delta_prob"] >= 0],
                key=lambda x: x["abs_delta"],
                reverse=True,
            )
            ordered = negatives + others

        top_three = ordered[:3]
        return [
            self._format_reason(c["feature"], c["value"], c["delta_prob"])
            for c in top_three
        ]

    @staticmethod
    def _recommend_next_action(normalized: dict[str, Any], potential: str) -> str:
        """Determine the best next counsellor action based on potential and pipeline stage."""
        counselling = normalized.get("counselling_attended")
        demo = normalized.get("demo_class_attended")
        fee_status = normalized.get("fee_discussion_status")
        resp_hrs = normalized.get("response_time_hours")
        follow_ups = normalized.get("follow_ups")

        if potential == "High":
            if fee_status == "Completed":
                return "Send admission enrollment link and confirm batch onboarding within 24 hours"
            if fee_status == "Requested Scholarship":
                return "Share eligible scholarship/EMI breakdown and schedule closing call"
            if demo != "Yes":
                return "Fast-track student into the next live demo class and prepare fee sheet"
            return "Schedule an admission follow-up to close fee discussion and reserve seat"

        if potential == "Medium":
            if not _is_missing(resp_hrs) and float(resp_hrs) > 12.0:
                return "Place an immediate personal callback to recover momentum and book counselling"
            if counselling != "Yes":
                return "Schedule a 1-on-1 academic counselling session with a senior advisor"
            if demo != "Yes":
                return "Invite lead to an upcoming interactive demo class and send reminder"
            return "Follow up with tailored batch options, outcomes, and transparent fee plan"

        # Low potential
        if not _is_missing(follow_ups) and int(follow_ups) >= 5:
            return "Move lead to automated WhatsApp/email nurture to preserve counsellor capacity"
        if demo != "Yes" and counselling != "Yes":
            return "Send self-serve course brochure and invite to a free weekend orientation webinar"
        return "Qualify budget/timeline on a brief check-in call before scheduling further touchpoints"

    def score_enquiry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate, score, and explain a single student enquiry."""
        normalized, warnings = validate_and_normalize_enquiry(
            payload, category_catalog=self.category_catalog
        )
        row_df = pd.DataFrame([normalized])[ALL_FEATURES]

        prob = self._predict_probability(row_df)
        lead_score = int(round(prob * 100))
        potential = self.categorize_potential(lead_score)
        contributions = self._compute_feature_contributions(row_df, prob)
        reasons = self._select_top_three_reasons(contributions, lead_score)
        recommended_action = self._recommend_next_action(normalized, potential)

        result: dict[str, Any] = {
            "lead_score": lead_score,
            "potential": potential,
            "reasons": reasons,
            "recommended_action": recommended_action,
            "predicted_probability": round(prob, 4),
            "predicted_label": POSITIVE_CLASS if prob >= self.threshold else NEGATIVE_CLASS,
            "threshold_used": self.threshold,
            "model_used": self.best_model_name,
        }
        if warnings:
            result["warnings"] = warnings
        return result

    def score_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score a list of enquiry payloads."""
        return [self.score_enquiry(item) for item in payloads]

    def what_if_analysis(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Simulate how changing response time or follow-ups shifts the model's score."""
        normalized, _ = validate_and_normalize_enquiry(
            payload, category_catalog=self.category_catalog
        )
        base_df = pd.DataFrame([normalized])[ALL_FEATURES]
        base_prob = self._predict_probability(base_df)
        base_score = int(round(base_prob * 100))

        response_scenarios = []
        for hrs in [0.5, 2.0, 6.0, 24.0, 48.0]:
            mod = dict(normalized)
            mod["response_time_hours"] = hrs
            mod_df = pd.DataFrame([mod])[ALL_FEATURES]
            p = self._predict_probability(mod_df)
            s = int(round(p * 100))
            response_scenarios.append(
                {
                    "response_time_hours": hrs,
                    "lead_score": s,
                    "potential": self.categorize_potential(s),
                    "score_delta": s - base_score,
                }
            )

        followup_scenarios = []
        for cnt in [0, 1, 2, 3, 5, 7]:
            mod = dict(normalized)
            mod["follow_ups"] = cnt
            mod_df = pd.DataFrame([mod])[ALL_FEATURES]
            p = self._predict_probability(mod_df)
            s = int(round(p * 100))
            followup_scenarios.append(
                {
                    "follow_ups": cnt,
                    "lead_score": s,
                    "potential": self.categorize_potential(s),
                    "score_delta": s - base_score,
                }
            )

        return {
            "baseline_lead_score": base_score,
            "baseline_potential": self.categorize_potential(base_score),
            "response_time_what_if": response_scenarios,
            "follow_ups_what_if": followup_scenarios,
            "disclaimer": (
                "Model-based sensitivity analysis only: shows how the trained ML model's "
                "predicted score responds when holding other features constant. This "
                "reflects learned statistical associations, not a guaranteed causal effect."
            ),
        }
