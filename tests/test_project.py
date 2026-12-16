"""Comprehensive unit and integration tests for Lead Intelligence AI."""

from __future__ import annotations

import json
import unittest
import pandas as pd

from app import create_app
from config import (
    ALL_FEATURES,
    DATASET_SIZE,
    EVALUATION_RESULTS_PATH,
    METADATA_PATH,
    MODEL_PATH,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    RAW_DATA_PATH,
)
from data_generator import generate_synthetic_enquiries
from lead_scoring import LeadScorer, LeadValidationError


class TestDatasetAndArtifacts(unittest.TestCase):
    def test_reproducible_dataset_generation(self) -> None:
        df1 = generate_synthetic_enquiries(n_samples=200, seed=123)
        df2 = generate_synthetic_enquiries(n_samples=200, seed=123)
        pd.testing.assert_frame_equal(df1, df2)
        self.assertEqual(len(df1), 200)
        self.assertIn("enquiry_id", df1.columns)
        self.assertIn("outcome", df1.columns)
        self.assertTrue(set(df1["outcome"].unique()).issubset({POSITIVE_CLASS, NEGATIVE_CLASS}))

    def test_saved_dataset_and_artifacts_exist(self) -> None:
        self.assertTrue(RAW_DATA_PATH.exists())
        self.assertTrue(MODEL_PATH.exists())
        self.assertTrue(METADATA_PATH.exists())
        self.assertTrue(EVALUATION_RESULTS_PATH.exists())

        df = pd.read_csv(RAW_DATA_PATH)
        self.assertEqual(len(df), DATASET_SIZE)
        for col in ["enquiry_id", "outcome"] + ALL_FEATURES:
            self.assertIn(col, df.columns)

        with open(EVALUATION_RESULTS_PATH, "r", encoding="utf-8") as f:
            eval_res = json.load(f)
        self.assertIn("majority_baseline", eval_res)
        self.assertEqual(
            set(eval_res["models"].keys()),
            {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"},
        )


class TestLeadScorerAndExplainability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scorer = LeadScorer()

    def test_single_prediction_structure_and_reasons(self) -> None:
        sample = {
            "course": "JEE Advanced",
            "source": "Referral",
            "location": "Kota",
            "response_time_hours": 0.8,
            "follow_ups": 3,
            "enquiry_age_days": 3,
            "student_interest_level": "High",
            "counselling_attended": "Yes",
            "demo_class_attended": "Yes",
            "fee_discussion_status": "Completed",
        }
        res = self.scorer.score_enquiry(sample)
        self.assertGreaterEqual(res["lead_score"], 0)
        self.assertLessEqual(res["lead_score"], 100)
        self.assertIn(res["potential"], {"High", "Medium", "Low"})
        self.assertEqual(len(res["reasons"]), 3)
        self.assertTrue(all(isinstance(r, str) and len(r) > 5 for r in res["reasons"]))
        self.assertTrue(isinstance(res["recommended_action"], str) and len(res["recommended_action"]) > 5)

    def test_high_vs_low_intent_monotonic_ordering(self) -> None:
        high_lead = {
            "course": "NEET UG",
            "source": "Referral",
            "location": "Delhi NCR",
            "response_time_hours": 0.5,
            "follow_ups": 3,
            "enquiry_age_days": 2,
            "student_interest_level": "High",
            "counselling_attended": "Yes",
            "demo_class_attended": "Yes",
            "fee_discussion_status": "Completed",
        }
        low_lead = {
            "course": "UPSC CSE",
            "source": "Instagram",
            "location": "Patna",
            "response_time_hours": 60.0,
            "follow_ups": 0,
            "enquiry_age_days": 40,
            "student_interest_level": "Low",
            "counselling_attended": "No",
            "demo_class_attended": "No",
            "fee_discussion_status": "Not Started",
        }
        high_res = self.scorer.score_enquiry(high_lead)
        low_res = self.scorer.score_enquiry(low_lead)
        self.assertGreater(high_res["lead_score"], low_res["lead_score"])
        self.assertEqual(high_res["potential"], "High")
        self.assertEqual(low_res["potential"], "Low")

    def test_missing_optional_fields_and_unseen_categories(self) -> None:
        minimal = {
            "course": "Quantum Computing Bootcamp",
            "source": "Tech Podcast",
            "location": "Hyderabad",
        }
        res = self.scorer.score_enquiry(minimal)
        self.assertGreaterEqual(res["lead_score"], 0)
        self.assertLessEqual(res["lead_score"], 100)
        self.assertEqual(len(res["reasons"]), 3)
        self.assertIn("warnings", res)
        self.assertEqual(len(res["warnings"]), 3)

    def test_what_if_analysis_includes_disclaimer(self) -> None:
        sample = {
            "course": "CAT MBA",
            "source": "Website",
            "response_time_hours": 12.0,
            "follow_ups": 1,
            "counselling_attended": "Yes",
            "demo_class_attended": "No",
        }
        wi = self.scorer.what_if_analysis(sample)
        self.assertEqual(len(wi["response_time_what_if"]), 5)
        self.assertEqual(len(wi["follow_ups_what_if"]), 6)
        self.assertIn("not a guaranteed causal effect", wi["disclaimer"].lower())

    def test_invalid_inputs_rejected(self) -> None:
        invalid_cases = [
            {},  # missing required fields
            {"course": "", "source": "Website"},  # empty string
            {"course": "JEE Advanced", "source": "Website", "response_time_hours": -2},
            {"course": "JEE Advanced", "source": "Website", "follow_ups": 2.5},
            {"course": "JEE Advanced", "source": "Website", "follow_ups": True},
            {"course": "JEE Advanced", "source": "Website", "counselling_attended": "Maybe"},
            {"course": "JEE Advanced", "source": "Website", "unexpected_key": 99},
        ]
        for bad in invalid_cases:
            with self.assertRaises(LeadValidationError):
                self.scorer.score_enquiry(bad)


class TestFlaskAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])

    def test_score_endpoint_valid_and_what_if(self) -> None:
        payload = {
            "course": "NEET UG",
            "source": "Walk-in",
            "response_time_hours": 1.2,
            "follow_ups": 2,
            "counselling_attended": "Yes",
            "demo_class_attended": "Yes",
            "fee_discussion_status": "In Progress",
            "include_what_if": True,
        }
        resp = self.client.post("/score", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("lead_score", data)
        self.assertIn("potential", data)
        self.assertIn("reasons", data)
        self.assertIn("recommended_action", data)
        self.assertIn("what_if", data)

    def test_score_endpoint_invalid_returns_400(self) -> None:
        resp = self.client.post("/score", json={"course": "NEET UG", "response_time_hours": -5})
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertEqual(data["error"], "ValidationError")
        self.assertGreaterEqual(len(data["details"]), 2)

    def test_score_endpoint_malformed_json(self) -> None:
        resp = self.client.post("/score", data="{bad json", content_type="application/json")
        self.assertEqual(resp.status_code, 400)

    def test_batch_score_endpoint_valid_and_invalid(self) -> None:
        valid_batch = {
            "enquiries": [
                {"enquiry_id": "TEST-1", "course": "JEE Advanced", "source": "Referral", "demo_class_attended": "Yes"},
                {"enquiry_id": "TEST-2", "course": "New Course X", "source": "Website", "response_time_hours": None},
            ]
        }
        resp = self.client.post("/batch-score", json=valid_batch)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["summary"]["total_scored"], 2)
        self.assertEqual(len(data["predictions"]), 2)

        invalid_batch = {
            "enquiries": [
                {"course": "JEE Advanced", "source": "Website"},
                {"course": "JEE Advanced", "source": "Website", "follow_ups": -1},
            ]
        }
        resp_bad = self.client.post("/batch-score", json=invalid_batch)
        self.assertEqual(resp_bad.status_code, 400)
        self.assertEqual(resp_bad.get_json()["error"], "BatchValidationError")


if __name__ == "__main__":
    unittest.main()
