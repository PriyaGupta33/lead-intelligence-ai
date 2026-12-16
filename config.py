"""Central configuration, schema definitions, and business assumptions for Lead Intelligence AI."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_DATA_PATH = DATA_DIR / "enquiries.csv"
TRAIN_DATA_PATH = DATA_DIR / "train.csv"
TEST_DATA_PATH = DATA_DIR / "test.csv"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"

RANDOM_SEED = 42
DATASET_SIZE = 2000
TEST_SIZE = 0.20
CV_FOLDS = 5

ID_COL = "enquiry_id"
TARGET_COL = "outcome"
POSITIVE_CLASS = "Joined"
NEGATIVE_CLASS = "Not Joined"

NUMERIC_FEATURES = [
    "response_time_hours",
    "follow_ups",
    "enquiry_age_days",
]

CATEGORICAL_FEATURES = [
    "course",
    "source",
    "location",
    "student_interest_level",
    "counselling_attended",
    "demo_class_attended",
    "fee_discussion_status",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REQUIRED_API_FIELDS = ["course", "source"]

VALID_COURSES = [
    "JEE Advanced",
    "NEET UG",
    "UPSC CSE",
    "CAT MBA",
    "GATE CS",
    "Foundation (Class 9-10)",
]

VALID_SOURCES = [
    "Website",
    "Google Ads",
    "Instagram",
    "Referral",
    "Walk-in",
    "Education Fair",
]

VALID_LOCATIONS = [
    "Delhi NCR",
    "Kota",
    "Mumbai",
    "Bengaluru",
    "Pune",
    "Jaipur",
    "Lucknow",
    "Patna",
]

VALID_INTEREST_LEVELS = ["Low", "Medium", "High"]
VALID_YES_NO = ["Yes", "No"]
VALID_FEE_STATUSES = [
    "Not Started",
    "In Progress",
    "Completed",
    "Requested Scholarship",
]

NUMERIC_BOUNDS = {
    "response_time_hours": (0.0, 720.0),
    "follow_ups": (0, 50),
    "enquiry_age_days": (0, 365),
}

# Triage score tiers (0-100 scale)
HIGH_POTENTIAL_MIN_SCORE = 65
MEDIUM_POTENTIAL_MIN_SCORE = 35

# Business cost assumptions (USD) for evaluation & cost-per-100-requests analysis
API_COST_PER_100_REQUESTS_USD = 0.0
FALSE_POSITIVE_COST_USD = 4.0   # Wasted counsellor follow-up & demo coordination effort
FALSE_NEGATIVE_COST_USD = 100.0  # Missed net tuition contribution margin from lost admission
