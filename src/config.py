"""
config.py - shared constants/paths for the project
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SAVED_MODELS_DIR = ROOT_DIR / "saved_models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

DATA_PATH = DATA_DIR / "pond_water_quality.csv"

FEATURE_COLUMNS = [
    "temperature_C",
    "pH",
    "dissolved_oxygen_mgL",
    "turbidity_NTU",
    "ammonia_mgL",
    "nitrate_mgL",
    "phosphate_mgL",
    "conductivity_uScm",
    "rainfall_mm",
    "water_level_cm",
]

REGRESSION_TARGET = "WQI"
CLASSIFICATION_TARGET = "quality_label"
CLASS_NAMES = ["Poor", "Moderate", "Good"]

RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

REGRESSOR_MODEL_PATH = SAVED_MODELS_DIR / "wqi_regressor.keras"
CLASSIFIER_MODEL_PATH = SAVED_MODELS_DIR / "quality_classifier.keras"
SCALER_PATH = SAVED_MODELS_DIR / "feature_scaler.pkl"
LABEL_ENCODER_PATH = SAVED_MODELS_DIR / "label_encoder.pkl"

for d in (DATA_DIR, SAVED_MODELS_DIR, OUTPUTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
