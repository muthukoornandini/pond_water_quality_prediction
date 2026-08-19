"""
predict.py
----------
Run inference on new pond sensor readings using the trained models.

Usage examples:
    # Single reading via CLI flags
    python src/predict.py --temperature_C 27.5 --pH 7.1 --dissolved_oxygen_mgL 6.2 \
        --turbidity_NTU 18 --ammonia_mgL 0.3 --nitrate_mgL 3.2 --phosphate_mgL 0.12 \
        --conductivity_uScm 410 --rainfall_mm 5 --water_level_cm 130

    # Batch predictions from a CSV with the same feature columns
    python src/predict.py --csv path/to/new_readings.csv --out outputs/predictions.csv
"""

import argparse
import pandas as pd
from tensorflow import keras

from config import (
    REGRESSOR_MODEL_PATH, CLASSIFIER_MODEL_PATH, FEATURE_COLUMNS
)
from preprocess import load_scaler, load_label_encoder


def load_models():
    reg_model = keras.models.load_model(REGRESSOR_MODEL_PATH)
    clf_model = keras.models.load_model(CLASSIFIER_MODEL_PATH)
    scaler = load_scaler()
    label_encoder = load_label_encoder()
    return reg_model, clf_model, scaler, label_encoder


def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    reg_model, clf_model, scaler, label_encoder = load_models()

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    X = scaler.transform(df[FEATURE_COLUMNS].values)

    wqi_pred = reg_model.predict(X).flatten()
    class_probs = clf_model.predict(X)
    class_idx = class_probs.argmax(axis=1)
    class_labels = label_encoder.inverse_transform(class_idx)

    out = df.copy()
    out["predicted_WQI"] = wqi_pred.round(2)
    out["predicted_quality"] = class_labels
    out["quality_confidence"] = class_probs.max(axis=1).round(3)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Predict pond water quality (WQI + category).")
    p.add_argument("--csv", type=str, help="Path to CSV with feature columns for batch prediction.")
    p.add_argument("--out", type=str, default="outputs/predictions.csv", help="Where to save batch predictions CSV.")
    for col in FEATURE_COLUMNS:
        p.add_argument(f"--{col}", type=float, help=f"Value for {col} (single-reading mode).")
    return p.parse_args()


def main():
    args = parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        result = predict_df(df)
        result.to_csv(args.out, index=False)
        print(f"Saved {len(result)} predictions to {args.out}")
        print(result[["predicted_WQI", "predicted_quality", "quality_confidence"]].head())
    else:
        values = {col: getattr(args, col) for col in FEATURE_COLUMNS}
        if any(v is None for v in values.values()):
            missing = [k for k, v in values.items() if v is None]
            raise SystemExit(
                f"Provide either --csv OR all single-reading flags. Missing: {missing}"
            )
        df = pd.DataFrame([values])
        result = predict_df(df)
        row = result.iloc[0]
        print("\n=== Prediction ===")
        print(f"Predicted WQI       : {row['predicted_WQI']}")
        print(f"Predicted Quality   : {row['predicted_quality']}")
        print(f"Confidence          : {row['quality_confidence']}")


if __name__ == "__main__":
    main()
