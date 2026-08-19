"""
generate_synthetic_data.py
---------------------------
Generates a realistic SYNTHETIC pond water quality dataset for the
deep learning project. Replace this with your own sensor / IoT / lab
data (same column names) whenever you have real measurements.

Output: data/pond_water_quality.csv

Features:
    temperature_C       - Water temperature (Celsius)
    pH                  - pH level
    dissolved_oxygen_mgL- Dissolved Oxygen (mg/L)
    turbidity_NTU        - Turbidity (NTU)
    ammonia_mgL          - Ammonia (mg/L)
    nitrate_mgL          - Nitrate (mg/L)
    phosphate_mgL        - Phosphate (mg/L)
    conductivity_uScm    - Electrical conductivity (uS/cm)
    rainfall_mm          - Rainfall in last 24h (mm)
    water_level_cm       - Pond water level (cm)

Targets:
    WQI                  - Water Quality Index (0-100, higher = better) [regression]
    quality_label         - Good / Moderate / Poor                      [classification]
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_SAMPLES = 4000
START_DATE = "2023-01-01"

np.random.seed(RANDOM_SEED)


def generate_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    dates = pd.date_range(start=START_DATE, periods=n_samples, freq="6h")

    # Seasonal signal (day of year) drives temperature & rainfall patterns
    day_of_year = dates.dayofyear.values
    seasonal = np.sin(2 * np.pi * day_of_year / 365.0)

    temperature = 24 + 6 * seasonal + np.random.normal(0, 1.5, n_samples)
    temperature = np.clip(temperature, 10, 38)

    rainfall = np.clip(
        np.random.exponential(scale=2.0, size=n_samples) * (1 + 0.5 * (seasonal < 0)),
        0, 80
    )

    # Simulate periodic pollution / runoff / algal-bloom events at three
    # severity tiers (0 = none, 1 = moderate, 2 = severe) so the dataset
    # contains a realistic mix of Good / Moderate / Poor water quality.
    severity = np.random.choice([0, 1, 2], size=n_samples, p=[0.55, 0.30, 0.15])
    poll_mult = np.array([0.0, 1.0, 2.5])[severity]

    # Dissolved oxygen: inversely related to temperature, boosted a bit by
    # rainfall (aeration), depleted during pollution/algal events.
    dissolved_oxygen = (
        9.5 - 0.12 * (temperature - 24) + 0.02 * rainfall
        + np.random.normal(0, 0.6, n_samples)
        - poll_mult * np.random.uniform(0.8, 2.5, n_samples)
    )
    dissolved_oxygen = np.clip(dissolved_oxygen, 1.0, 14.0)

    pH = (
        7.5 + 0.15 * seasonal + np.random.normal(0, 0.35, n_samples)
        - poll_mult * np.random.uniform(0.0, 0.6, n_samples)
    )
    pH = np.clip(pH, 5.5, 9.5)

    # Turbidity rises sharply after rain and during pollution events
    turbidity = (
        6 + 2.5 * rainfall + np.random.normal(0, 6, n_samples)
        + poll_mult * np.random.uniform(15, 60, n_samples)
    )
    turbidity = np.clip(turbidity, 1, 300)

    ammonia = np.clip(
        0.1 + 0.01 * rainfall + np.random.gamma(shape=1.2, scale=0.15, size=n_samples)
        + poll_mult * np.random.uniform(0.2, 1.2, n_samples),
        0.0, 6.0
    )

    nitrate = np.clip(
        0.8 + 0.05 * rainfall + np.random.gamma(shape=1.8, scale=0.8, size=n_samples)
        + poll_mult * np.random.uniform(0.8, 5.0, n_samples),
        0.0, 30.0
    )

    phosphate = np.clip(
        0.05 + 0.01 * rainfall + np.random.gamma(shape=1.2, scale=0.08, size=n_samples)
        + poll_mult * np.random.uniform(0.0, 0.4, n_samples),
        0.0, 3.0
    )

    conductivity = np.clip(
        400 + 15 * seasonal + np.random.normal(0, 60, n_samples)
        + poll_mult * np.random.uniform(30, 200, n_samples),
        50, 1600
    )

    water_level = np.clip(
        120 + 0.9 * rainfall - 0.3 * (temperature - 24) + np.random.normal(0, 8, n_samples),
        20, 300
    )

    df = pd.DataFrame({
        "timestamp": dates,
        "temperature_C": temperature.round(2),
        "pH": pH.round(2),
        "dissolved_oxygen_mgL": dissolved_oxygen.round(2),
        "turbidity_NTU": turbidity.round(2),
        "ammonia_mgL": ammonia.round(3),
        "nitrate_mgL": nitrate.round(2),
        "phosphate_mgL": phosphate.round(3),
        "conductivity_uScm": conductivity.round(1),
        "rainfall_mm": rainfall.round(2),
        "water_level_cm": water_level.round(1),
    })

    df["WQI"] = compute_wqi(df)
    df["quality_label"] = df["WQI"].apply(label_from_wqi)

    # Inject a small amount of missing values to simulate real sensor gaps
    for col in ["turbidity_NTU", "ammonia_mgL", "conductivity_uScm"]:
        mask = np.random.rand(n_samples) < 0.01
        df.loc[mask, col] = np.nan

    return df


def compute_wqi(df: pd.DataFrame) -> np.ndarray:
    """
    A simplified, weighted Water Quality Index (0-100, higher = better),
    loosely inspired by standard WQI formulations (NSF-WQI style weighting).
    This gives our synthetic target a physically plausible structure for
    the model to learn.
    """
    do_score = np.clip(100 - np.abs(df["dissolved_oxygen_mgL"] - 8) * 10, 0, 100)
    ph_score = np.clip(100 - np.abs(df["pH"] - 7.2) * 30, 0, 100)
    turb_score = np.clip(100 - df["turbidity_NTU"].fillna(df["turbidity_NTU"].mean()) * 0.9, 0, 100)
    nh3_score = np.clip(100 - df["ammonia_mgL"].fillna(df["ammonia_mgL"].mean()) * 45, 0, 100)
    no3_score = np.clip(100 - df["nitrate_mgL"] * 4.5, 0, 100)
    cond_score = np.clip(100 - np.abs(df["conductivity_uScm"].fillna(df["conductivity_uScm"].mean()) - 400) * 0.07, 0, 100)

    weights = {
        "do": 0.28, "ph": 0.18, "turb": 0.16,
        "nh3": 0.18, "no3": 0.12, "cond": 0.08,
    }

    wqi = (
        weights["do"] * do_score +
        weights["ph"] * ph_score +
        weights["turb"] * turb_score +
        weights["nh3"] * nh3_score +
        weights["no3"] * no3_score +
        weights["cond"] * cond_score
    )
    wqi += np.random.normal(0, 3.0, len(df))  # measurement noise
    return np.clip(wqi, 0, 100).round(2)


def label_from_wqi(wqi: float) -> str:
    if wqi >= 70:
        return "Good"
    elif wqi >= 45:
        return "Moderate"
    else:
        return "Poor"


if __name__ == "__main__":
    df = generate_dataset()
    out_path = Path(__file__).parent / "pond_water_quality.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df["quality_label"].value_counts())
    print(df.describe().T)
