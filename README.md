# 🐟 Pond Water Quality Prediction — Deep Learning Project
## 🌊 Live Demo

🚀 **[Click here to open the Pond Water Quality Prediction App](https://pondwaterqualityprediction-qecje6d8fvzgoxcxnwevmi.streamlit.app/)**
Predicts pond water quality from sensor readings using two Keras/TensorFlow
neural networks:

1. **Regressor** — predicts a continuous **Water Quality Index (WQI, 0–100)**.
2. **Classifier** — predicts a **quality category**: `Good`, `Moderate`, `Poor`.

Both models are fully-connected (Dense) feed-forward networks with
BatchNorm + Dropout. An LSTM template for true time-series forecasting is
also included (`build_lstm_regressor` in `src/model.py`).

## Project Structure

```
pond_water_quality_prediction/
├── data/
│   ├── generate_synthetic_data.py   # creates a realistic synthetic dataset
│   └── pond_water_quality.csv       # generated dataset (4000 rows)
├── src/
│   ├── config.py                    # paths, feature/target column names
│   ├── preprocess.py                # cleaning, imputation, scaling, splits
│   ├── model.py                     # Keras model architectures
│   ├── train.py                     # trains both models, saves plots
│   ├── evaluate.py                  # test-set metrics + plots
│   └── predict.py                   # CLI inference (single or batch/CSV)
├── saved_models/                    # trained models + scaler + label encoder
├── outputs/                         # training curves, evaluation plots/JSON
├── requirements.txt
└── README.md
```

## Features Used

| Column | Description |
|---|---|
| `temperature_C` | Water temperature (°C) |
| `pH` | pH level |
| `dissolved_oxygen_mgL` | Dissolved oxygen (mg/L) |
| `turbidity_NTU` | Turbidity (NTU) |
| `ammonia_mgL` | Ammonia (mg/L) |
| `nitrate_mgL` | Nitrate (mg/L) |
| `phosphate_mgL` | Phosphate (mg/L) |
| `conductivity_uScm` | Electrical conductivity (µS/cm) |
| `rainfall_mm` | Rainfall in last 24h (mm) |
| `water_level_cm` | Pond water level (cm) |

Targets: `WQI` (regression) and `quality_label` (classification).

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) regenerate the synthetic dataset — one is already included
python data/generate_synthetic_data.py

# 3. Train both models
cd src
python train.py

# 4. Evaluate on the held-out test set
python evaluate.py

# 5. Run predictions
python predict.py --temperature_C 27.5 --pH 7.1 --dissolved_oxygen_mgL 6.2 \
    --turbidity_NTU 18 --ammonia_mgL 0.3 --nitrate_mgL 3.2 --phosphate_mgL 0.12 \
    --conductivity_uScm 410 --rainfall_mm 5 --water_level_cm 130

# or batch mode:
python predict.py --csv new_readings.csv --out ../outputs/predictions.csv
```

## Using Your Own Real Data

The synthetic dataset is a stand-in so the project runs end-to-end out of
the box. To use real pond/IoT sensor data:

1. Replace `data/pond_water_quality.csv` with your own CSV using the **same
   column names** listed above (add a `WQI` and/or `quality_label` column,
   or compute WQI yourself — see `compute_wqi()` in
   `generate_synthetic_data.py` for a reference formula you can adapt).
2. Re-run `python src/train.py`.

If you don't have a `quality_label`/`WQI` ground truth, you can derive one
using a standard formula (e.g., NSF-WQI, CCME-WQI) or your local regulatory
thresholds, then bucket it into categories.

## Adapting to Time-Series (LSTM) Forecasting

If your data is truly sequential (e.g., hourly IoT readings) and you want to
**forecast future** water quality rather than predict from the current
snapshot:

1. In `preprocess.py`, build sliding windows of `N` past timesteps per
   sample (e.g., last 24 readings → predict the next reading's WQI).
2. Use `build_lstm_regressor(timesteps, num_features)` from `src/model.py`
   instead of `build_regressor`.
3. Reshape your feature array to `(samples, timesteps, num_features)`
   before calling `.fit()`.

## Model Details

- **Architecture**: Dense(128) → BN → Dropout → Dense(64) → BN → Dropout →
  Dense(32) → Dropout → output layer.
- **Regressor loss**: MSE, metric: MAE.
- **Classifier loss**: sparse categorical cross-entropy, metric: accuracy.
- **Callbacks**: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
  (best `val_loss` saved automatically).
- **Scaling**: `StandardScaler` fit on the training split only, saved to
  `saved_models/feature_scaler.pkl` and reused at inference time.

## Outputs

After `train.py` and `evaluate.py`, check `outputs/` for:
- `regressor_loss.png`, `regressor_mae.png`
- `classifier_loss.png`, `classifier_accuracy.png`
- `regression_pred_vs_actual.png`
- `confusion_matrix.png`
- `training_summary.json`, `evaluation_results.json`

## Notes

- The included dataset is **synthetic** (generated with a physically
  plausible but fabricated formula) so you can run the full pipeline
  immediately. Metrics on it are not indicative of real-world performance —
  swap in real data for meaningful results.
- Random seed is fixed (`42`) throughout for reproducibility.
