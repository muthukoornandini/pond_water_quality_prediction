"""
train.py
--------
Trains BOTH the WQI regressor and the quality classifier, saves the
best checkpoints + scaler/label encoder, and writes training-curve
plots to outputs/.

Usage:
    python src/train.py
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from config import (
    REGRESSOR_MODEL_PATH, CLASSIFIER_MODEL_PATH, OUTPUTS_DIR,
    CLASS_NAMES, RANDOM_SEED
)
from preprocess import prepare_all
from model import build_regressor, build_classifier

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def plot_history(history, keys, title, out_path):
    plt.figure(figsize=(7, 5))
    for k in keys:
        plt.plot(history.history[k], label=k)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def train_regressor(data):
    X_train, y_train, _ = data["train"]
    X_val, y_val, _ = data["val"]

    model = build_regressor(input_dim=X_train.shape[1])
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(str(REGRESSOR_MODEL_PATH), monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=32,
        callbacks=callbacks,
        verbose=2,
    )

    plot_history(history, ["loss", "val_loss"], "WQI Regressor - Loss (MSE)", OUTPUTS_DIR / "regressor_loss.png")
    plot_history(history, ["mae", "val_mae"], "WQI Regressor - MAE", OUTPUTS_DIR / "regressor_mae.png")
    return model, history


def train_classifier(data):
    X_train, _, y_train = data["train"]
    X_val, _, y_val = data["val"]

    model = build_classifier(input_dim=X_train.shape[1], num_classes=len(CLASS_NAMES))
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(str(CLASSIFIER_MODEL_PATH), monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=32,
        callbacks=callbacks,
        verbose=2,
    )

    plot_history(history, ["loss", "val_loss"], "Quality Classifier - Loss", OUTPUTS_DIR / "classifier_loss.png")
    plot_history(history, ["accuracy", "val_accuracy"], "Quality Classifier - Accuracy", OUTPUTS_DIR / "classifier_accuracy.png")
    return model, history


def main():
    print("Loading & preparing data...")
    data = prepare_all()

    print("\n=== Training WQI Regressor ===")
    reg_model, reg_history = train_regressor(data)

    print("\n=== Training Quality Classifier ===")
    clf_model, clf_history = train_classifier(data)

    # Quick summary saved to JSON
    summary = {
        "regressor_final_val_mae": float(min(reg_history.history["val_mae"])),
        "classifier_final_val_accuracy": float(max(clf_history.history["val_accuracy"])),
    }
    with open(OUTPUTS_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print(json.dumps(summary, indent=2))
    print(f"Models saved to: {REGRESSOR_MODEL_PATH}, {CLASSIFIER_MODEL_PATH}")
    print(f"Plots saved to:  {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
