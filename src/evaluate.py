"""
evaluate.py
-----------
Loads the trained models and reports test-set metrics:
  - Regression: MAE, RMSE, R^2 (+ scatter plot of predicted vs actual)
  - Classification: accuracy, classification report, confusion matrix plot

Usage:
    python src/evaluate.py
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix, accuracy_score
)
from tensorflow import keras

from config import REGRESSOR_MODEL_PATH, CLASSIFIER_MODEL_PATH, OUTPUTS_DIR, CLASS_NAMES
from preprocess import prepare_all


def evaluate_regressor(model, X_test, y_test):
    preds = model.predict(X_test).flatten()
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n--- WQI Regression Results ---")
    print(f"MAE : {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R^2 : {r2:.3f}")

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.4, s=12)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    plt.plot(lims, lims, "r--", label="Ideal")
    plt.xlabel("Actual WQI")
    plt.ylabel("Predicted WQI")
    plt.title(f"WQI: Predicted vs Actual (R2={r2:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "regression_pred_vs_actual.png", dpi=140)
    plt.close()

    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2)}


def evaluate_classifier(model, X_test, y_test, class_names):
    probs = model.predict(X_test)
    preds = np.argmax(probs, axis=1)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_test, preds)

    print("\n--- Quality Classification Results ---")
    print(f"Accuracy: {acc:.3f}")
    print(classification_report(y_test, preds, target_names=class_names))

    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=140)
    plt.close()

    return {"accuracy": float(acc), "report": report}


def main():
    data = prepare_all()
    X_test, y_test_reg, y_test_clf = data["test"]

    reg_model = keras.models.load_model(REGRESSOR_MODEL_PATH)
    clf_model = keras.models.load_model(CLASSIFIER_MODEL_PATH)

    reg_results = evaluate_regressor(reg_model, X_test, y_test_reg)
    clf_results = evaluate_classifier(clf_model, X_test, y_test_clf, list(data["label_encoder"].classes_))

    with open(OUTPUTS_DIR / "evaluation_results.json", "w") as f:
        json.dump({"regression": reg_results, "classification": clf_results}, f, indent=2)

    print(f"\nSaved plots + evaluation_results.json to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
