"""
model.py
--------
Deep learning model architectures (Keras / TensorFlow) for:
  1. WQI regression        -> build_regressor()
  2. Quality classification -> build_classifier()

Both are fully-connected (Dense) feed-forward networks with
BatchNorm + Dropout for regularization. Swap in an LSTM easily if you
later have true sequential/time-windowed sensor data (see
`build_lstm_regressor` for a template).
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_regressor(input_dim: int) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,), name="features")

    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.1)(x)

    outputs = layers.Dense(1, activation="linear", name="WQI")(x)

    model = keras.Model(inputs, outputs, name="pond_wqi_regressor")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_classifier(input_dim: int, num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,), name="features")

    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.1)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="quality")(x)

    model = keras.Model(inputs, outputs, name="pond_quality_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm_regressor(timesteps: int, num_features: int) -> keras.Model:
    """
    Template for forecasting WQI/DO from a WINDOW of past readings
    (e.g. last 24 hourly samples). Use this once you have true ordered
    time-series sequences (see notes in README.md on adapting
    preprocess.py to build sliding windows).
    """
    inputs = keras.Input(shape=(timesteps, num_features), name="sequence")

    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(16, activation="relu")(x)

    outputs = layers.Dense(1, activation="linear")(x)

    model = keras.Model(inputs, outputs, name="pond_wqi_lstm_regressor")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model
