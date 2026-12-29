# Fixed Multivariate LSTM Forecaster
# Changes:
# - Save/load models as .h5 (compatible with TF 2.15 / Keras 2)
# - Better error handling when loading models
# - Correlation range properly affects feature selection and model identity
# - Safer caching

import os
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Constants
FORECAST_H = 10
TIME_STEP = 60
PAST = 1000
CORR_MIN = 0.10
CORR_MAX = 0.35

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


def _features_hash(features) -> str:
    return str(hash(tuple(sorted(features))))[:10]


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    return df.pct_change().dropna()


def select_features(returns: pd.DataFrame, target: str, corr_min: float, corr_max: float):
    if target not in returns.columns:
        return [target]
    corrs = returns.corr()[target].abs()
    selected = corrs[(corrs >= corr_min) & (corrs <= corr_max)].index.tolist()
    if target not in selected:
        selected.append(target)
    return selected


def build_lstm(n_features: int, time_step: int = TIME_STEP):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(time_step, n_features)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.001), loss="mse")
    return model


def create_sequences(data: np.ndarray, time_step: int):
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i:i + time_step])
        y.append(data[i + time_step, -1])  # target is last column
    return np.array(X), np.array(y)


def get_or_train_model(target: str, raw_df: pd.DataFrame, retrain: bool = False,
                       corr_min: float = CORR_MIN, corr_max: float = CORR_MAX):
    returns = compute_returns(raw_df)
    features = select_features(returns, target, corr_min, corr_max)
    feat_hash = _features_hash(features)
    safe = _safe(target)

    # Use .h5 for TF 2.15 compatibility
    model_path = MODELS_DIR / f"{safe}_{feat_hash}_lstm.h5"
    scaler_path = MODELS_DIR / f"{safe}_{feat_hash}_lstm_scaler.joblib"

    if retrain:
        for p in (model_path, scaler_path):
            if p.exists():
                p.unlink()

    # Try to load existing model
    if model_path.exists() and scaler_path.exists() and not retrain:
        try:
            model = load_model(str(model_path))
            scaler = joblib.load(scaler_path)
            log.info(f"Loaded LSTM: {model_path}")
            return model, scaler, features
        except Exception as e:
            log.warning(f"Failed to load model ({e}), will retrain.")

    # Train new model
    log.info(f"Training new LSTM for {target} with features: {features}")
    data = returns[features].dropna().values
    if len(data) < TIME_STEP + 10:
        raise ValueError("Not enough data to train")

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    X, y = create_sequences(scaled, TIME_STEP)
    split = int(len(X) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = build_lstm(n_features=len(features))

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=0),
        ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True, verbose=0),
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=0,
    )

    joblib.dump(scaler, scaler_path)
    log.info(f"LSTM saved: {model_path}")
    return model, scaler, features


def make_forecast(target: str, raw_df: pd.DataFrame, model, scaler, features, horizon: int = FORECAST_H):
    returns = compute_returns(raw_df)
    work = returns[features].dropna()
    if len(work) < TIME_STEP:
        raise ValueError("Not enough recent data for forecast")

    scaled = scaler.transform(work.values)
    last_seq = scaled[-TIME_STEP:].reshape(1, TIME_STEP, len(features))

    forecasts = []
    current_seq = last_seq.copy()

    for _ in range(horizon):
        pred = model.predict(current_seq, verbose=0)[0, 0]
        forecasts.append(pred)
        # Shift sequence and append prediction (simple recursive)
        new_row = current_seq[0, -1].copy()
        new_row[-1] = pred
        current_seq = np.roll(current_seq, -1, axis=1)
        current_seq[0, -1] = new_row

    # Inverse transform only the target column
    dummy = np.zeros((len(forecasts), len(features)))
    dummy[:, -1] = forecasts
    prices = scaler.inverse_transform(dummy)[:, -1]

    # Convert returns back to price levels (approximate)
    last_price = raw_df[target].iloc[-1]
    forecast_prices = [last_price]
    for r in prices:
        forecast_prices.append(forecast_prices[-1] * (1 + r))

    dates = pd.bdate_range(start=raw_df.index[-1], periods=horizon + 1)[1:]
    return pd.DataFrame({"Date": dates, "Forecast": forecast_prices[1:]})