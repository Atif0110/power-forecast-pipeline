from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build one-hour-ahead features using price history available before each row."""
    if df is None or df.empty or "price" not in df.columns:
        raise ValueError("Input data must contain a non-empty 'price' series.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Input data must have a DatetimeIndex.")
    if df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError("Price timestamps must be unique and ordered.")
    if len(df.index) > 1 and not (
        df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)
    ).all():
        raise ValueError("Price data must contain consecutive hourly observations.")

    prices = pd.to_numeric(df["price"], errors="coerce")
    if prices.isna().any() or not np.isfinite(prices.to_numpy(dtype="float64")).all():
        raise ValueError("Price data contains missing or non-finite values; repair the source data first.")

    features = pd.DataFrame(index=df.index)
    hour = df.index.hour.to_numpy()
    weekday = df.index.day_of_week.to_numpy()
    day_of_year = df.index.day_of_year.to_numpy()
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    features["annual_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["annual_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    features["lag_1"] = prices.shift(1)
    features["lag_24"] = prices.shift(24)
    features["lag_168"] = prices.shift(168)
    features["mean_24"] = prices.shift(1).rolling(24).mean()
    features["std_24"] = prices.shift(1).rolling(24).std()
    features["price"] = prices
    result = features.dropna()
    if result.empty or result.isna().any().any():
        raise ValueError("Not enough complete hourly data to build forecast features.")
    return result


def _new_model(n_estimators: int) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def train_forecast_model(df: pd.DataFrame, config: dict) -> dict:
    """Evaluate a rolling one-hour-ahead model against a lag-24 baseline."""
    model_config = config.get("model", {})
    test_split = float(model_config.get("test_split", 0.2))
    n_estimators = int(model_config.get("n_estimators", 200))
    if not 0.1 <= test_split <= 0.5:
        raise ValueError("model.test_split must be between 0.1 and 0.5.")
    if n_estimators < 1:
        raise ValueError("model.n_estimators must be a positive integer.")

    data = prepare_features(df)
    X = data.drop(columns="price")
    y = data["price"]
    split = int(len(data) * (1 - test_split))
    if split < 20 or len(data) - split < 2:
        raise ValueError("At least 20 training and two test observations are required after feature engineering.")

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Calibrate an error band from expanding-window predictions not used to fit each fold.
    calibration_errors = []
    splitter = TimeSeriesSplit(n_splits=3)
    for fit_indices, calibration_indices in splitter.split(X_train):
        fold_model = _new_model(n_estimators)
        fold_model.fit(X_train.iloc[fit_indices], y_train.iloc[fit_indices])
        residual = y_train.iloc[calibration_indices].to_numpy() - fold_model.predict(
            X_train.iloc[calibration_indices]
        )
        calibration_errors.extend(np.abs(residual).tolist())
    if not calibration_errors:
        raise ValueError("Not enough historical observations to calibrate the prediction band.")

    model = _new_model(n_estimators)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    baseline = data["lag_24"].iloc[split:]
    mae_baseline = mean_absolute_error(y_test, baseline)
    mae_model = mean_absolute_error(y_test, predictions)
    error_radius = float(np.quantile(calibration_errors, 0.95, method="higher"))
    lower = predictions - error_radius
    upper = predictions + error_radius

    model_path = _resolve_path(config.get("paths", {}).get("model_file", "outputs/model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    improvement = None if mae_baseline == 0 else round(
        (mae_baseline - mae_model) / mae_baseline * 100, 2
    )
    result = {
        "data_source": df.attrs.get("data_source", "unknown"),
        "mae_baseline": round(float(mae_baseline), 2),
        "mae_xgb": round(float(mae_model), 2),
        "improvement_%": improvement,
        "error_radius": round(error_radius, 2),
        "calibration_samples": len(calibration_errors),
        "preds": predictions,
        "actual": y_test.to_numpy(),
        "ci_lower": lower,
        "ci_upper": upper,
        "index": y_test.index,
    }
    logger.info(
        "One-hour rolling MAE %.2f; lag-24 baseline MAE %.2f; empirical error radius %.2f",
        result["mae_xgb"], result["mae_baseline"], result["error_radius"],
    )
    return result
