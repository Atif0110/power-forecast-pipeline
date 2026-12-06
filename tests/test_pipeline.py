from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error

from src.data_ingestion import fetch_de_power_data
from src.forecasting import prepare_features, train_forecast_model
from src.qa_pipeline import run_qa
from src.trading_view import create_trading_view


def config(tmp_path: Path) -> dict:
    return {
        "data": {"source": "synthetic", "start": "2024-01-01", "end": "2024-02-15"},
        "model": {"test_split": 0.2, "n_estimators": 8},
        "trading": {"curve_price": 90},
        "paths": {
            "raw_data": str(tmp_path / "raw.csv"),
            "qa_report": str(tmp_path / "qa.json"),
            "model_file": str(tmp_path / "model.pkl"),
            "charts": str(tmp_path / "charts"),
            "predictions": str(tmp_path / "predictions.csv"),
        },
    }


def test_synthetic_source_is_price_only_and_reproducible(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    first = fetch_de_power_data(cfg)
    second = fetch_de_power_data(cfg)
    assert list(first.columns) == ["price"]
    assert first.attrs["data_source"] == "synthetic_sample"
    pd.testing.assert_frame_equal(first, second)


def test_qa_reports_gaps_instead_of_filling_them(tmp_path: Path) -> None:
    index = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC").delete(2)
    frame = pd.DataFrame({"price": [10.0, 11.0, 13.0]}, index=index)
    report = run_qa(frame, config(tmp_path))
    assert report["time_checks"]["missing_hours"] == 1
    assert report["model_ready"] is False


def test_trading_signals_and_pnl_are_timestamp_level(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    cfg["trading"]["curve_price"] = 100
    result = create_trading_view(
        {
            "preds": [120, 80, 100],
            "actual": [110, 85, 105],
            "ci_lower": [110, 70, 95],
            "ci_upper": [130, 90, 105],
            "index": pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC"),
        },
        cfg,
    )
    saved = pd.read_csv(cfg["paths"]["predictions"])
    assert saved["signal"].tolist() == ["LONG", "SHORT", "NO TRADE"]
    assert result["long_periods"] == result["short_periods"] == result["no_trade_periods"] == 1
    assert result["pnl"] == 25.0
    assert "no fees" in result["assumptions"]


def test_trading_view_rejects_missing_timestamps() -> None:
    with pytest.raises(ValueError, match="Missing forecast result fields"):
        create_trading_view(
            {"preds": [1], "actual": [1], "ci_lower": [0], "ci_upper": [2]},
            {"trading": {"curve_price": 1}},
        )


def test_forecast_is_time_ordered_and_benchmarked(tmp_path: Path) -> None:
    index = pd.date_range("2024-01-01", periods=24 * 35, freq="h", tz="UTC")
    frame = pd.DataFrame({"price": 60 + np.sin(np.arange(len(index)) / 12)}, index=index)
    results = train_forecast_model(frame, config(tmp_path))
    assert len(results["preds"]) == len(results["index"])
    features = prepare_features(frame)
    split = int(len(features) * 0.8)
    expected_baseline_mae = mean_absolute_error(
        features["price"].iloc[split:], features["lag_24"].iloc[split:]
    )
    assert results["mae_baseline"] == pytest.approx(round(expected_baseline_mae, 2))
    assert results["calibration_samples"] > 0
