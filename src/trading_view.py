from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def create_trading_view(results: dict, config: dict) -> dict:
    """Apply a timestamp-level threshold rule and save an illustrative backtest."""
    required = ("preds", "actual", "ci_lower", "ci_upper", "index")
    missing = [key for key in required if key not in results]
    if missing:
        raise ValueError(f"Missing forecast result fields: {', '.join(missing)}.")

    forecasts, actual, lower, upper = (
        np.asarray(results[key], dtype="float64")
        for key in ("preds", "actual", "ci_lower", "ci_upper")
    )
    timestamps = pd.DatetimeIndex(results["index"])
    lengths = {len(forecasts), len(actual), len(lower), len(upper), len(timestamps)}
    if len(lengths) != 1 or not len(forecasts):
        raise ValueError("Forecast, actual, interval, and timestamp arrays must have the same non-zero length.")
    if not all(np.isfinite(array).all() for array in (forecasts, actual, lower, upper)):
        raise ValueError("Forecast and actual values must be finite.")
    if np.any(lower > upper):
        raise ValueError("Each lower prediction bound must be no greater than its upper bound.")

    curve_price = config.get("trading", {}).get("curve_price")
    if not isinstance(curve_price, (int, float)) or not np.isfinite(curve_price):
        raise ValueError("trading.curve_price must be a finite numeric reference price.")
    threshold = (upper - lower) / 2
    spread = forecasts - float(curve_price)
    direction = np.where(spread > threshold, 1, np.where(spread < -threshold, -1, 0))
    signal = np.select(
        [direction > 0, direction < 0],
        ["LONG", "SHORT"],
        default="NO TRADE",
    )
    period_pnl = direction * (actual - float(curve_price))
    cumulative_pnl = np.cumsum(period_pnl)

    rows = pd.DataFrame({
        "timestamp": timestamps,
        "actual": actual,
        "forecast": forecasts,
        "lower_bound": lower,
        "upper_bound": upper,
        "spread": spread,
        "signal": signal,
        "period_pnl": period_pnl,
        "cumulative_pnl": cumulative_pnl,
    })

    chart_dir = _resolve_path(config.get("paths", {}).get("charts", "outputs/charts"))
    predictions_path = _resolve_path(
        config.get("paths", {}).get("predictions", "outputs/submission.csv")
    )
    chart_dir.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(predictions_path, index=False)

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("Rolling one-hour forecast", "Illustrative cumulative PnL"),
        vertical_spacing=0.12,
    )
    figure.add_trace(go.Scatter(x=timestamps, y=actual, name="Observed price"), row=1, col=1)
    figure.add_trace(go.Scatter(x=timestamps, y=forecasts, name="Forecast"), row=1, col=1)
    figure.add_trace(
        go.Scatter(x=timestamps, y=upper, name="Upper empirical bound", line={"dash": "dot"}),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=timestamps,
            y=lower,
            name="Lower empirical bound",
            fill="tonexty",
            line={"dash": "dot"},
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=timestamps, y=cumulative_pnl, name="Cumulative PnL"), row=2, col=1
    )
    long_count = int((direction > 0).sum())
    short_count = int((direction < 0).sum())
    no_trade_count = int((direction == 0).sum())
    summary_signal = "MIXED" if long_count and short_count else (
        "LONG" if long_count else "SHORT" if short_count else "NO TRADE"
    )
    figure.update_layout(
        height=760,
        title=(
            f"Threshold simulation — {summary_signal} | "
            f"Long {long_count}, short {short_count}, no trade {no_trade_count}"
        ),
        hovermode="x unified",
    )
    figure.write_html(chart_dir / "trading_view.html", include_plotlyjs=True)

    result = {
        "signal": summary_signal,
        "long_periods": long_count,
        "short_periods": short_count,
        "no_trade_periods": no_trade_count,
        "average_spread": round(float(np.mean(spread)), 2),
        "average_threshold": round(float(np.mean(threshold)), 2),
        "pnl": round(float(cumulative_pnl[-1]), 2),
        "reference_price": float(curve_price),
        "assumptions": "One unit per hourly signal; no fees, slippage, or position constraints.",
    }
    logger.info(
        "Signal mix %s/%s/%s; simulated PnL %.2f per unit",
        long_count, short_count, no_trade_count, result["pnl"],
    )
    return result
