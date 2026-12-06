"""Interactive dashboard for the German day-ahead rolling forecast demo."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from main import load_config
from src.data_ingestion import fetch_de_power_data
from src.forecasting import prepare_features, train_forecast_model
from src.qa_pipeline import run_qa
from src.trading_view import create_trading_view

PROJECT_ROOT = Path(__file__).resolve().parent
MAX_RANGE_DAYS = 366

st.set_page_config(
    page_title="DE_LU · Rolling forecast",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=900, max_entries=8, show_spinner=False)
def _cached_prices(source: str, start: str, end: str, market: str) -> pd.DataFrame:
    config = load_config()
    config["data"].update({"source": source, "start": start, "end": end, "market": market})
    return fetch_de_power_data(config)


def _make_forecast_figure(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=frame["timestamp"], y=frame["upper_bound"], name="Calibration upper",
        mode="lines", line={"width": 0, "color": "rgba(230,162,60,0)"}, showlegend=False,
        hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=frame["timestamp"], y=frame["lower_bound"], name="Empirical calibration band",
        mode="lines", line={"width": 0, "color": "rgba(230,162,60,0)"},
        fill="tonexty", fillcolor="rgba(230,162,60,0.15)",
        hovertemplate="Lower band: €%{y:.2f}/MWh<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=frame["timestamp"], y=frame["observed"], name="Observed",
        mode="lines", line={"color": "#e4e6eb", "width": 1.4},
        hovertemplate="Observed: €%{y:.2f}/MWh<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=frame["timestamp"], y=frame["lag_24"], name="Lag-24 baseline",
        mode="lines", line={"color": "#63a4ff", "width": 1.3, "dash": "dot"},
        hovertemplate="Lag-24: €%{y:.2f}/MWh<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=frame["timestamp"], y=frame["forecast"], name="Model forecast",
        mode="lines", line={"color": "#e6a23c", "width": 2.2},
        hovertemplate="Forecast: €%{y:.2f}/MWh<extra></extra>",
    ))
    figure.update_layout(
        height=390,
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Cascadia Code, Consolas, monospace", "color": "#c5cad3", "size": 11},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.1, "x": 0},
        xaxis={"title": None, "gridcolor": "#262a31", "linecolor": "#353b45", "zeroline": False},
        yaxis={"title": "EUR / MWh", "gridcolor": "#262a31", "linecolor": "#353b45", "zeroline": False},
    )
    return figure


def _make_pnl_figure(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure(go.Scatter(
        x=frame["timestamp"], y=frame["cumulative_pnl"], name="Illustrative cumulative PnL",
        mode="lines", line={"color": "#4ade80", "width": 2},
        hovertemplate="Cumulative PnL: €%{y:.2f}/MWh per unit<extra></extra>",
    ))
    figure.update_layout(
        height=250,
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Cascadia Code, Consolas, monospace", "color": "#c5cad3", "size": 11},
        hovermode="x unified",
        showlegend=False,
        xaxis={"title": None, "gridcolor": "#262a31", "linecolor": "#353b45", "zeroline": False},
        yaxis={"title": "EUR / MWh per unit", "gridcolor": "#262a31", "linecolor": "#353b45", "zeroline": False},
    )
    return figure


def _run_backtest(
    source: str,
    start: date,
    end: date,
    reference_price: float,
    test_split: float,
    n_estimators: int,
) -> dict[str, Any]:
    if end <= start:
        raise ValueError("The end date must be after the start date.")
    if (end - start).days > MAX_RANGE_DAYS:
        raise ValueError(f"Choose a date range of {MAX_RANGE_DAYS} days or less for this demo.")
    if source == "entsoe" and not os.getenv("ENTSOE_API_KEY"):
        raise ValueError("ENTSO-E mode needs ENTSOE_API_KEY in the local environment. Synthetic mode works without a key.")

    config = load_config()
    config["data"].update({"source": source, "start": start.isoformat(), "end": end.isoformat()})
    config["model"].update({"test_split": test_split, "n_estimators": n_estimators})
    config["trading"]["curve_price"] = reference_price

    prices = _cached_prices(source, start.isoformat(), end.isoformat(), config["data"].get("market", "DE_LU"))
    raw_path = Path(config["paths"]["raw_data"])
    if not raw_path.is_absolute():
        raw_path = PROJECT_ROOT / raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(raw_path, index_label="timestamp")

    quality = run_qa(prices, config)
    if not quality["model_ready"]:
        problems = "; ".join(quality["warnings"]) or "The data-quality checks did not pass."
        raise ValueError(problems)

    forecast = train_forecast_model(prices, config)
    trading = create_trading_view({**forecast, "data_source": prices.attrs.get("data_source", source)}, config)
    features = prepare_features(prices)
    timestamps = pd.DatetimeIndex(forecast["index"])
    baseline = features.loc[timestamps, "lag_24"].to_numpy(dtype="float64")
    chart_frame = pd.DataFrame({
        "timestamp": timestamps,
        "observed": forecast["actual"],
        "forecast": forecast["preds"],
        "lag_24": baseline,
        "lower_bound": forecast["ci_lower"],
        "upper_bound": forecast["ci_upper"],
    })

    predictions_path = Path(config["paths"]["predictions"])
    if not predictions_path.is_absolute():
        predictions_path = PROJECT_ROOT / predictions_path
    trading_frame = pd.read_csv(predictions_path)
    return {
        "source": prices.attrs.get("data_source", source),
        "quality": quality,
        "forecast": forecast,
        "trading": trading,
        "chart_frame": chart_frame,
        "trading_frame": trading_frame,
        "range_start": start.isoformat(),
        "range_end": end.isoformat(),
    }


config = load_config()
with st.sidebar:
    st.markdown("### Run configuration")
    st.caption("DE_LU · day-ahead prices · Europe/Berlin")
    default_source = "ENTSO-E" if config["data"].get("source") == "entsoe" else "Synthetic sample"
    source_label = st.segmented_control(
        "Price source",
        options=["Synthetic sample", "ENTSO-E"],
        default=default_source,
        key="forecast-source",
        required=True,
        width="stretch",
    )
    start_default = date.fromisoformat(str(config["data"].get("start", "2025-01-01")))
    end_default = date.fromisoformat(str(config["data"].get("end", "2025-03-01")))
    with st.form("forecast-controls"):
        start_date = st.date_input("Start date", value=start_default, key="forecast-start")
        end_date = st.date_input("End date (exclusive)", value=end_default, key="forecast-end")
        test_split = st.slider(
            "Holdout share", min_value=0.1, max_value=0.5,
            value=float(config["model"].get("test_split", 0.2)), step=0.05,
            help="The final portion of the selected history is evaluated one hour ahead.",
        )
        estimators = st.slider(
            "Boosting rounds", min_value=50, max_value=400,
            value=int(config["model"].get("n_estimators", 200)), step=50,
            help="More rounds can increase runtime; this setting does not promise better forecasts.",
        )
        reference_price = st.number_input(
            "Reference price · EUR/MWh",
            min_value=-500.0, max_value=3000.0,
            value=float(config["trading"].get("curve_price", 90)), step=5.0,
        )
        run_clicked = st.form_submit_button("Run rolling backtest", type="primary", width="stretch")
    st.caption("ENTSO-E requests run only when you select that source and submit. Synthetic data is reproducible and stays local.")

st.title("DE_LU day-ahead price · rolling forecast")
st.caption("Hourly holdout evaluation · lag-24 comparison · empirical error band · illustrative threshold simulation")

if "forecast_result" not in st.session_state:
    st.session_state.forecast_result = None
if "forecast_error" not in st.session_state:
    st.session_state.forecast_error = None

if run_clicked:
    source = "entsoe" if source_label == "ENTSO-E" else "synthetic"
    st.session_state.forecast_error = None
    try:
        with st.spinner("Loading prices, checking the series, and evaluating the rolling holdout…"):
            st.session_state.forecast_result = _run_backtest(
                source, start_date, end_date, float(reference_price), float(test_split), int(estimators)
            )
    except Exception as error:
        st.session_state.forecast_result = None
        st.session_state.forecast_error = str(error)

if st.session_state.forecast_error:
    st.error(st.session_state.forecast_error, title="Forecast run stopped")

result = st.session_state.forecast_result
if result is None:
    st.info("Choose a source and date window, then run a backtest to populate this console.", icon=":material/play_arrow:")
else:
    quality = result["quality"]
    forecast = result["forecast"]
    trading = result["trading"]
    trading_frame = result["trading_frame"]
    improvement = forecast["improvement_%"]
    improvement_delta = None if improvement is None else f"{improvement:+.2f}%"

    with st.container(horizontal=True):
        st.metric("Rolling holdout MAE", f"€{forecast['mae_xgb']:.2f}/MWh", border=True)
        st.metric("Lag-24 baseline MAE", f"€{forecast['mae_baseline']:.2f}/MWh", border=True)
        st.metric("MAE change vs baseline", "Unavailable" if improvement is None else f"{improvement:+.2f}%", delta=improvement_delta, delta_color="normal", border=True)
        st.metric("Evaluated hours", f"{len(forecast['index']):,}", border=True)

    st.markdown(f"**{result['source']}** · holdout from {result['range_start']} through {result['range_end']} · QA score {quality['quality_score']}/100")
    if result["source"] == "synthetic_sample":
        st.info("Synthetic sample only. These observations are reproducible demo data, not market history.", icon=":material/science:")
    else:
        st.warning("ENTSO-E observations are historical inputs for this run; the displayed forecasts are holdout evaluations, not live prices.", icon=":material/info:")

    chart_column, trading_column = st.columns([1.7, 1], gap="large")
    with chart_column:
        with st.container(border=True):
            st.subheader("Rolling holdout vs. lag-24")
            st.plotly_chart(
                _make_forecast_figure(result["chart_frame"]),
                width="stretch",
                theme=None,
                alt="Observed prices, rolling forecasts, lag-24 baseline, and an empirical calibration band over the holdout window.",
            )
            st.caption(f"Shaded band is ±€{forecast['error_radius']:.2f}/MWh, the 95th percentile of absolute expanding-window calibration residuals. It is empirical and not a coverage guarantee.")
    with trading_column:
        with st.container(border=True):
            st.subheader("Threshold simulation")
            st.metric("Signal mix", trading["signal"])
            st.metric("Illustrative PnL", f"€{trading['pnl']:.2f}/MWh per unit")
            signal_columns = st.columns(3)
            signal_columns[0].metric("Long", trading["long_periods"])
            signal_columns[1].metric("Short", trading["short_periods"])
            signal_columns[2].metric("No trade", trading["no_trade_periods"])
            st.caption(f"Reference: €{trading['reference_price']:.2f}/MWh · average signal threshold: €{trading['average_threshold']:.2f}/MWh")
            st.warning("Illustrative only: one unit per signal, before fees and slippage, with no position or execution limits.", title="Not a trading recommendation")

    with st.container(border=True):
        st.subheader("Cumulative threshold simulation")
        st.plotly_chart(
            _make_pnl_figure(trading_frame),
            width="stretch",
            theme=None,
            alt="Illustrative cumulative threshold-simulation PnL across the evaluated holdout window.",
        )

    qa_column, model_column = st.columns(2, gap="large")
    with qa_column:
        with st.container(border=True):
            st.subheader("Data checks")
            checks = quality["time_checks"]
            check_columns = st.columns(3)
            check_columns[0].metric("Missing hours", checks["missing_hours"])
            check_columns[1].metric("Duplicate times", checks["duplicate_timestamps"])
            check_columns[2].metric("Ordered", "Yes" if checks["is_monotonic"] else "No")
            if quality["warnings"]:
                for warning in quality["warnings"]:
                    st.warning(warning)
            else:
                st.success("The selected series passed timestamp and finite-price checks.")
    with model_column:
        with st.container(border=True):
            st.subheader("Model limits")
            st.write("Price-only features are used; load, wind, and other market fundamentals are not ingested.")
            st.write("The model is fit once before the holdout. Its test features use prices observed before each evaluated hour.")
            st.write("Results describe this selected sample and do not establish performance on future periods.")

    csv_bytes = trading_frame.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download holdout predictions",
        data=csv_bytes,
        file_name="de-lu-holdout-predictions.csv",
        mime="text/csv",
    )
