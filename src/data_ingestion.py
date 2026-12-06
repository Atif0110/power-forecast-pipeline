from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
logger = logging.getLogger(__name__)
MARKET_TIMEZONE = "Europe/Berlin"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _market_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(MARKET_TIMEZONE, ambiguous="raise", nonexistent="raise")
    return timestamp.tz_convert(MARKET_TIMEZONE)


def _synthetic_prices(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    index = pd.date_range(start=start, end=end, freq="h", inclusive="left")
    if len(index) < 2:
        raise ValueError("The configured date range must contain at least two hours.")

    rng = np.random.default_rng(42)
    hour = index.hour.to_numpy()
    day = index.day_of_year.to_numpy()
    weekday = index.day_of_week.to_numpy()
    values = (
        72
        + 18 * np.sin(2 * np.pi * hour / 24)
        + 9 * np.sin(2 * np.pi * day / 365.25)
        + 6 * np.cos(2 * np.pi * weekday / 7)
        + rng.normal(0, 7, len(index))
    )
    return pd.Series(values, index=index, name="price", dtype="float64")


def _output_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def fetch_de_power_data(config: dict) -> pd.DataFrame:
    """Load day-ahead prices or explicitly use the reproducible synthetic series."""
    data_config = config.get("data", {})
    source = str(data_config.get("source", "auto")).lower()
    if source not in {"auto", "entsoe", "synthetic"}:
        raise ValueError("data.source must be 'auto', 'entsoe', or 'synthetic'.")

    start = _market_timestamp(data_config.get("start", "2025-01-01"))
    end = _market_timestamp(data_config.get("end", "2025-03-01"))
    if end <= start:
        raise ValueError("data.end must be later than data.start.")

    api_key = os.getenv("ENTSOE_API_KEY")
    use_entsoe = source == "entsoe" or (source == "auto" and bool(api_key))
    if use_entsoe and not api_key:
        raise ValueError("ENTSOE_API_KEY is required when data.source is 'entsoe'.")

    if use_entsoe:
        from entsoe import EntsoePandasClient

        market = data_config.get("market", "DE_LU")
        try:
            prices = EntsoePandasClient(api_key=api_key).query_day_ahead_prices(
                market, start=start, end=end
            )
        except Exception as error:
            raise RuntimeError(
                "ENTSO-E price retrieval failed. Check the market, date range, and API key; "
                "set data.source to 'synthetic' to run the sample pipeline offline."
            ) from error
        source_name = "entsoe_day_ahead_prices"
    else:
        prices = _synthetic_prices(start, end)
        source_name = "synthetic_sample"

    if not isinstance(prices, pd.Series) or prices.empty:
        raise ValueError("The selected data source returned no price observations.")

    prices = pd.to_numeric(prices, errors="coerce")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Price observations must have a datetime index.")
    if prices.index.tz is None:
        prices.index = prices.index.tz_localize(MARKET_TIMEZONE)
    else:
        prices.index = prices.index.tz_convert(MARKET_TIMEZONE)
    prices = prices.sort_index().rename("price")
    frame = prices.to_frame()
    frame.attrs["data_source"] = source_name

    output_path = _output_path(config.get("paths", {}).get("raw_data", "outputs/data/raw.csv"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index_label="timestamp")

    logger.info("Loaded %s price observations from %s", len(frame), source_name)
    return frame
