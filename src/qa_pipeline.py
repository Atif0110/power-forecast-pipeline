from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _report_path(config: dict) -> Path:
    path = Path(config.get("paths", {}).get("qa_report", "outputs/logs/qa_report.json"))
    return path if path.is_absolute() else PROJECT_ROOT / path


def run_qa(df: pd.DataFrame, config: dict) -> dict:
    """Check timestamp and price integrity without filling missing observations."""
    if df is None or df.empty:
        raise ValueError("Input dataframe is empty.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Input data must have a DatetimeIndex.")
    if "price" not in df.columns:
        raise ValueError("Missing 'price' column in data.")

    price = pd.to_numeric(df["price"], errors="coerce")
    finite = np.isfinite(price.to_numpy(dtype="float64", na_value=np.nan))
    null_count = int((~finite).sum())
    duplicate_count = int(df.index.duplicated().sum())
    monotonic = bool(df.index.is_monotonic_increasing)
    missing_hours = 0
    if len(df.index) > 1:
        expected = pd.date_range(df.index.min(), df.index.max(), freq="h")
        missing_hours = int(len(expected.difference(df.index)))

    warnings = []
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate timestamp(s) found.")
    if not monotonic:
        warnings.append("Timestamps are not in chronological order.")
    if missing_hours:
        warnings.append(f"{missing_hours} hourly timestamp(s) are missing.")
    if null_count:
        warnings.append(f"{null_count} non-finite price value(s) found.")

    valid_prices = price[np.isfinite(price)]
    stats = valid_prices.describe() if not valid_prices.empty else None
    report = {
        "data_source": df.attrs.get("data_source", "unknown"),
        "dataset_shape": [int(df.shape[0]), int(df.shape[1])],
        "data_range": f"{df.index.min()} to {df.index.max()}",
        "time_checks": {
            "missing_hours": missing_hours,
            "duplicate_timestamps": duplicate_count,
            "is_monotonic": monotonic,
        },
        "nulls": {str(column): int(count) for column, count in df.isna().sum().items()},
        "price_stats": None if stats is None else {
            "count": int(stats["count"]),
            "mean": round(float(stats["mean"]), 2),
            "std": round(float(stats["std"]), 2) if np.isfinite(stats["std"]) else None,
            "min": round(float(stats["min"]), 2),
            "max": round(float(stats["max"]), 2),
            "negative_prices": int((valid_prices < 0).sum()),
        },
        "warnings": warnings,
        "quality_score": max(0, 100 - 15 * bool(duplicate_count) - 15 * bool(not monotonic)
                              - 20 * bool(missing_hours) - 25 * bool(null_count)),
        "model_ready": not (duplicate_count or not monotonic or missing_hours or null_count),
    }

    if os.getenv("GROQ_API_KEY"):
        report["llm_analysis"] = {
            "status": "skipped",
            "note": "The optional narrative review is not run by the data-quality check.",
        }
    else:
        report["llm_analysis"] = {"status": "not_configured"}

    path = _report_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("QA report saved to %s (score %s)", path, report["quality_score"])
    return report
