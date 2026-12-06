"""Optional factual summary of pipeline metrics; never invents market drivers."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def generate_trader_brief(results: dict, config: dict) -> str:
    """Summarize measured metrics without presenting the demo as a trade recommendation."""
    mae = results.get("mae_xgb")
    baseline_mae = results.get("mae_baseline")
    improvement = results.get("improvement_%")
    signal = results.get("signal", "NO TRADE")
    pnl = results.get("pnl", 0)
    reference = results.get("reference_price", config.get("trading", {}).get("curve_price"))
    source = results.get("data_source", "configured price series")
    base = (
        f"Evaluation signal mix: {signal}. Reference price: {reference} EUR/MWh. "
        f"Illustrative cumulative PnL: {pnl:.2f} EUR/MWh per unit before fees and slippage. "
    )
    if mae is not None and baseline_mae is not None:
        change = "not available" if improvement is None else f"{improvement:+.2f}%"
        base += f"Rolling test MAE: {mae:.2f}; lag-24 baseline MAE: {baseline_mae:.2f} ({change}). "
    base += f"Data source: {source}. No fundamental drivers were measured."

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return base
    try:
        from groq import Groq

        response = Groq(api_key=api_key).chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite the supplied factual metrics as a concise neutral summary. "
                        "Do not infer price drivers, certainty, or recommend a trade. "
                        "Retain the before-fee/slippage limitation."
                    ),
                },
                {"role": "user", "content": base},
            ],
            max_tokens=120,
            temperature=0.1,
            timeout=15,
        )
        brief = response.choices[0].message.content
        return brief.strip() if brief and len(brief.strip()) > 10 else base
    except Exception as error:
        logger.warning("Optional summary unavailable; using factual metrics: %s", error)
        return base
