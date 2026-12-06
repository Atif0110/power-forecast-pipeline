# German Day-Ahead Price Forecasting Demo

A local, reproducible hourly price-forecasting pipeline with data checks, a lag-24 baseline, rolling one-hour evaluation, and an illustrative threshold-based PnL view.

## Data and limits

- `data.source: synthetic` is the default and uses a deterministic sample price series.
- Set `data.source: entsoe` and provide `ENTSOE_API_KEY` to request day-ahead prices from ENTSO-E.
- The pipeline models prices only. Load, renewable generation, and other market fundamentals are not ingested.
- Synthetic prices are for code demos and must not be treated as market history.
- Forecast evaluation is rolling one hour ahead: each test timestamp uses price history through the prior hour. It is not a multi-day forecast.
- The empirical prediction band is calibrated on expanding-window training folds. Coverage still needs evaluation on larger, genuinely held-out data.
- The trading view applies a threshold to each hourly forecast against a configured reference price. PnL is illustrative, assumes one unit per active hour, and excludes fees, slippage, position limits, and execution constraints.
- Optional Groq commentary only paraphrases measured pipeline metrics; it must not be treated as market analysis or a trading recommendation.

## Run

Use Python 3.10 or later:

```powershell
python -m pip install -r requirements.txt
python main.py
```

Choose a source in `config.yaml`:

```yaml
data:
  source: synthetic
  market: DE_LU
  start: "2025-01-01"
  end: "2025-03-01"
```

To use ENTSO-E, change the source to `entsoe` and set `ENTSOE_API_KEY`. A retrieval error stops the run rather than silently substituting sample data.

Outputs are written under `outputs/`: raw prices, QA JSON, a serialized model, timestamped forecast/PnL CSV, and an HTML chart. Paths are resolved relative to the repository, so the script can be launched from another working directory.

## Dashboard

Run the interactive local dashboard with:

```powershell
streamlit run streamlit_app.py
```

The dashboard defaults to the reproducible synthetic sample. It shows timestamp checks, rolling holdout MAE beside the lag-24 baseline, an empirical calibration band, and the illustrative threshold simulation. Select ENTSO-E and submit the form to retrieve market data; this requires `ENTSOE_API_KEY`. The UI reports holdout results and does not present them as future live prices. Its threshold output excludes fees, slippage, position constraints, and execution effects.

## Validation

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests use temporary output paths. Their fixtures validate implementation behavior, not market performance or profitability.
