#!/usr/bin/env python3
"""Run the local German day-ahead price forecasting demo."""

import yaml
import logging
from pathlib import Path

# Clean package imports
from src.data_ingestion import fetch_de_power_data
from src.qa_pipeline import run_qa
from src.forecasting import train_forecast_model
from src.trading_view import create_trading_view
from src.llm_analyst import generate_trader_brief

PROJECT_ROOT = Path(__file__).resolve().parent


def load_config():
    """Load pipeline config safely"""
    try:
        with (PROJECT_ROOT / "config.yaml").open(encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(" config.yaml missing - please create it")
        exit(1)


def setup_logging():
    """Setup logging once for entire pipeline"""
    log_dir = PROJECT_ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8"),
            logging.StreamHandler()
        ]
    )


def main():
    print("German day-ahead price forecasting demo starting...\n")

    setup_logging()
    config = load_config()

    # ---------------- STEP 1 ---------------- #
    print("1/5  Loading power data...")
    df = fetch_de_power_data(config)

    # ---------------- STEP 2 ---------------- #
    print("2/5  Running QA checks...")
    qa_report = run_qa(df, config)
    if not qa_report["model_ready"]:
        raise ValueError("Price data failed timestamp or value checks; see outputs/logs/qa_report.json.")

    # ---------------- STEP 3 ---------------- #
    print("3/5  Training forecasting model...")
    forecast_results = train_forecast_model(df, config)

    # ---------------- STEP 4 ---------------- #
    print("4/5  Generating trading signals...")
    trading_results = create_trading_view(forecast_results, config)

    # ---------------- STEP 5 ---------------- #
    print("5/5  Generating trader brief...")
    final_results = {**forecast_results, **trading_results}
    trader_brief = generate_trader_brief(final_results, config)

    # ---------------- OUTPUT ---------------- #
    print("\n" + "=" * 50)
    print(" TRADER BRIEF:")
    print(trader_brief)
    print("=" * 50)

    print("\n PIPELINE COMPLETE!")
    print(f" {PROJECT_ROOT / 'outputs' / 'charts'} to trading visualization")
    print(f" {PROJECT_ROOT / 'outputs' / 'submission.csv'} to predictions")
    print(f" {PROJECT_ROOT / 'outputs' / 'logs' / 'qa_report.json'} to QA report")


if __name__ == "__main__":
    main()
