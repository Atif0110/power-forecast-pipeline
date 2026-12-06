from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_renders_without_running_the_pipeline() -> None:
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert any("DE_LU day-ahead price" in item.value for item in app.title)
    assert any(item.label == "Run rolling backtest" for item in app.button)
    assert any("Choose a source and date window" in item.value for item in app.info)
