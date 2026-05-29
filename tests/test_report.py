"""
Smoke tests for analysis/report.py — ensure the report integrates with the
current Trade fields (net_pnl, fee, funding) and enriched metrics.
"""
import pytest

from dataclasses import replace
from config.settings import STRATEGY
from data.synthetic import make_gbm_series
from backtest.engine import run_backtest

P = replace(STRATEGY, adx_filter=False)


@pytest.fixture(scope="module")
def result():
    return run_backtest(make_gbm_series(days=250, seed=44), "BTC", params=P)


def test_print_summary_runs(result, capsys):
    from analysis.report import print_summary
    print_summary(result)                 # must not raise
    out = capsys.readouterr().out
    assert "BTC" in out
    assert "Exit breakdown" in out


def test_save_report_writes_file(result, tmp_path):
    plotly = pytest.importorskip("plotly")   # skip if plotly not installed
    from analysis.report import save_report
    df = make_gbm_series(days=250, seed=44)
    path = save_report(result, df_ohlcv=df, path=tmp_path / "r.html")
    assert path.exists()
    html = path.read_text()
    assert "Net PnL" in html        # the cost-aware trade table header
    assert "Equity Curve" in html
