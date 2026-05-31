"""Operational input guards for the standalone TSMOM signal CLI."""
import argparse

import pytest

from run_tsmom_signal import _missing_symbols, _positive_float, _positive_int


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_positive_float_rejects_invalid_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        _positive_float("equity")(value)


@pytest.mark.parametrize("value", ["0", "-1"])
def test_positive_int_rejects_invalid_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        _positive_int("lookback")(value)


def test_missing_symbols_reports_partial_universe():
    assert _missing_symbols({"BTC": object()}, ["BTC", "ETH", "SOL"]) == ["ETH", "SOL"]
