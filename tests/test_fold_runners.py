"""Fold-based research runners reject invalid slicing counts consistently."""
import pytest

from run_real_compare import rolling_wfo
from run_trail_optimize import walk_forward_trail
from run_tsmom_portfolio import portfolio_folds, sign_test_p
from run_tsmom_universe import book_walkforward, per_asset_table
from run_tsmom_validate import fold_sharpes


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (rolling_wfo, ({}, 0, 10_000)),
        (walk_forward_trail, (None, "BTC", 0)),
        (portfolio_folds, ({}, [], None, 0, 0, 0)),
        (book_walkforward, ({}, [], 0, 365, lambda past: [])),
        (per_asset_table, ({}, None, 0, 365, 0, 0)),
        (fold_sharpes, (None, None, 0, 0, 0)),
    ],
)
def test_fold_runners_reject_invalid_counts_before_using_data(fn, args):
    with pytest.raises(ValueError, match="folds"):
        fn(*args)


@pytest.mark.parametrize(("n_pos", "n"), [(-1, 6), (7, 6), (1, -1), (True, 6)])
def test_portfolio_sign_test_rejects_impossible_counts(n_pos, n):
    with pytest.raises(ValueError):
        sign_test_p(n_pos, n)
