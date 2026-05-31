"""
E2E #16 — The §3b deploy gate's go/no-go decision.

``analysis.tsmom_gate.deploy_gate`` is the executable form of the LIVE_CHECKLIST
§3b hard gate: a config may only go live if the equal-capital majors book is
*return-level significant* (Newey-West p < 0.05 and a bootstrap CI strictly
above zero) **and** SOL clears the across-fold |t| ≥ 2 bar. This wires the whole
chain — synthetic OHLCV → per-asset net returns → book aggregation → bootstrap /
fold significance → a single ``passed`` bool — and checks the two properties a
gate must have:

  * on a genuine edge (a clean trending book) it returns a well-formed verdict
    whose ``passed`` is exactly ``book_passes AND sol_fold_pass``;
  * on pure no-edge noise it says **no** — a gate that green-lights random data
    is worse than no gate.

Runs with a small ``n_boot`` / ``folds`` so it stays well under the suite's time
budget while exercising the same code path the real gate uses. Network-free,
seeded, no ``data/cache`` dump.
"""

from __future__ import annotations

import pytest

from analysis.tsmom_gate import MAJORS, SOL, deploy_gate
from strategy.tsmom import TsmomParams
from tests.e2e.synth import make_ohlcv

# Keep the gate cheap: a few hundred bootstraps and 3 folds is plenty to
# exercise the decision path deterministically.
N_BOOT = 200
FOLDS = 3
# Fees passed explicitly so the test never depends on the live config globals
# (which a profile or another test could have mutated).
FEE_BPS, SLIP_BPS, FUND_BPS = 5.5, 5.0, 1.0
# Short windows (vs the live lookback=720) so each ~800-bar fold has well over
# the gate's MIN_BARS_PER_FOLD in-market bars — otherwise every fold is skipped
# and SOL collapses to INSUFFICIENT. This is a decision-logic test, not a check
# of the live config (which needs the real data dump, unavailable here).
GATE_PARAMS = TsmomParams(
    lookback=168, vol_window=168, target_vol=0.20, max_leverage=1.0, rebalance=24
)


def _gate(data):
    return deploy_gate(
        data,
        params=GATE_PARAMS,
        fee_bps=FEE_BPS,
        slippage_bps=SLIP_BPS,
        funding_bps=FUND_BPS,
        folds=FOLDS,
        n_boot=N_BOOT,
    )


def _trending_book():
    """Three correlated-but-distinct strong uptrends — a real momentum edge."""
    return {
        sym: make_ohlcv(2400, start=20_000.0 + 1_000.0 * i, trend=0.0009, vol=0.006, seed=100 + i)
        for i, sym in enumerate(MAJORS)
    }


def _noise_book():
    """Zero-drift, higher-vol random walks — no trend for momentum to ride."""
    return {
        sym: make_ohlcv(2400, start=20_000.0, trend=0.0, vol=0.02, seed=900 + i)
        for i, sym in enumerate(MAJORS)
    }


def test_gate_verdict_is_well_formed():
    """The gate returns both sub-verdicts and an overall ``passed`` that is
    exactly the conjunction of the two bars — no hidden third condition."""
    result = _gate(_trending_book())

    assert set(result) >= {"passed", "book_return_level", "sol_fold"}
    assert isinstance(result["passed"], bool)

    book = result["book_return_level"]
    for key in ("nw_p", "boot_ci_low", "boot_ci_high", "passes"):
        assert key in book, f"book report missing {key}"
    assert book["boot_ci_low"] <= book["boot_ci_high"]

    # The overall decision is exactly: book significant AND SOL fold PASS.
    book_pass = bool(book["passes"])
    sol_pass = result["sol_fold"].get("verdict") == "PASS"
    assert result["passed"] == (book_pass and sol_pass)


def test_gate_passes_a_genuine_edge():
    """A clean, strongly-trending book should clear the return-level bar: the
    momentum book has positive expectancy a bootstrap CI can separate from zero."""
    result = _gate(_trending_book())
    book = result["book_return_level"]
    # A real uptrend → the book's bootstrap CI sits strictly above zero.
    assert book["boot_ci_low"] > 0, f"trending book CI not above 0: {book['boot_ci_low']}"
    assert book["nw_p"] < 0.05, f"trending book not significant: p={book['nw_p']}"
    assert book["passes"] is True


def test_gate_rejects_no_edge_noise():
    """The decisive property: on zero-drift noise the gate must NOT pass. A
    momentum book over a random walk has no return-level edge to deploy."""
    result = _gate(_noise_book())
    # Either bar failing is enough to block deploy; the book bar must fail on noise.
    assert result["book_return_level"]["passes"] is False
    assert result["passed"] is False, "gate green-lit a no-edge noise book"


def test_gate_is_deterministic():
    """Same seeded data + same n_boot/seed → identical decision and p-value, so
    a gate run is reproducible (a CI re-run can't flip the verdict)."""
    data = _trending_book()
    r1 = _gate(data)
    r2 = _gate(data)
    assert r1["passed"] == r2["passed"]
    assert r1["book_return_level"]["nw_p"] == pytest.approx(r2["book_return_level"]["nw_p"])
    assert r1["sol_fold"].get("verdict") == r2["sol_fold"].get("verdict")


def test_sol_drives_the_fold_bar():
    """Guard: the SOL fold bar actually engages. Dropping SOL from the universe
    collapses the fold verdict to the INSUFFICIENT stub (``t`` is None), so the
    conjunction isn't silently short-circuited to a book-only decision. This is
    a deterministic structural contrast — it doesn't depend on the statistics."""
    full = _trending_book()
    assert SOL in full
    with_sol = _gate(full)
    # A real fold verdict carries a numeric t-ratio computed from the folds.
    assert with_sol["sol_fold"].get("t") is not None

    no_sol = {s: df for s, df in full.items() if s != SOL}
    without = _gate(no_sol)
    # With SOL absent the gate falls back to the stub: no fold bar to clear.
    assert without["sol_fold"].get("verdict") == "INSUFFICIENT"
    assert without["sol_fold"].get("t") is None
    assert without["passed"] is False  # missing the SOL bar → cannot deploy
