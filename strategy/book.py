"""
Book v2 — the unified composition layer. See ``docs/design_book_v2.md``.

Turns the per-asset OHLCV book into one set of executable target weights by
composing the architecture-v2 modules in a single, explicit, leak-free pipeline:

  ① tsmom_signals      — per-sleeve causal momentum signal + vol-target sizing
  ② ensemble_position  — per-sleeve conviction modulation by DSR-shrunk overlays
  ③ HRP / equal        — capital split across sleeves (Σ = 1), leak-free rolling
  ④ regime gate        — book-level {0,1} risk switch (shifted 1 bar)
                ↓
   target_s(t) = gate(t) · W_s(t) · pos_s(t)

This is *composition only* — it introduces no new alpha; its sole job is to
assemble validated pieces correctly. With every overlay off (`components=None`,
`capital="equal"`, `regime=None`) it reduces **exactly** to the equal-capital
TSMOM book (`backtest_tsmom_portfolio`), so it ships inert.

Information-set discipline (the leak-free guarantee): the signal ``pos_s`` is
decided from prices through bar ``t``; the capital weight ``W`` and the gate are
estimated only from sleeve returns strictly before ``t`` (rolling exclusive
window for ``W``; ``gate.shift(1)`` for the gate, since ``sleeve_returns`` are
forward returns realised over t→t+1). Every factor multiplied at decision-bar
``t`` therefore depends only on information known at ``t`` — verified by a
last-bar perturbation test.

Pure numpy/pandas, no persisted state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis.portfolio_opt import sleeve_returns
from strategy.ensemble import Component, ensemble_position
from strategy.hrp import hrp_estimator
from strategy.regime import RegimeParams, regime_gate
from strategy.tsmom import TsmomParams, tsmom_signals

__all__ = ["BookConfig", "book_target_series", "latest_book_targets"]


@dataclass
class BookConfig:
    """Configuration for the composed book.

    Attributes:
        tsmom: the validated TSMOM backbone params (per sleeve).
        capital: capital-split scheme across sleeves — ``"equal"`` (current
            default behaviour) or ``"hrp"`` (Hierarchical Risk Parity).
        hrp_window: rolling window (bars) for the HRP covariance estimate.
        hrp_rebalance: bars between HRP weight updates (held in between).
        regime: crisis-gate params; ``None`` = gate always open (never cash).
        components: optional factory ``(symbol, sleeve_signals) -> list[Component]``
            supplying per-sleeve ensemble overlays. ``None`` = no overlays, so
            each sleeve's position is exactly its TSMOM position.
        fee_bps, slippage_bps, funding_bps: cost params for the sleeve-return
            estimate feeding HRP / regime (matched to the backtest defaults).
    """

    tsmom: TsmomParams = field(
        default_factory=lambda: TsmomParams(lookback=720, vol_window=336, rebalance=24)
    )
    capital: str = "equal"
    hrp_window: int = 720
    hrp_rebalance: int = 24
    regime: RegimeParams | None = None
    components: Callable[[str, pd.DataFrame], list[Component]] | None = None
    fee_bps: float = 5.5
    slippage_bps: float = 5.0
    funding_bps: float = 0.0


def _sleeve_positions(data: dict, config: BookConfig) -> dict[str, pd.Series]:
    """Per-sleeve ensemble-modulated target exposure (fraction of sleeve capital).

    With ``config.components is None`` this is exactly ``tsmom_signals`` position
    column for each sleeve (the regression-guard path)."""
    out: dict[str, pd.Series] = {}
    for sym, df in data.items():
        sig = tsmom_signals(df, config.tsmom)
        comps = config.components(sym, sig) if config.components else []
        out[sym] = ensemble_position(sig, comps)
    return out


def _rolling_capital_weights(
    rets: pd.DataFrame, scheme: str, window: int, rebalance: int
) -> pd.DataFrame:
    """Leak-free rolling capital weights (rows sum to 1), mirroring
    ``analysis.portfolio_opt.build_weights``: recomputed on rebalance bars from
    the strictly-prior window ``rets.iloc[t-window:t]`` and forward-filled.

    ``scheme="equal"`` returns a constant 1/N every bar (the equal-capital
    baseline); ``scheme="hrp"`` uses the HRP estimator.
    """
    k = rets.shape[1]
    n = len(rets)
    if scheme == "equal":
        return pd.DataFrame(1.0 / k, index=rets.index, columns=rets.columns)
    if scheme != "hrp":
        raise ValueError(f"unknown capital scheme {scheme!r}; choose 'equal' or 'hrp'")

    rows: dict = {}
    last = np.full(k, 1.0 / k)
    for t in range(0, n, max(1, rebalance)):
        if t < window or t < k + 1:
            w = np.full(k, 1.0 / k)
        else:
            w = hrp_estimator(rets.iloc[max(0, t - window) : t].to_numpy(), last)
        last = w
        rows[rets.index[t]] = w
    W = pd.DataFrame.from_dict(rows, orient="index", columns=rets.columns)
    return W.reindex(rets.index).ffill()


def book_target_series(data: dict, config: BookConfig | None = None) -> dict:
    """Compose the full per-symbol book target-weight time series.

    Returns a dict with:
        targets:         T×N DataFrame, target book weight per symbol per bar
        capital_weights: T×N HRP/equal capital split (rows sum to 1)
        gate:            book-level {0,1} regime gate (already shifted/aligned)
        sleeve_positions: T×N per-sleeve ensemble-modulated exposure

    The composition identity is ``targets = gate · capital_weights ·
    sleeve_positions`` (broadcast over sleeves), all aligned on the common index.
    """
    config = config or BookConfig()

    # ① + ② per-sleeve ensemble-modulated positions
    pos = _sleeve_positions(data, config)
    pos_frame = pd.DataFrame(pos)

    # sleeve net returns drive ③ capital weights and ④ the regime gate
    rets = sleeve_returns(
        data, config.tsmom, config.fee_bps, config.slippage_bps, config.funding_bps
    )

    # align signal frame to the sleeve-return common index (drops warmup/ragged ends)
    idx = rets.index.intersection(pos_frame.dropna(how="any").index)
    rets = rets.loc[idx]
    pos_frame = pos_frame.loc[idx, rets.columns]

    # ③ capital split (leak-free rolling, rows sum to 1)
    W = _rolling_capital_weights(rets, config.capital, config.hrp_window, config.hrp_rebalance)

    # ④ regime gate — computed from sleeve returns, applied one bar later so the
    #    gate in force at t used only returns realised through t-1 (leak-free).
    if config.regime is not None:
        gate = regime_gate(rets, config.regime).shift(1).fillna(1.0)
    else:
        gate = pd.Series(1.0, index=rets.index)

    # compose: target_s(t) = gate(t) · W_s(t) · pos_s(t)
    targets = pos_frame.multiply(W, axis=1).multiply(gate, axis=0)

    return {
        "targets": targets,
        "capital_weights": W,
        "gate": gate,
        "sleeve_positions": pos_frame,
    }


def latest_book_targets(data: dict, config: BookConfig | None = None) -> dict:
    """The live daily-rebalance decision: composed target book weight per symbol
    at the most recent bar, ready to diff against live positions and feed to the
    Almgren–Chriss scheduler.

    Mirrors ``tsmom.latest_target_positions`` but returns the *fully composed*
    book weight (after ensemble modulation, capital split, and the regime gate).
    """
    series = book_target_series(data, config)
    targets = series["targets"]
    if targets.empty:
        return {}
    last = targets.iloc[-1]
    asof = targets.index[-1]
    return {sym: {"target_weight": float(last[sym]), "asof": asof} for sym in targets.columns}
