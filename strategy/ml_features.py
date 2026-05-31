"""
Leak-free feature engineering for the ML next-period return predictor.

The whole point of this module is that *every* column at bar ``t`` is a function
of information available no later than the close of bar ``t`` — exactly the
information set the TSMOM position at bar ``t`` already uses (see
``strategy.tsmom``). The label is the return realised over the *next* bar
(``close_{t+1}/close_t - 1``), so a model trained on these features and labels is
causal: it predicts t→t+1 from data through t.

Two leak traps this module is built to avoid:

  * **Rolling/expanding windows only look backward.** Realised vol, the volume
    ratio and the DVOL z-score all use ``rolling``/``expanding`` over past bars
    (the current bar is the right edge, never the centre). No ``.shift(-k)``
    anywhere except to *build the label*.
  * **As-of joins for slower series.** Funding (8h cadence) and DVOL (its own
    print cadence) are reindexed onto the 1h grid with ``method="ffill"`` so a
    value only becomes visible at or after its own timestamp — never before.

Features (all per-asset, scale-free so several assets can be pooled):
  * tsmom_<lb>      : trailing log return over lb bars (the raw TSMOM signal
                      before the sign() — 1d/5d/21d/63d horizons)
  * tsmom_sign_<lb> : sign of that trailing return (the textbook TSMOM signal)
  * rvol_<w>        : annualised realised vol over w bars (24/72/168/336)
  * iv_z            : causal expanding z-score of the DVOL implied-vol index
                      (NaN where the asset has no DVOL — only BTC/ETH do)
  * funding         : most-recent funding rate as-of bar t (signed per-8h rate)
  * funding_z       : causal expanding z-score of funding
  * vol_ratio       : volume_t / mean(volume over trailing 20 bars)
  * dow, hour       : calendar (day-of-week 0-6, hour-of-day 0-23)
  * ret_1, ret_24   : trailing 1-bar and 24-bar simple returns (short-horizon
                      autocorrelation the GBM can exploit if it exists)

The label columns produced alongside:
  * y_sign : sign of the next-bar return  (+1 / -1; 0-returns dropped)
  * y_ret  : the next-bar simple return    (regression target / magnitude)
  * fwd_ret: alias of y_ret kept explicitly for the backtest's PnL accounting
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.csv_loader import load_multiple_csv

# Horizons (in 1h bars) for the multi-lookback TSMOM features.
TSMOM_LOOKBACKS = (24, 120, 504, 1512)        # 1d, 5d, 21d, 63d
RVOL_WINDOWS = (24, 72, 168, 336)             # 1d, 3d, 7d, 14d
VOLUME_MA = 20
BARS_PER_YEAR = 24 * 365

# Which cache base name each engine symbol maps to for the alt-data series.
_DVOL_FOR = {"BTC_USDT_USDT": "BTC", "ETH_USDT_USDT": "ETH"}   # SOL has no DVOL
_FUNDING_FOR = {"BTC_USDT_USDT": "BTC", "ETH_USDT_USDT": "ETH", "SOL_USDT_USDT": "SOL"}

FEATURE_COLUMNS = (
    [f"tsmom_{lb}" for lb in TSMOM_LOOKBACKS]
    + [f"tsmom_sign_{lb}" for lb in TSMOM_LOOKBACKS]
    + [f"rvol_{w}" for w in RVOL_WINDOWS]
    + ["iv_z", "funding", "funding_z", "vol_ratio", "ret_1", "ret_24", "dow", "hour"]
)
CATEGORICAL = ["dow", "hour"]


def _causal_expanding_z(s: pd.Series, min_periods: int = 24 * 30) -> pd.Series:
    """Expanding (past+present only) z-score. z[t] uses observations through t,
    so it is known at bar t — the same construction strategy.iv_overlay uses."""
    mean = s.expanding(min_periods=min_periods).mean()
    std = s.expanding(min_periods=min_periods).std(ddof=0)
    return ((s - mean) / std.replace(0.0, np.nan))


def build_features(
    df: pd.DataFrame,
    dvol_close: pd.Series | None = None,
    funding: pd.Series | None = None,
) -> pd.DataFrame:
    """Build the leak-free feature+label frame for one asset's OHLCV.

    ``dvol_close``/``funding`` are the optional alt-data series (own timestamps);
    they are as-of joined (ffill) onto df's 1h grid so a value is only visible at
    or after its own print. Returns a frame indexed by df.index with the
    FEATURE_COLUMNS plus the label columns (y_sign, y_ret, fwd_ret). Warm-up rows
    where the longest lookback is undefined are left as NaN (the model layer drops
    incomplete rows); the last row is dropped (no next bar to label)."""
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    log_close = np.log(close)
    out = pd.DataFrame(index=df.index)

    # ── TSMOM multi-lookback (trailing log return + its sign) ──────────────
    for lb in TSMOM_LOOKBACKS:
        trail = log_close - log_close.shift(lb)        # uses close_t and close_{t-lb}
        out[f"tsmom_{lb}"] = trail
        out[f"tsmom_sign_{lb}"] = np.sign(trail)

    # ── realised vol at multiple windows (annualised, backward-looking) ────
    log_ret = log_close - log_close.shift(1)
    for w in RVOL_WINDOWS:
        out[f"rvol_{w}"] = log_ret.rolling(w).std(ddof=0) * np.sqrt(BARS_PER_YEAR)

    # ── short-horizon trailing returns (autocorrelation features) ──────────
    out["ret_1"] = close.pct_change(1)
    out["ret_24"] = close.pct_change(24)

    # ── IV overlay signal: causal DVOL z-score, as-of joined ───────────────
    if dvol_close is not None and len(dvol_close):
        z = _causal_expanding_z(dvol_close.astype(float))
        out["iv_z"] = z.reindex(out.index, method="ffill")
    else:
        out["iv_z"] = np.nan                            # asset has no DVOL (e.g. SOL)

    # ── funding rate (as-of) and its causal z-score ───────────────────────
    if funding is not None and len(funding):
        f = funding.astype(float).reindex(out.index, method="ffill")
        out["funding"] = f
        out["funding_z"] = _causal_expanding_z(f)
    else:
        out["funding"] = np.nan
        out["funding_z"] = np.nan

    # ── volume ratio vs trailing 20-bar mean (current bar included) ────────
    vol_ma = volume.rolling(VOLUME_MA).mean()
    out["vol_ratio"] = volume / vol_ma.replace(0.0, np.nan)

    # ── calendar features ──────────────────────────────────────────────────
    out["dow"] = out.index.dayofweek.astype("int16")
    out["hour"] = out.index.hour.astype("int16")

    # ── labels: NEXT-bar return (the only forward-looking line in the file) ─
    fwd_ret = close.shift(-1) / close - 1.0
    out["fwd_ret"] = fwd_ret
    out["y_ret"] = fwd_ret
    out["y_sign"] = np.sign(fwd_ret)

    # Drop the final bar (no next-bar label). Warm-up NaNs are kept for the
    # model layer to handle (LightGBM consumes NaN natively; sklearn paths drop).
    return out.iloc[:-1]


def load_feature_panel(
    cache_dir: str | Path = "data/cache",
    symbols: tuple[str, ...] = ("BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"),
    timeframe: str = "1h",
) -> dict[str, pd.DataFrame]:
    """Build the per-asset feature/label frames for the whole universe from the
    CSV cache. Pulls DVOL (BTC/ETH) and full-history funding (all three) from the
    same cache via their canonical loaders. Returns {symbol -> feature frame}."""
    data = load_multiple_csv(cache_dir, list(symbols), timeframe)
    if not data:
        raise FileNotFoundError(f"No OHLCV files for {symbols} in {cache_dir}")

    # Lazy imports so the module loads even if a downloader file is absent.
    dvols: dict[str, pd.Series] = {}
    fundings: dict[str, pd.Series] = {}
    try:
        from data.download_dvol import load_dvol_csv
        for sym, cur in _DVOL_FOR.items():
            try:
                dvols[sym] = load_dvol_csv(cur, timeframe)["dvol_close"]
            except (FileNotFoundError, KeyError):
                pass
    except ImportError:
        pass
    try:
        from data.download_funding_history import load_funding_full
        for sym, base in _FUNDING_FOR.items():
            try:
                fundings[sym] = load_funding_full(base)
            except FileNotFoundError:
                pass
    except ImportError:
        pass

    return {
        sym: build_features(df, dvols.get(sym), fundings.get(sym))
        for sym, df in data.items()
    }


def stack_panel(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pool the per-asset frames into one training frame, tagging each row with
    its source asset (a categorical the model may use). The timestamp is kept as a
    column ``ts`` so the time-series CV can split chronologically across the pool;
    rows are sorted by (ts, asset) so an expanding split never trains on a bar at
    or after the test bar for *any* asset."""
    frames = []
    for sym, f in panel.items():
        g = f.copy()
        g["asset"] = sym
        g["ts"] = g.index
        frames.append(g)
    stacked = pd.concat(frames, ignore_index=True)
    return stacked.sort_values(["ts", "asset"]).reset_index(drop=True)
