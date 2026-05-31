"""
Time-Series Momentum (TSMOM)  —  Moskowitz, Ooi, Pedersen (2012).

Unlike the EMA-cross strategy (which keys off moving-average crossovers and was
shown to have ~zero edge on real BTC/ETH/SOL 1h data), TSMOM keys off the *sign
of the trailing N-period return* and sizes positions by inverse realised
volatility (vol-targeting).

Signal at bar t:
    direction_t = sign( close_t / close_{t-lookback} - 1 )      (+1 / -1 / 0)
    weight_t    = target_vol / realised_vol_t                   (vol-targeting)
    position_t  = direction_t * clip(weight_t, 0, max_leverage)

Positions are held for `holding` bars (default: rebalance every bar). All signals
use only past data (lookback return ends at the current close; the position is
applied to the *next* bar's return), so the backtest is causal / leak-free.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class TsmomParams:
    """Configuration for the Time-Series Momentum strategy.

    Defaults are the textbook starting point; the validated *deployable* config
    is ``lookback=720, vol_window=336, target_vol=0.20, max_leverage=1.0,
    rebalance=24`` (daily) on the BTC/ETH/SOL book. See STRATEGY.md. The
    signal-enhancement knobs (``skip``, ``decay_halflife``, ``vol_scales``) all
    default to baseline-equivalent values, so an unset instance reproduces the
    plain MOP-2012 strategy.

    Attributes:
        lookback: Trailing-return window in bars (168h = 7d on 1h).
        lookbacks: Optional tuple of horizons to blend; overrides ``lookback``.
        vol_window: Realised-vol estimation window in bars.
        target_vol: Annualised volatility target for each position.
        max_leverage: Cap on the absolute position weight.
        rebalance: Bars between position updates (1 = every bar; 24 = daily).
        bars_per_year: Bars per year, for annualising vol (1h → 24*365).
        min_periods: Bars required before trading (defaults to the warmup max).
        skip: Skip the most recent ``skip`` bars before measuring momentum
            (12-1 style; avoids short-term reversal). 0 = baseline.
        decay_halflife: If set, exponentially weight the per-bar returns in the
            lookback window by this halflife instead of a uniform endpoint
            return. None = uniform baseline.
        vol_scales: If set, estimate realised vol at these sampling steps (bars,
            e.g. ``(1, 4, 24)`` = 1h/4h/daily) and average — multi-scale vol
            targeting. None = single-scale (1h) baseline.
        book_target_vol: If set, scale the *aggregate* book returns to this
            annualised vol (constant ex-ante portfolio vol). Composes after
            per-sleeve vol-targeting and capital weighting. None = off.
        book_vol_window: Bars for the realised book-vol estimate behind the
            book-level scalar.
        book_lev_min / book_lev_max: Clip bounds on the book-level leverage
            scalar (the cap stops a quiet tape from over-levering the book).
    """

    lookback: int = 168  # trailing return window (bars). 168h = 7d on 1h.
    lookbacks: tuple[int, ...] | None = None  # if set, blend these horizons
    vol_window: int = 168  # realised-vol estimation window (bars).
    target_vol: float = 0.20  # annualised vol target for the position.
    max_leverage: float = 2.0  # cap on |position weight|.
    rebalance: int = 1  # bars between position updates (1 = every bar).
    bars_per_year: int = 24 * 365  # 1h bars per year, for annualising vol.
    min_periods: int | None = None  # require this many bars before trading.
    # ── signal-enhancement knobs (all default to baseline-equivalent) ──────────
    skip: int = 0  # skip the most recent `skip` bars before measuring
    #   momentum (12-1 style: avoids short-term reversal).
    decay_halflife: float | None = None  # if set, weight the per-bar returns in the
    #   lookback window by an exp decay of this halflife
    #   (recent weighted more) instead of a uniform
    #   endpoint-to-endpoint return.
    vol_scales: tuple[int, ...] | None = None  # if set, estimate realised vol at
    #   these sampling steps (in bars, e.g. (1,4,24) =
    #   1h/4h/daily) and average — multi-scale vol
    #   targeting. None = single-scale (1h) baseline.
    # ── book-level (portfolio) vol targeting (all default to off) ──────────────
    book_target_vol: float | None = None  # if set, scale aggregate book returns
    #   to this annualised vol. None = off (per-sleeve
    #   targeting only — current behaviour).
    book_vol_window: int = 168  # bars for the realised book-vol estimate.
    book_lev_min: float = 0.0  # floor on the book-level leverage scalar.
    book_lev_max: float = 2.0  # cap so a quiet tape can't over-lever the book.
    # ── vol estimator (Study N) ─────────────────────────────────────────────────
    vol_estimator: str = "realised"  # "realised" (default) | "ewma"
    ewma_lam: float = 0.94  # EWMA decay (RiskMetrics default). Ignored for realised.

    def horizons(self) -> tuple[int, ...]:
        """The lookback window(s) actually used. A non-empty ``lookbacks`` tuple
        overrides the scalar ``lookback`` (multi-horizon blend); otherwise the
        single ``lookback`` is used."""
        return tuple(self.lookbacks) if self.lookbacks else (self.lookback,)


def realised_vol(close: pd.Series, window: int, bars_per_year: int) -> pd.Series:
    """Annualised realised volatility of log returns over a rolling window."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window).std(ddof=0) * np.sqrt(bars_per_year)


def book_vol_scalar(
    port_returns: pd.Series,
    target_vol: float,
    window: int,
    bars_per_year: int,
    lev_min: float,
    lev_max: float,
) -> pd.Series:
    """Causal book-level leverage scalar ``s_t = target_vol / realised_vol_t``.

    Each TSMOM sleeve is independently vol-targeted, but the *portfolio* vol is
    ``target_vol · sqrt((1 + (N-1)·ρ̄) / N)`` — it drifts with the realised
    average cross-sleeve correlation ρ̄, which in crypto spikes toward 1 in
    stress, so the book runs hottest exactly when diversification has failed.
    This scalar re-targets the aggregate book to a constant ex-ante vol.

    The realised book vol at bar t is the std of ``port_returns`` over the
    trailing ``window`` bars (annualised), clipped to ``[lev_min, lev_max]``.
    This is the *contemporaneous* scalar — it uses the return at t itself, so to
    stay leak-free the **caller must apply it with a one-bar lag**: multiply the
    aggregate book return at t by ``s.shift(1)`` (the backtest path), or, live,
    read the latest scalar off the equity curve reconstructed through the last
    *completed* bar and apply it to the next rebalance. The first ``window``
    bars have insufficient history → scalar 1.0 (book unscaled); a zero-vol
    window likewise leaves the book unscaled.

    Returns a per-bar Series aligned to ``port_returns.index``.
    """
    idx = port_returns.index
    if target_vol is None or len(port_returns) == 0:
        return pd.Series(1.0, index=idx)
    per_bar_vol = port_returns.rolling(window).std(ddof=0) * np.sqrt(bars_per_year)
    scalar = target_vol / per_bar_vol
    scalar = scalar.replace([np.inf, -np.inf], np.nan)
    scalar = scalar.clip(lower=lev_min, upper=lev_max)
    # Insufficient history (or a zero-vol window) → leave the book unscaled.
    return scalar.fillna(1.0)


def multiscale_vol(
    close: pd.Series, window: int, scales: tuple[int, ...], bars_per_year: int
) -> pd.Series:
    """Annualised realised vol combined across several sampling frequencies.

    For each scale ``s`` (in bars) we form the s-bar overlapping log return
    (sampled every bar), take its rolling std over ``window`` bars, and annualise
    it by sqrt(bars_per_year / s) — there are bars_per_year/s non-overlapping
    s-bar periods per year. The per-scale estimates are then averaged.

    Under IID returns every scale gives the same annualised number, so a
    multi-scale estimate only differs from the single-scale ``realised_vol`` when
    returns are autocorrelated across horizons (vol clustering, mean reversion) —
    exactly the information a multi-scale vol target is meant to capture. With
    ``scales=(1,)`` it reduces bit-for-bit to ``realised_vol``. Causal: every term
    uses only past/present closes."""
    log_close = np.log(close)
    vols = []
    for s in scales:
        ret_s = log_close - log_close.shift(s)  # s-bar log return
        sd = ret_s.rolling(window).std(ddof=0)
        vols.append(sd * np.sqrt(bars_per_year / s))
    return sum(vols) / len(vols)


def ewma_vol(
    close: pd.Series, lam: float, bars_per_year: int, min_periods: int = 5
) -> pd.Series:
    """EWMA (RiskMetrics) one-step-ahead annualised volatility forecast.

    σ²_t = λ·σ²_{t-1} + (1-λ)·r²_{t-1}  where r_{t-1} = log(close_{t-1}/close_{t-2})

    The forecast σ_t is available *before* bar t is consumed (uses data through
    t-1 only), making it leak-free for vol-targeting the t→t+1 position.

    Parameters
    ----------
    close : pd.Series
        Price series (close or equivalent).
    lam : float
        EWMA decay factor.  λ=0.94 is the J.P. Morgan RiskMetrics default for
        daily data; λ=0.97 for weekly / slower decay.
    bars_per_year : int
        Annualisation factor (e.g. 8760 for hourly, 365 for daily).
    min_periods : int
        Bars of history required before the first valid estimate.  Returns NaN
        before this many bars have been seen.

    Returns
    -------
    pd.Series aligned to ``close.index``, annualised EWMA volatility forecast.
    The first ``min_periods`` entries are NaN.  No future data is used.
    """
    log_ret = np.log(close / close.shift(1))   # r_t = log(p_t / p_{t-1})
    # Recursive EWMA variance: σ²_t = λ·σ²_{t-1} + (1-λ)·r²_{t-1}
    # We shift the squared return by 1 so that σ²_t uses r through t-1 only.
    r2 = (log_ret ** 2).shift(1)               # r²_{t-1}: no look-ahead
    # pandas ewm with adjust=False computes the standard recursive EWMA
    var_ewma = r2.ewm(alpha=1.0 - lam, adjust=False, min_periods=min_periods).mean()
    # Clamp negatives from floating-point before sqrt
    var_ewma = var_ewma.clip(lower=0.0)
    return np.sqrt(var_ewma * bars_per_year)


def _trailing_momentum(
    close: pd.Series, lookback: int, skip: int, decay_halflife: float | None
) -> pd.Series:
    """Signed momentum *strength* over the trailing ``lookback`` bars, the window
    ending ``skip`` bars before the current bar.

    * ``decay_halflife is None`` (baseline): the plain endpoint-to-endpoint log
      return over [t-skip-lookback, t-skip] — every bar weighted equally, identical
      in sign to ``close.shift(skip)/close.shift(skip+lookback) - 1``.
    * ``decay_halflife`` set: the exponentially-weighted mean of the per-bar log
      returns in the window, weight w_k = 2^(-k/halflife) on the return k bars
      before the window end (most recent dominates). As halflife → ∞ the weights
      flatten to uniform and the sign converges to the endpoint return.

    Causal: bar t uses only returns at or before t-skip. The *sign* of the returned
    strength series is the momentum direction (callers take np.sign)."""
    log_close = np.log(close)
    if decay_halflife is None:
        return log_close.shift(skip) - log_close.shift(skip + lookback)
    lr = (log_close - log_close.shift(1)).shift(skip)  # per-bar log ret, ended `skip` back
    w = np.exp(-np.log(2.0) * np.arange(lookback) / float(decay_halflife))
    w = w / w.sum()  # normalise → weighted mean
    arr = np.nan_to_num(lr.to_numpy(), nan=0.0)
    # convolve[n] = Σ_k w[k]·arr[n-k] — w[0] weights the most recent return arr[n].
    wm = np.convolve(arr, w)[: len(arr)]
    return pd.Series(wm, index=close.index)


def funding_drag(
    index, position: pd.Series, funding_bps: float, funding_hours: tuple[int, ...] = (0, 8, 16)
) -> pd.Series:
    """Conservative two-sided funding cost charged on |position| (notional
    fraction) at each 8h settlement bar (00:00/08:00/16:00 UTC by default).

    Turnover-only costs miss this entirely, which is fine for a strategy that is
    ~1% in market (EMA-cross) but NOT for a near-always-in vol-targeted book like
    TSMOM: it holds through every settlement and pays funding on the held
    notional. Modelled as a drag both ways (we do not have multi-year real
    funding history), so it is an upper bound on the true funding cost — a short
    leg during positive funding would actually *earn* it."""
    if funding_bps == 0.0 or not isinstance(index, pd.DatetimeIndex):
        return pd.Series(0.0, index=index)
    settle = (index.minute == 0) & index.hour.isin(funding_hours)
    return position.abs() * np.where(settle, funding_bps / 10_000.0, 0.0)


def tsmom_signals(df: pd.DataFrame, params: TsmomParams | None = None) -> pd.DataFrame:
    """
    Return a DataFrame aligned to df.index with columns:
        direction : signed momentum signal in [-1, +1]
        vol       : annualised realised vol estimate
        weight    : vol-targeted, leverage-capped position weight (>= 0)
        position  : direction * weight  (the signed target exposure)

    With a single lookback ``direction`` is the textbook +1/-1/0 sign of the
    trailing return. With a multi-horizon blend (``lookbacks`` set) it is the
    *mean* of each horizon's sign — a conviction score in [-1, +1] that scales
    the position down when horizons disagree (e.g. 2-of-3 long → +1/3). Blending
    several lookbacks is the standard MOP-2012 robustness device: it removes the
    single-lookback choice as an overfit lever.

    `position` is the exposure decided *at the close of bar t*; a leak-free
    backtest applies it to the return realised from t -> t+1.
    """
    p = params or TsmomParams()
    close = df["close"].astype(float)

    horizons = p.horizons()
    signs = [
        np.sign(_trailing_momentum(close, lb, p.skip, p.decay_halflife)).fillna(0.0)
        for lb in horizons
    ]
    direction = sum(signs) / len(signs)  # mean sign across horizons, in [-1, 1]

    if p.vol_estimator == "ewma":
        vol = ewma_vol(close, p.ewma_lam, p.bars_per_year)
    elif p.vol_scales:
        vol = multiscale_vol(close, p.vol_window, p.vol_scales, p.bars_per_year)
    else:
        vol = realised_vol(close, p.vol_window, p.bars_per_year)
    weight = (p.target_vol / vol).clip(upper=p.max_leverage)
    weight = weight.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    position = direction * weight

    # Rebalance throttle: update the position only on every `rebalance`-th bar and
    # HOLD it in between (forward-fill). Hourly vol-retargeting churns the book for
    # noise — re-targeting daily is both more realistic (no live desk re-trades a
    # position every hour) and far cheaper. Forward-filling from past rebalance
    # bars is causal / leak-free.
    if p.rebalance > 1:
        grid = (np.arange(len(position)) % p.rebalance) == 0
        position = position.where(grid).ffill().fillna(0.0)
        direction = direction.where(grid).ffill().fillna(0.0)

    # Warmup must cover the longest momentum window (lookback + skip, + 1 for the
    # per-bar diff in the decay path) AND the vol estimator (window + the largest
    # vol scale's lag). Everything before is partial/undefined → forced flat. With
    # baseline knobs (skip=0, no decay, single-scale) this is the original
    # max(max(horizons), vol_window).
    mom_need = max(horizons) + p.skip + (1 if p.decay_halflife is not None else 0)
    vol_need = p.vol_window + (max(p.vol_scales) - 1 if p.vol_scales else 0)
    warmup = max(mom_need, vol_need) if p.min_periods is None else p.min_periods
    position.iloc[:warmup] = 0.0
    direction.iloc[:warmup] = 0.0

    return pd.DataFrame(
        {"direction": direction, "vol": vol, "weight": weight, "position": position},
        index=df.index,
    )


def backtest_tsmom(
    df: pd.DataFrame,
    params: TsmomParams | None = None,
    fee_bps: float = 5.5,
    slippage_bps: float = 5.0,
    funding_bps: float = 0.0,
    initial_equity: float = 10_000.0,
) -> dict:
    """
    Vectorised, leak-free TSMOM backtest on a single OHLCV series.

    Position decided at close of bar t is applied to the bar t -> t+1 return.
    Transaction costs (fee + slippage) are charged on the *change* in position
    each bar (turnover * cost); ``funding_bps`` (per 8h settlement) additionally
    charges the holding cost on |position| — important for this near-always-in
    book. Returns a metrics dict plus the equity curve.
    """
    p = params or TsmomParams()
    sig = tsmom_signals(df, p)
    close = df["close"].astype(float)

    # Return realised over the next bar (close-to-close), aligned to decision bar.
    fwd_ret = close.shift(-1) / close - 1.0
    pos = sig["position"]

    gross = pos * fwd_ret  # strategy return before costs

    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    turnover = pos.diff().abs().fillna(pos.abs())  # first bar = cost to open
    funding = funding_drag(df.index, pos, funding_bps)
    costs = turnover * cost_rate + funding

    net = (gross - costs).fillna(0.0)
    equity = initial_equity * (1.0 + net).cumprod()

    # ── metrics ──────────────────────────────────────────────────────
    active = net[sig["direction"] != 0]
    n_bars = int((sig["direction"] != 0).sum())
    ann = p.bars_per_year

    mean = active.mean() if len(active) else 0.0
    std = active.std(ddof=0) if len(active) else 0.0
    sharpe = (mean / std * np.sqrt(ann)) if std > 0 else 0.0

    downside = active[active < 0].std(ddof=0) if len(active) else 0.0
    sortino = (mean / downside * np.sqrt(ann)) if downside > 0 else 0.0

    roll_max = equity.cummax()
    max_dd = float(((equity - roll_max) / roll_max).min()) if len(equity) else 0.0

    total_return = float(equity.iloc[-1] / initial_equity - 1.0) if len(equity) else 0.0
    years = max(n_bars / ann, 1e-9)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else -1.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_dd,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else 0.0,
        "bars_in_market": n_bars,
        "total_bars": len(df),
        "exposure": n_bars / len(df) if len(df) else 0.0,
        "avg_turnover": float(turnover.mean()),
        "total_cost_drag": float(costs.sum()),
        "total_funding_drag": float(funding.sum()),
        "final_equity": float(equity.iloc[-1]) if len(equity) else initial_equity,
        "equity_curve": equity,
    }


def tsmom_net_returns(
    df: pd.DataFrame,
    params: TsmomParams | None = None,
    fee_bps: float = 5.5,
    slippage_bps: float = 5.0,
    funding_bps: float = 0.0,
) -> pd.Series:
    """
    Per-bar net return series of a single-asset TSMOM book (gross − costs),
    indexed by df.index. This is the building block for a pooled portfolio:
    position decided at close of t earns over t→t+1, transaction cost charged on
    turnover and (optionally) funding charged on |position| each 8h settlement.
    """
    p = params or TsmomParams()
    sig = tsmom_signals(df, p)
    close = df["close"].astype(float)
    fwd_ret = close.shift(-1) / close - 1.0
    pos = sig["position"]
    gross = pos * fwd_ret
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    turnover = pos.diff().abs().fillna(pos.abs())
    funding = funding_drag(df.index, pos, funding_bps)
    return (gross - turnover * cost_rate - funding).fillna(0.0)


def latest_target_position(df: pd.DataFrame, params: TsmomParams | None = None) -> dict:
    """
    The live decision for a single asset: the signed target position weight at the
    most recent bar, ready to execute. Because `tsmom_signals` already applies the
    rebalance forward-fill, the last value IS the correctly-held position — on a
    non-rebalance bar it returns the position carried from the last rebalance bar,
    so a live loop can call this every bar and only trades when the target moves.

    Returns a dict with the decision and the diagnostics behind it:
        direction : signed momentum conviction in [-1, +1]
        weight    : vol-targeted, leverage-capped sizing factor (>= 0)
        position  : direction * weight = the target exposure (fraction of equity)
        vol       : annualised realised vol used for the vol-target
        asof      : timestamp of the decision bar
    """
    p = params or TsmomParams()
    sig = tsmom_signals(df, p)
    last = sig.iloc[-1]
    return {
        "direction": float(last["direction"]),
        "weight": float(last["weight"]),
        "position": float(last["position"]),
        "vol": float(last["vol"]) if pd.notna(last["vol"]) else float("nan"),
        "asof": df.index[-1],
    }


def latest_target_positions(data: dict, params: TsmomParams | None = None) -> dict:
    """Live target position weight per asset — the operational daily-rebalance
    decision for the whole book. Maps symbol -> the `latest_target_position` dict.
    Equal-capital sizing means each asset's notional = (equity / n_assets) *
    position (the caller applies the capital split)."""
    return {sym: latest_target_position(df, params) for sym, df in data.items()}


def backtest_tsmom_portfolio(
    data: dict,
    params: TsmomParams | None = None,
    fee_bps: float = 5.5,
    slippage_bps: float = 5.0,
    funding_bps: float = 0.0,
    initial_equity: float = 10_000.0,
) -> dict:
    """
    Diversified, equal-capital TSMOM portfolio across several assets.

    TSMOM's documented edge (Moskowitz-Ooi-Pedersen 2012) is a *cross-sectional*
    effect: each asset is independently vol-targeted, then capital is split
    equally and the per-asset net returns are averaged each bar. Because each leg
    already targets the same vol, equal-weighting N imperfectly-correlated legs
    cuts portfolio vol toward target/sqrt(N_eff) — the diversification that lifts
    the risk-adjusted return (and the t-stat) above any single name.

    `data` maps symbol -> OHLCV DataFrame. Legs are aligned on their common
    (intersection) index so every bar averages the same set of assets. Returns
    portfolio metrics plus the per-asset net-return frame.
    """
    p = params or TsmomParams()
    rets = {
        sym: tsmom_net_returns(df, p, fee_bps, slippage_bps, funding_bps)
        for sym, df in data.items()
    }
    frame = pd.DataFrame(rets).dropna(how="all")
    # Common index: average only bars where every leg has a value, so the weight
    # per asset is constant (avoids a leg silently dropping in/out of the mix).
    frame = frame.dropna(how="any")
    if frame.empty:
        return {"error": "no overlapping bars across assets"}

    port = frame.mean(axis=1)  # equal-capital split -> mean of per-asset returns

    # Optional book-level vol targeting: re-scale the aggregate book to a
    # constant ex-ante vol *after* per-sleeve targeting and capital weighting.
    # The scalar is contemporaneous, so apply it lagged one bar (shift(1)) to
    # stay leak-free — the leverage for bar t is set from realised book vol
    # through t-1.
    book_lev = pd.Series(1.0, index=port.index)
    if p.book_target_vol is not None:
        book_lev = book_vol_scalar(
            port,
            p.book_target_vol,
            p.book_vol_window,
            p.bars_per_year,
            p.book_lev_min,
            p.book_lev_max,
        )
        port = book_lev.shift(1).fillna(1.0) * port

    equity = initial_equity * (1.0 + port).cumprod()

    ann = p.bars_per_year
    mean = port.mean()
    std = port.std(ddof=0)
    sharpe = (mean / std * np.sqrt(ann)) if std > 0 else 0.0
    downside = port[port < 0].std(ddof=0)
    sortino = (mean / downside * np.sqrt(ann)) if downside > 0 else 0.0

    roll_max = equity.cummax()
    max_dd = float(((equity - roll_max) / roll_max).min()) if len(equity) else 0.0
    total_return = float(equity.iloc[-1] / initial_equity - 1.0) if len(equity) else 0.0
    years = max(len(frame) / ann, 1e-9)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else -1.0

    # Average pairwise correlation of the legs' returns — the diversification read.
    corr = frame.corr()
    n = len(corr)
    avg_corr = ((corr.values.sum() - n) / (n * (n - 1))) if n > 1 else 1.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_dd,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else 0.0,
        "n_assets": n,
        "avg_pairwise_corr": float(avg_corr),
        "total_bars": len(frame),
        "final_equity": float(equity.iloc[-1]) if len(equity) else initial_equity,
        "equity_curve": equity,
        "per_asset_returns": frame,
        "realised_book_vol_ann": float(port.std(ddof=0) * np.sqrt(ann)),
        "mean_book_leverage": (
            float(book_lev.shift(1).fillna(1.0).mean()) if p.book_target_vol is not None else 1.0
        ),
    }
