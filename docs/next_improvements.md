# Next Improvements — Research & Implementation Plan

> Maintained by Session 2 (Research & Planner). Always ahead of implementation.
> Last refresh: 2026-05-30. Branch state at refresh: `main` @ `38ed1bb`
> (TSMOM live daemon + portfolio sizing + heartbeat fixes all merged).
>
> **Audience:** Session 1 (implementation). Each item is specified to the point
> where it can be built without guessing: files to touch, exact signatures,
> data structures, integration points, and the expected impact / acceptance bar.
>
> **Selection rule:** every item below was checked against `git log` and the
> source tree and is *not yet implemented*. Items the project already tried and
> refuted (skip-momentum, XSMOM, ML signal, funding-arb, stat-arb, F&G/BTC.D/
> Google-Trends alpha, half-Kelly over-levering) are deliberately excluded.

---

## Current capability inventory (so we don't re-spec what exists)

| Area | Status | Where |
|------|--------|-------|
| TSMOM signal (per-asset vol-targeting, multi-horizon sign mean) | ✅ validated edge | `strategy/tsmom.py` |
| Equal-weight diversified portfolio backtest | ✅ | `backtest_tsmom_portfolio` |
| Portfolio optimiser (equal / inverse-vol / min-var / Kelly / MVO+turnover) | ✅ | `analysis/portfolio_opt.py` |
| Dynamic-risk overlays (VaR / drawdown / vol-regime / corr), gross-exposure scaler | ✅ off-by-default | `risk/manager.py`, `live/tsmom_trader.py` |
| Significance: Newey-West HAC t-stat, stationary-bootstrap Sharpe CI | ✅ | `analysis/significance.py` |
| Walk-forward reoptimisation + param-drift guard | ✅ | `analysis/reopt.py` |
| Execution: PostOnly maker entry + bounded market fallback, TWAP | ✅ | `execution/broker.py` |
| Live daemon: daily rebalance, state persistence, circuit breakers, reconciliation, heartbeat | ✅ | `live/tsmom_daemon.py` |
| Live metrics + realised-funding tracking | ✅ | `live/metrics.py` |

**Key gaps the items below close:** (1) no multiple-testing / overfitting
correction despite a large search history — the single biggest robustness risk
in this project; (2) per-asset vol-targeting but **no book-level** vol target,
so realised portfolio vol drifts with cross-sleeve correlation; (3) the maker
executor reposts at a fixed price and never chases the mid, leaving fills to
adverse selection.

---

## Item 1 — Deflated Sharpe Ratio + Probability of Backtest Overfitting (CSCV)

### Why (research grounding)
This project has run *dozens* of strategy variants (universe widening, signal
enhancements, ML, three alt-strategies, five crypto-alpha hypotheses). Every
reported Sharpe is therefore a **maximum over many trials** — the classic
selection-bias setup. The current `significance.py` controls for serial
dependence (Newey-West, stationary bootstrap) but **not** for multiple testing.
Bailey & López de Prado's **Deflated Sharpe Ratio (DSR)** corrects an observed
Sharpe for (a) the number of trials, (b) the variance of trial Sharpes, and
(c) non-normality (skew/kurtosis), yielding the probability the true Sharpe > 0.
Their **Probability of Backtest Overfitting (PBO)** via **Combinatorially
Symmetric Cross-Validation (CSCV)** measures how often the in-sample-best
configuration underperforms the median out-of-sample — a direct, model-free
overfitting probability.

- DSR paper: <https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf>
- PBO paper: <https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf>
- Reference write-up (CSCV mechanics): <https://en.wikipedia.org/wiki/Deflated_Sharpe_ratio>

### What to build
Extend `analysis/significance.py` with three pure-numpy functions and a
reporting helper, plus a `run_*` driver that scores the existing parameter
grids through CSCV.

### Files to modify / create
- **Modify** `analysis/significance.py` — add the functions below.
- **Create** `run_overfitting_audit.py` (repo root, mirrors existing `run_*`
  pattern) — builds the TSMOM param grid, computes the per-config return matrix,
  runs CSCV + DSR, writes a findings table.
- **Create** `results/OVERFITTING_FINDINGS.md` — output sink (written by driver).
- **Tests** are Session 3's job; leave a `# NOTE for tests:` docstring listing
  the invariants (see acceptance bar).

### Exact signatures
```python
def sharpe_skew_kurt(returns) -> tuple[float, float, float]:
    """Non-annualised per-period Sharpe, skew, excess-kurtosis of a return series.
    Reused by the DSR variance term."""

def expected_max_sharpe(n_trials: int, var_trial_sharpe: float) -> float:
    """E[max] of n_trials iid-Normal Sharpes with variance ``var_trial_sharpe``
    (per-period). Uses the Gumbel/extreme-value approximation:
        E[max] ≈ sqrt(var) * ((1-γ)·Z⁻¹(1-1/n) + γ·Z⁻¹(1-1/(n·e)))
    with γ the Euler-Mascheroni constant and Z⁻¹ the inverse standard normal."""

def deflated_sharpe_ratio(
    returns,
    n_trials: int,
    var_trial_sharpe: float,
    periods_per_year: float,
) -> dict:
    """Bailey-López de Prado DSR.
    Returns {
        'sr_observed_ann', 'sr_expected_max_ann', 'dsr',  # dsr = P(true SR>0)
        'skew', 'kurtosis', 'n_obs', 'n_trials',
        'significant_5pct',  # dsr > 0.95
    }
    DSR = Φ( (SR_hat - SR_exp_max) * sqrt(T-1) /
             sqrt(1 - skew·SR_hat + (kurt-1)/4 · SR_hat²) )
    where SR_hat / SR_exp_max are *per-period* (de-annualise inputs internally)."""

def cscv_pbo(
    returns_matrix,            # shape (T, N_configs); column j = config j's per-bar returns
    n_splits: int = 16,        # S in the paper; must be even
    metric: str = "sharpe",    # ranking statistic; "sharpe" | "sortino"
    seed: int = 0,
) -> dict:
    """Combinatorially Symmetric Cross-Validation probability of backtest overfit.
    Partition T rows into S contiguous, equal blocks. For each of the C(S, S/2)
    ways to choose S/2 blocks as IS (rest = OOS):
      - rank configs by ``metric`` on IS; take IS-best config n*.
      - find n*'s OOS rank; logit ω = ln( rank/(N+1-rank) ).
    PBO = fraction of combinations where the IS-best config's OOS performance is
    *below the OOS median* (ω <= 0). Returns {
        'pbo', 'n_combinations', 'logits',  # list[float]
        'oos_degradation',  # mean(OOS_SR_of_IS_best - median_OOS_SR)
    }.
    Pure numpy + itertools.combinations; no sklearn. Guard N_configs >= 2,
    S even and >= 4, and C(S,S/2) <= 12870 (S<=16) to bound runtime."""
```
Add to `format_report` (or a new `format_overfitting_report`) a text table.

### Integration into the driver
```python
# run_overfitting_audit.py — pseudocode
from strategy.tsmom import TsmomParams, tsmom_net_returns
# grid identical to existing tsmom validation grids:
grid = {"lookback": [336, 504, 720, 1008], "vol_window": [168, 336, 504],
        "target_vol": [0.15, 0.20, 0.30]}
# For one representative asset (SOL) and the diversified book:
#   cols = one column per grid config, rows = per-bar net returns on the common index
M = build_returns_matrix(data, grid)           # (T, N)
pbo = cscv_pbo(M, n_splits=16)
best_col = argmax_is_full_sample(M)            # the config we'd actually ship
dsr = deflated_sharpe_ratio(M[:, best_col], n_trials=M.shape[1],
                            var_trial_sharpe=var_of_perperiod_sharpes(M),
                            periods_per_year=BARS_PER_YEAR)
write_findings("results/OVERFITTING_FINDINGS.md", pbo, dsr)
```

### Expected impact
- **Robustness, not Sharpe.** Converts the project's gut-level "is this edge
  real?" into two numbers. Target acceptance for the shipped TSMOM config:
  **DSR > 0.95** and **PBO < 0.20** (López de Prado's informal "deploy" bar).
- If the shipped config fails (likely PBO is non-trivial given the search
  history), this is the highest-value finding the project can produce — it tells
  us whether to *reduce* the live size, not add features.
- Reusable by every future strategy proposal as a gating check before live.

### Acceptance bar / invariants (for Session 3 tests)
- `cscv_pbo` on a matrix of `N` identical columns → PBO ≈ 0.5 (no preference).
- `cscv_pbo` where column 0 dominates IS *and* OOS in every split → PBO ≈ 0.
- `deflated_sharpe_ratio(x, n_trials=1, var_trial_sharpe=0)` → DSR equals the
  one-sided p that SR>0 from a plain t-test (degenerate-no-deflation check).
- `expected_max_sharpe` monotonically increasing in `n_trials`.

---

## Item 2 — Book-level volatility targeting (constant ex-ante portfolio vol)

### Why (research grounding)
Each TSMOM sleeve is independently vol-targeted to `target_vol` (20%), but the
**portfolio** vol is `target_vol · sqrt( (1 + (N-1)·ρ̄) / N )` — it rises and
falls with the *realised average correlation* `ρ̄` between sleeves. In crypto,
ρ̄ spikes toward 1 in stress (everything sells off together), so the book runs
*hottest exactly when diversification has failed* — the worst time for it.
Harvey et al. (2018) "The Impact of Volatility Targeting" and Research
Affiliates' 2024 work show that an explicit portfolio-level vol target reduces
max drawdown and improves Sharpe for momentum/trend assets specifically (the
fat-tailed, vol-clustered ones), because it cuts leverage into rising-vol
regimes. The 2026 *AdaptiveTrend* crypto study (Sharpe 2.41, max DD −12.7%
across 150+ pairs) attributes much of its drawdown control to adaptive
portfolio-level vol scaling on top of per-asset trend signals.

- Harnessing Vol Targeting (Research Affiliates): <https://www.researchaffiliates.com/content/dam/ra/publications/pdf/1014-harnessing-volatility-targeting.pdf>
- AdaptiveTrend crypto trend-following: <https://arxiv.org/pdf/2602.11708>
- Vol-managed crypto momentum (caveats on tail uncertainty): <https://link.springer.com/article/10.1007/s11408-025-00474-9>

### What to build
A causal, rolling **book-level scalar** `s_t = book_target_vol / realised_book_vol_t`
(clipped to `[s_min, s_max]`) applied to the *aggregate* book returns in the
backtest, and to the *gross contracts* in the live trader. This composes
*after* per-sleeve vol-targeting and capital weighting, and *before* the
existing dynamic-risk overlays (which stay the cap of last resort).

### Files to modify
- **Modify** `strategy/tsmom.py`:
  - Add fields to `TsmomParams`:
    ```python
    book_target_vol: float | None = None  # None = off (current behaviour)
    book_vol_window: int = 168            # bars for realised book-vol estimate
    book_lev_min: float = 0.0
    book_lev_max: float = 2.0             # cap so a quiet tape can't over-lever
    ```
  - Add helper:
    ```python
    def book_vol_scalar(
        port_returns: pd.Series,
        target_vol: float,
        window: int,
        bars_per_year: int,
        lev_min: float,
        lev_max: float,
    ) -> pd.Series:
        """Causal scalar s_t = target_vol / realised_vol(port_returns[:t-1]).
        Uses returns up to and *including* t-1 only (shift(1)) so it is tradable
        at the open of bar t. Clipped to [lev_min, lev_max]. First ``window``
        bars → scalar 1.0 (insufficient history)."""
    ```
  - In `backtest_tsmom_portfolio`: after `port = frame.mean(axis=1)`, if
    `p.book_target_vol` is set, compute `s = book_vol_scalar(...)` and use
    `port = (s.shift(1).fillna(1.0) * port)` for equity/metrics. Add
    `realised_book_vol_ann` and `mean_book_leverage` to the returned dict.
- **Modify** `analysis/portfolio_opt.py` `backtest_weighted` analogously (it is
  the optimiser's equity path) so the two engines stay consistent — guard
  behind the same param so default behaviour is unchanged. Cross-check against
  `ENGINE_PARITY.md` expectations.
- **Modify** `live/tsmom_trader.py`:
  - In `_desired_book` / sizing pipeline, after sleeve weights and *before* the
    `_risk_overlays` gross multiplier, multiply every leg's target contracts by
    the current `book_vol_scalar` computed from the reconstructed weighted-sleeve
    equity curve (the trader already reconstructs this for the overlays — reuse
    that series; do **not** add external state).
  - Plumb the four new params through `TsmomTrader.__init__` and from
    `live/tsmom_daemon.py` `__init__` (new kwargs, defaulting to off).
- **Modify** `run_tsmom_portfolio.py` / `run_tsmom_compare.py` to expose a
  `--book-target-vol` flag for the A/B.

### Data structures
No new persisted state. The scalar is a deterministic function of the existing
reconstructed equity curve, so a daemon restart recomputes it identically.

### Expected impact
- **Drawdown:** primary win. Expect **max-DD reduction of 15–30%** relative
  (e.g. −35% → −25%) on the diversified book, concentrated in the 2022 crypto
  drawdown where ρ̄ spiked. Harvey et al. report DD cuts of this magnitude for
  trend assets.
- **Sharpe:** neutral-to-slightly-positive (+0.0 to +0.2). Vol-targeting's
  Sharpe benefit comes from the negative vol/return relation in risk assets;
  the *robustness* and Calmar improvement is the real prize.
- **Turnover:** modest increase (the scalar moves daily); keep within the
  execution budget — verify net-of-cost Sharpe does not degrade.

### Acceptance bar
- With `book_target_vol=None` the backtest is **bit-for-bit identical** to today
  (regression guard).
- With it on, realised annualised book vol over the sample is within ±15% of
  `book_target_vol` (the target is approximately hit).
- Calmar (cagr/|maxDD|) improves on the diversified BTC/ETH/SOL book vs.
  the equal-weight baseline at matched gross exposure.
- Engine-parity suite still passes (both engines apply the scalar identically).

---

## Item 3 — Adaptive maker execution: mid-chasing repricing + adverse-selection-aware fallback

### Why (research grounding)
`PostOnlyExecutor` today reposts a passive limit at the *same* price each
bar/tick for `fallback_bars` attempts, then crosses as a taker. Two problems
the microstructure literature flags: (1) a static passive price that the market
walks away from never fills and then pays full taker cost + accumulated drift —
**adverse selection on the fills you miss**; (2) a passive order that *does* fill
in a fast market is precisely the one the move ran *through*, so naive maker
fills are adversely selected too. The 2026 crypto-microstructure work shows
maker strategies out-earn takers for majors **only when the passive price tracks
the quote and the fallback is conditioned on realised drift**, not a fixed
attempt count. The fix is cheap: re-peg to the *current* best maker price each
retry (chase the mid up to a bounded distance), and trigger the taker fallback
*early* when adverse drift exceeds a threshold (cut the loss) rather than waiting
out the full bar budget.

- Explainable crypto microstructure (maker vs taker IR): <https://arxiv.org/html/2602.00776v1>
- Adverse selection of meta-orders (why static passive prices bleed): <https://arxiv.org/pdf/2510.27334>
- Project's own execution baseline + costs: `docs/EXECUTION_FINDINGS.md`

### What to build
Upgrade `PostOnlyExecutor` (and the `Broker` it wraps) to **re-peg** the passive
order to the live best-bid/ask each retry and to fall back **early** on adverse
drift. Keep the current behaviour reachable via defaults so nothing regresses.

### Files to modify
- **Modify** `execution/broker.py`:
  - Add to `Broker`:
    ```python
    def best_quote(self, symbol: str) -> tuple[float, float] | None:
        """(best_bid, best_ask) from the order book top; None on failure.
        ccxt: self.ex.fetch_order_book(symbol, limit=1)."""

    def amend_order(self, symbol: str, order_id: str, price: float,
                    amount: float | None = None) -> dict | None:
        """Re-price a resting order in place (ccxt edit_order). Falls back to
        cancel+replace when the exchange/ccxt lacks amend. Returns the live
        order or None."""
    ```
  - Extend `PostOnlyExecutor.__init__` with:
    ```python
    reprice: bool = False            # re-peg to live quote each retry
    max_chase_bps: float = 8.0       # cap cumulative distance chased from the
                                     # arrival mid before forcing the fallback
    adverse_drift_bps: float = 12.0  # if mid moves this far *against* us, cross
                                     # immediately (early taker, cut the loss)
    ```
  - Rework the execute loop:
    1. Record `arrival_mid` on first attempt.
    2. Each retry: fetch `best_quote`; desired maker price = best_bid (for buys)
       / best_ask (for sells); if `reprice`, `amend_order` to that price.
    3. Compute signed drift from `arrival_mid`. If chasing further than
       `max_chase_bps` from arrival → stop chasing, hold last price. If adverse
       drift > `adverse_drift_bps` → cancel and `place_market_order` *now*.
    4. After `fallback_bars` with no fill → existing market fallback.
  - Return value gains an `exec_report` dict: `{"mode": "maker"|"taker_fallback"|
    "taker_adverse", "attempts": int, "chased_bps": float,
    "slippage_vs_arrival_bps": float, "fee_bps": float}` so cost can be logged.
- **Modify** `live/metrics.py`: persist `exec_report` per fill (new optional
  columns / a small `executions` table) so realised maker-fill-rate and
  slippage-vs-arrival are tracked alongside the existing funding/equity series.
- **Modify** the execution backtest study `analysis/execution_study.py` +
  `run_execution_study.py`: add a simulated re-pegging fill model (fill if the
  re-pegged passive price is touched by the bar's low/high; charge taker on the
  early-cross branch) to A/B static-vs-adaptive over historical bars.

### Data structures
`exec_report` is ephemeral (returned + logged). No new persisted *trading*
state, so daemon reconciliation is unaffected.

### Expected impact
- **Cost / net Sharpe.** Current adopted post-only path added +0.20–0.36 Sharpe
  at a ~10.5% breakeven maker-fill rate (`EXECUTION_FINDINGS.md`). Re-pegging
  should **raise the maker-fill rate** (passive orders that track the quote fill
  more often) and the early-adverse cross should **cut the tail cost** of the
  fills that run away. Target: +5–10pp maker-fill-rate and a reduction in
  mean slippage-vs-arrival, for an incremental **+0.05–0.15 net Sharpe** on the
  daily-rebalance daemon's order flow.
- **Robustness.** Early adverse-drift cross removes the pathological "limit sits
  while price gaps 1%+ away, then we finally cross at the worst price" case that
  a fixed attempt budget allows today.

### Acceptance bar
- `reprice=False` → execute loop behaves identically to today (regression).
- With `reprice=True` on a synthetic rising tape, a buy order re-pegs upward but
  never chases past `max_chase_bps` from arrival.
- An adverse gap beyond `adverse_drift_bps` triggers an immediate market order
  (mode `"taker_adverse"`), not a wait-out.
- Backtest A/B shows adaptive maker-fill-rate ≥ static and mean
  slippage-vs-arrival ≤ static on the historical SOL/ETH/BTC bars.

---

## Backlog (researched, lower priority — promote as items above ship)

- **Cross-sectional + time-series blend done right.** XSMOM was refuted as a
  *standalone* (just beta, −85% DD). But a *vol-scaled, market-neutral* XS
  overlay on top of the validated TS book (long top-momentum / short
  bottom-momentum, dollar-neutral) is a distinct hypothesis the project has not
  tested. Spec only after Item 2 lands (needs book-vol infra). Risk: small N=3
  universe makes a neutral leg thin.
- **Funding-carry tilt as a sizing input (not a standalone strategy).** Funding
  arb was refuted standalone, but the *sign* of funding is a cheap conditioning
  variable: down-weight a long sleeve paying rich funding. Needs the realised
  funding series already captured by `live/metrics.py`.
- **Regime-conditional book-vol target.** Once Item 2 exists, make
  `book_target_vol` a function of a slow trend/vol regime (e.g. lower target in
  high-DVOL regimes). DVOL data already downloadable (`data/download_dvol.py`);
  DVOL was Sharpe-neutral as a *signal* but may be useful as a *sizing gate*.
- **Purged & embargoed walk-forward in `reopt.py`.** Current walk-forward has no
  purge/embargo between IS and OOS, so 720-bar-lookback signals leak across the
  boundary. Add López de Prado purging (drop IS bars whose label window overlaps
  OOS) + an embargo gap. Complements Item 1.

---

## Sources
- DSR: <https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf>
- PBO / CSCV: <https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf>
- Deflated Sharpe overview: <https://en.wikipedia.org/wiki/Deflated_Sharpe_ratio>
- Vol targeting (Research Affiliates): <https://www.researchaffiliates.com/content/dam/ra/publications/pdf/1014-harnessing-volatility-targeting>
- AdaptiveTrend crypto trend-following: <https://arxiv.org/pdf/2602.11708>
- Vol-managed crypto momentum: <https://link.springer.com/article/10.1007/s11408-025-00474-9>
- Crypto microstructure (maker/taker): <https://arxiv.org/html/2602.00776v1>
- Adverse selection of meta-orders: <https://arxiv.org/pdf/2510.27334>
