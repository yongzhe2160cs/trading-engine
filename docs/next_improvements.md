# Next Improvements — Research & Implementation Plan

> Maintained by Session 2 (Research & Planner). Always ahead of implementation.
> Last refresh: 2026-05-30. Branch state at refresh: `main` @ `6d02aef`
> (TSMOM live daemon + portfolio sizing + heartbeat + **maker-first execution
> (PR #120)** + daemon docs/tests all merged).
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
| Maker-first rebalance path: `best_quote`, re-quote unfilled remainder, taker fallback | ✅ PR #120, opt-in | `execution/broker.py`, `live/tsmom_trader.py` |
| Live daemon: daily rebalance, state persistence, circuit breakers, reconciliation, heartbeat | ✅ | `live/tsmom_daemon.py` |
| Live metrics + realised-funding tracking | ✅ | `live/metrics.py` |

**Key gaps the items below close:** (1) no multiple-testing / overfitting
correction despite a large search history — the single biggest robustness risk
in this project; (2) per-asset vol-targeting but **no book-level** vol target,
so realised portfolio vol drifts with cross-sleeve correlation; (3) the shipped
maker-first path (PR #120) re-quotes to the live near side but with **no chase
cap, no early adverse-drift cross, and no slippage-vs-arrival logging**, so an
unbounded chase in a fast adverse tape is still possible and uninstrumented.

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

## Item 3 — Adverse-selection guards + execution observability on the maker-first path

> **Updated after PR #120.** The maker-first rebalance path now exists:
> `Broker.best_quote()`, `place_limit_order()`, `filled_amount()`, and
> `TsmomTrader._execute_maker_first` (rests a PostOnly limit on the near side,
> cancels-then-measures the fill, **re-quotes the unfilled remainder** to the
> *current* bid/ask up to `maker_attempts` times, then crosses the rest as a
> taker). Because each re-quote re-reads `best_quote`, the passive price already
> **tracks the quote** — the mid-chasing core of the original spec is shipped.
> What is **still missing** are the two adverse-selection guards and the cost
> observability that make the maker path *safe* and *measurable* in fast tapes.

### Why (research grounding)
Re-quoting to the live near side without bounds has a failure mode the
microstructure literature flags directly: in a fast adverse tape the re-quote
*chases price away from you* — each attempt re-pegs to a worse bid (for a buy),
so you either (a) fill at progressively worse maker prices having effectively
abandoned price discipline, or (b) never fill and finally cross as a taker after
the price has already run, paying spread + accumulated drift. The
adverse-selection-of-meta-orders work shows medium-frequency passive flow is
systematically picked off this way; the crypto-microstructure study finds maker
strategies only beat takers for majors when the **fallback is conditioned on
realised drift, not a fixed attempt count**. Two cheap guards fix this:
**(1) a chase cap** — never re-quote further than `max_chase_bps` from the
*arrival mid*; beyond that, stop improving and let the taker fallback handle it;
**(2) an early adverse-drift cross** — if the mid moves `adverse_drift_bps`
*against* the order, cross *now* instead of waiting out `maker_attempts`. Both
turn an unbounded chase into a bounded, measurable cost.

Separately, the path records only the maker/taker *contract split* (`last_fills`).
To know whether maker-first is actually paying off live we need **slippage
vs. the arrival mid** and **realised maker-fill-rate** persisted as a
time-series — the `EXECUTION_FINDINGS.md` breakeven was ~10.5% maker-fill, so we
must be able to confirm we clear it in production.

- Adverse selection of meta-orders (why an unbounded chase bleeds): <https://arxiv.org/pdf/2510.27334>
- Explainable crypto microstructure (maker/taker IR, drift-conditioned fallback): <https://arxiv.org/html/2602.00776v1>
- Project's own execution baseline + ~10.5% breakeven maker-fill: `docs/EXECUTION_FINDINGS.md`

### What to build
Add two bounds and a cost report to the **existing** `_execute_maker_first`
loop — no new execution mode, no change to the `maker_first=False` default path.

### Files to modify
- **Modify** `live/tsmom_trader.py` — extend `TsmomTrader.__init__` and
  `_execute_maker_first`:
  ```python
  # new __init__ kwargs (all default to "off"/no-op so PR #120 behaviour is unchanged):
  maker_max_chase_bps: float | None = None    # None = unbounded (today's behaviour)
  maker_adverse_drift_bps: float | None = None # None = never early-cross
  ```
  In `_execute_maker_first`, capture `arrival_mid = (bid+ask)/2` on the **first**
  attempt. On each re-quote:
  - compute signed `drift_bps = 1e4 * (mid_now - arrival_mid)/arrival_mid`,
    signed so positive = adverse for the order's side (for a buy, mid rising is
    adverse; for a sell, mid falling is adverse);
  - if `maker_adverse_drift_bps is not None and adverse_drift_bps >=
    maker_adverse_drift_bps` → break the re-quote loop and cross the remainder
    as a taker **immediately** (record `crossed_reason="adverse_drift"`);
  - if `maker_max_chase_bps is not None` and re-quoting would price the passive
    leg more than `maker_max_chase_bps` from `arrival_mid` → **clamp** the limit
    price to `arrival_mid ± max_chase_bps` and stop improving further (the order
    rests at the cap; the taker fallback still fires after `maker_attempts`).
- **Modify** `last_fills` (already populated by PR #120) to additionally carry,
  per leg: `arrival_mid`, `avg_fill_price`, `slippage_vs_arrival_bps`,
  `maker_filled` / `taker_filled` contracts, `attempts`, `crossed_reason`
  (`"budget_exhausted"` | `"adverse_drift"` | `"none"`).
- **Modify** `live/tsmom_daemon.py` — already surfaces `last_fills` in the
  heartbeat; no change needed beyond the richer dict flowing through.
- **Modify** `live/metrics.py` — add an `executions` table (one row per leg per
  rebalance): `ts, symbol, side, target_contracts, maker_filled, taker_filled,
  slippage_vs_arrival_bps, attempts, crossed_reason`. Expose an aggregate on the
  metrics endpoint: rolling **maker-fill-rate** and **mean slippage-vs-arrival**
  so the dashboard can show whether live execution clears the ~10.5% breakeven.
- **Modify** `analysis/execution_study.py` + `run_execution_study.py` — extend
  the simulated fill model to A/B the *guarded* re-quote (with chase cap + early
  adverse cross) against the *unbounded* PR #120 re-quote over historical bars:
  fill if the (possibly clamped) passive price is touched by the bar
  low/high; charge taker on the early-cross and budget-exhausted branches;
  report maker-fill-rate, mean & p95 slippage-vs-arrival, net Sharpe.

### Data structures
`last_fills` becomes the richer per-leg dict above (ephemeral, already flows to
the heartbeat). The new `executions` metrics table is the only persisted
addition — it is observability, **not** trading state, so daemon reconciliation
and restart logic are unaffected.

### Expected impact
- **Robustness (primary).** The chase cap + early adverse-drift cross remove the
  unbounded-chase tail: a leg can no longer fill at an arbitrarily worse maker
  price or wait out the full attempt budget while price gaps away. Bounds the
  worst-case execution cost per leg to ≈ `max(max_chase_bps, adverse_drift_bps)`
  + the taker spread.
- **Cost / net Sharpe (secondary).** Expect the *distribution* of
  slippage-vs-arrival to tighten (lower p95) rather than the mean to move much;
  net-Sharpe effect small but positive on adverse days, and — crucially — now
  **measured** in production via the `executions` table so the maker-first
  opt-in can be turned on with evidence rather than faith.

### Acceptance bar
- `maker_max_chase_bps=None` and `maker_adverse_drift_bps=None` → byte-for-byte
  identical to the PR #120 maker-first path (regression guard).
- Synthetic rising tape, buy order, `maker_max_chase_bps=8` → the passive limit
  is never priced more than 8 bps above arrival mid.
- Synthetic adverse gap > `maker_adverse_drift_bps` on attempt 1 → remainder
  crosses as a taker on attempt 1 (`crossed_reason="adverse_drift"`), not after
  `maker_attempts`.
- `slippage_vs_arrival_bps` in `last_fills` equals
  `1e4·(avg_fill_price−arrival_mid)/arrival_mid` signed by side, and the
  `executions` table row count == number of legs moved that rebalance.
- Backtest A/B: guarded re-quote has **p95 slippage-vs-arrival ≤** unbounded
  re-quote on historical SOL/ETH/BTC bars, with maker-fill-rate within a few pp.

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
