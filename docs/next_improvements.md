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

---

# Research round — 2026-05-31

> Branch state at refresh: `main` @ `a46ac2b` (session-8 alpha-combination studies
> all refuted; live daemon + health monitor merged). Items 1–3 above (DSR/PBO,
> book-level vol targeting, adverse-selection guards) remain the priority queue;
> the three studies below are *new* candidates promoted from a fresh literature
> sweep, each checked against `git log`, memory, and the source tree and **not yet
> tried**. All three are framed as falsifiable studies first (this project refutes
> ~80% of overlays — see sessions 1–8) and only become production specs on a clean
> verdict.

## Study A — ATR vol-regime trailing-stop overlay (drawdown control)

### Why (research grounding)
The TSMOM book has **no explicit exit**: position is the vol-targeted sign-of-
momentum, held until the next daily rebalance flips it (`tsmom_signals`,
`strategy/tsmom.py:196`). Drawdowns are bounded only by vol-targeting + the
risk-manager overlays. AdaptiveTrend (arXiv:2602.11708, Feb 2026) reports a
Calmar 3.18 / max-DD −12.7% over 150+ pairs and attributes much of the DD
control to a **monotone ATR trailing stop** that tightens in calm regimes and
widens in volatile ones — exactly the regime-adaptivity a fixed stop lacks.

### Hypothesis
An ATR-trailing-stop exit that flattens a sleeve when price retraces
`α·ATR_k` from its in-trade extreme reduces max-drawdown and improves Calmar
**without** killing Sharpe (the open question: a daily-rebalanced TS book may
already exit losers fast enough that an intrabar stop only adds whipsaw cost).

### Exact mechanism (mirrors the paper, adapted to our daily book)
For a long sleeve, maintain a running stop seeded at entry and ratcheted up:
```
ATR_t   = wilder_atr(high, low, close, k)            # k = 14 default
stop_t  = max(stop_{t-1}, extreme_t - α · ATR_t)     # extreme_t = running max(close) since entry
exit if close_t < stop_t  → flatten until the signal re-arms (sign flip / re-cross)
```
Symmetric for shorts (running min, `extreme + α·ATR`). `α = 2.5` default per the
paper's sensitivity analysis; sweep `α ∈ {1.5, 2.0, 2.5, 3.0, 3.5}` and
`k ∈ {7, 14, 28}`. **Re-arm rule** (must be specified or the book goes flat
forever after one stop): a stopped sleeve re-enters only when `direction`
changes sign or the close re-crosses the prior extreme — never on the same bar.

### Files (research only — `analysis/research/`)
- New `analysis/research/research_atr_stop.py` using `_harness.py` (same pattern
  as `research_vol_regime.py`). Pull OHLC from the cache, compute the stop path
  per asset, overlay on the existing per-bar net-return series from
  `tsmom_net_returns` / `backtest_tsmom`, A/B vs the no-stop book.
- Writeup `analysis/research_atr_stop.md` with the verdict.

### Falsification protocol / acceptance bar
- **Leak-free:** stop uses only `high/low/close` up to and including bar `t`;
  the exit applies to the `t→t+1` return, identical timing convention to
  `tsmom_signals` (`strategy/tsmom.py:175`).
- **Cost-honest:** every stop-out and re-entry pays `fee_bps + slippage_bps`
  (5.5 + 5.0); report turnover delta — a stop that only "works" gross is refuted.
- **Significance:** Newey-West HAC t-stat on the Sharpe *difference* and a
  stationary-bootstrap CI on ΔCalmar via `analysis/significance.py`. Adopt only
  if ΔmaxDD is materially better (≥ 3 pp) AND ΔSharpe ≥ −0.05 (not Sharpe-
  destroying) AND the result holds on SOL, ETH, and BTC, not just one asset.
- **Refute cleanly** (the likely outcome) if the daily rebalance already captures
  the exit — log the turnover/whipsaw cost so the negative result is reusable.

## Study B — Asymmetric long-bias + rolling-Sharpe sleeve gate (sizing)

### Why (research grounding)
Two AdaptiveTrend devices the project has never tested, both cheap and both
distinct from refuted work (this is **not** XSMOM — no cross-sectional ranking —
and **not** the static `portfolio_opt.py` weights):
1. **Asymmetric 70/30 allocation** (`λ=0.7` long): crypto's structural positive
   drift + asymmetric short borrow/funding cost argue for a net-long tilt. Our
   book is currently symmetric (sign of momentum, equal sizing either way).
2. **Rolling-Sharpe sleeve gate:** include a sleeve only if its trailing-window
   Sharpe clears a threshold (`γ_L=1.3` long, `γ_S=1.7` short in the paper — the
   higher short bar reflects shorting a bullish asset class).

### Hypothesis
Tilting gross exposure long (`λ` split between the long and short legs of the
book) and/or gating sleeves by trailing Sharpe improves risk-adjusted return vs
the symmetric equal-weight book. **Strong prior toward refutation:** our universe
is tiny (SOL/ETH/BTC), so a Sharpe gate that drops a sleeve leaves a 2- or
1-asset book — thin, and likely just a vol/concentration artifact. The long-bias
tilt is the more plausible win because it doesn't shrink the universe.

### Mechanism
- Long-bias: scale the long-leg and short-leg net-return contributions by `λ` and
  `1−λ` before aggregating in the portfolio backtest; sweep `λ ∈ {0.5 (control),
  0.6, 0.7, 0.8}`. `λ=0.5` must reproduce the current symmetric book exactly.
- Sharpe gate: per rebalance, compute each sleeve's trailing-`W`-bar Sharpe
  (`W ∈ {30, 60, 90}` days) on its own net returns; zero the sleeve's weight for
  the next period if below `γ`. Renormalise survivors. Sweep `γ_L, γ_S`.

### Files (research only)
- New `analysis/research/research_long_bias.py` (+ `_sharpe_gate` helper),
  building on `backtest_tsmom_portfolio` (`strategy/tsmom.py:357`). Writeup
  `analysis/research_long_bias.md`.

### Falsification protocol / acceptance bar
- **Leak-free gate:** the trailing Sharpe at rebalance `m` uses only returns
  through `m−1` (the paper's `SR_{m−1}` convention).
- **Multiple-testing aware:** `λ` × `γ_L` × `γ_S` × `W` is a wide grid — report
  the *deflated* Sharpe (ties into Item 1's DSR work) so the best cell isn't
  mistaken for an edge. Adopt only if the win survives DSR and a
  stationary-bootstrap Sharpe CI that excludes the symmetric control.
- **Concentration guard:** if a gated book's improvement is explained by a single
  surviving sleeve (compute the leave-one-out attribution), refute as a
  concentration artifact, not alpha.

## Study C — Laddered (decaying) maker limit-order placement

### Why (research grounding)
The shipped maker-first path posts the unfilled remainder as **one** limit at
the live near side and re-quotes it (`execution/broker.py`, PR #120; chase
guards specced in Item 3 above). The optimal-execution literature (Springer
*Digital Finance* 10.1007/s42521-023-00103-y; microstructure arXiv:2602.00776)
finds that splitting a meta-order across **multiple price levels with an
exponentially decaying size allocation** away from the best price can cut
execution cost materially vs a single resting clip, by capturing depth without
walking the book on adverse ticks.

### Hypothesis
Replacing the single near-side maker clip with a small **ladder** — sizes
decaying geometrically across `L` levels stepped `δ` ticks apart — lowers mean
*and* p95 slippage-vs-arrival at equal or higher maker-fill-rate. Counter-
hypothesis to test honestly: on a thin 3-asset book with daily (not intraday)
rebalances, order sizes may be small enough that one clip already fills inside
top-of-book, making a ladder pure complexity.

### Mechanism (spec, gated behind a flag — no live default change)
```
levels  = L                          # sweep {2, 3, 5}
step    = δ ticks from best maker px  # sweep {1, 2, 4}
decay   = ρ ∈ (0,1)                   # size_i ∝ ρ^i, normalised to remaining qty
```
Post `L` post-only clips; on each re-quote tick, cancel-replace the ladder
toward the new near side, still bounded by the Item-3 `maker_max_chase_bps` cap
and `maker_adverse_drift_bps` taker-fallback. The ladder is an *opt-in refinement
of Item 3* and must not ship before Item 3's chase guard + `executions` logging
exist (it needs that table to be measured).

### Files
- Research first: extend `analysis/execution_study.py` with a laddered-fill
  simulator over historical L2/quote bars (or the existing arrival-mid model if
  L2 is unavailable — state the limitation in the writeup). Writeup
  `analysis/research_ladder_execution.md`.
- Production spec (only post-verdict): new params on the maker-first path
  `maker_ladder_levels`, `maker_ladder_step_ticks`, `maker_ladder_decay`; all
  `None`/`1` → byte-identical to the Item-3 single-clip path (regression guard).

### Falsification protocol / acceptance bar
- **Regression guard:** `maker_ladder_levels=1` reproduces the single-clip path
  exactly.
- **Measured, not assumed:** improvement must show in the `executions` table's
  `slippage_vs_arrival_bps` distribution (mean **and** p95) on replayed SOL/ETH/
  BTC tapes, with maker-fill-rate within a few pp of single-clip. A ladder that
  helps the mean but fattens the p95 tail (a leg left resting through an adverse
  move) is refuted.
- **Complexity gate:** if median rebalance order size fills within top-of-book in
  the single-clip sim, refute on the grounds that the ladder adds cancel-replace
  load and venue rate-limit risk for no measurable gain — and say so.

## Sources (this round)
- AdaptiveTrend (trailing stop, rolling-Sharpe selection, 70/30): <https://arxiv.org/html/2602.11708v1>
- Optimal trade execution in crypto (laddered allocation): <https://link.springer.com/article/10.1007/s42521-023-00103-y>
- Crypto microstructure (maker/taker depth): <https://arxiv.org/html/2602.00776v1>
- Risk-managed crypto momentum: <https://www.researchgate.net/publication/393284396_Cryptocurrency_Market_Risk-Managed_Momentum_Strategies>

---

# Research round — 2026-05-31 (b)

> Same branch state (`a46ac2b`). A second sweep on axes the project has touched
> only obliquely: **tail-risk-aware sizing**, **options-skew as a defensive
> gate**, and **funding-extreme regime conditioning**. Each is checked against
> the refuted list (funding-arb standalone, funding-sentiment, DVOL-as-signal,
> half-Kelly) and carved to be *distinct* from those and from the backlog
> funding-carry tilt. Studies first; production only on a clean verdict.

## Study D — Expected-Shortfall (CVaR) tail-budget position sizing

### Why (research grounding)
Sizing today is pure **volatility targeting**: `weight = target_vol / realised_vol`
clipped at `max_leverage` (`strategy/tsmom.py:193`). Stdev treats upside and
downside symmetrically and is blind to fat left tails — exactly crypto's failure
mode (Man Group, *Covering Your Tail*; Basel-IV FRTB now mandates ES over VaR for
trading-book capital). Trend-following position sizing beyond vol-targeting
(vol-parity, pyramiding, tail-budget) is "relatively underexplored" (Concretum).
The project sizes to a *vol* budget but never to a *tail-loss* budget.

### Hypothesis
Sizing each sleeve so its **ex-ante CVaR_α** (not its stdev) hits a fixed budget
produces a smoother left tail (shallower max-DD, higher Calmar) than vol-targeting
at matched average gross. Open question / strong prior: for a near-Gaussian
vol-scaled sleeve, CVaR ≈ const·stdev and the two coincide — the edge, if any,
is purely in the **fat-tailed** sleeves/regimes, so the win (if real) is a DD
effect, not a Sharpe effect.

### Mechanism
Replace the vol weight with a tail-budget weight:
```
es_α(r)   = −mean(r | r ≤ quantile_α(r))        # historical CVaR over a rolling window
weight_t  = target_es / es_α_t , clipped at max_leverage
```
Sweep `α ∈ {0.95, 0.975, 0.99}`, ES window ∈ {30, 60, 90} days. Use the existing
`analysis/research/_harness.py` and reuse `historical_var` (`risk/manager.py:26`)
as the VaR primitive; add a sibling `historical_cvar`. **Control = current
vol-targeting**, calibrated so the two have equal *average* gross exposure (so the
comparison is risk-shape, not leverage).

### Files (research only)
- `analysis/research/research_cvar_sizing.py` + writeup `analysis/research_cvar_sizing.md`.

### Falsification protocol / acceptance bar
- **Leverage-matched:** ES sizing and the vol control must have equal mean gross
  over the sample, else any "improvement" is just more/less leverage. State the
  realised mean gross of both.
- **Leak-free:** CVaR at bar `t` uses returns through `t` only.
- **Adopt** only if ΔmaxDD ≥ 3 pp better AND ΔCalmar CI (stationary bootstrap)
  excludes zero AND ΔSharpe ≥ −0.05, on SOL+ETH+BTC. If CVaR-sizing ≈
  vol-sizing (the Gaussian-coincidence case), **refute and log** that
  vol-targeting already captures the tail for vol-scaled sleeves — a reusable
  negative that closes the question.

## Study E — RR25 options-skew defensive de-risk gate

### Why (research grounding)
DVOL was refuted as a *directional signal* (Sharpe-neutral — see memory
`new_data_sources`). But the **25-delta risk reversal** (RR25 = IV_call − IV_put)
is a different object: a *crash-fear* gauge, not a return predictor. On
2026-02-05 RR25 hit −19.34, its most put-skewed since 2022, alongside an actual
vol spike (CME/Deribit). The hypothesis here is **defensive**, not alpha: use
extreme negative skew to *cut gross*, slotting in beside the existing
`var_scale` / `drawdown_scale` / `vol_regime_scale` multipliers
(`risk/manager.py:319-325`).

### Hypothesis
Scaling book gross down when RR25 is in its crash-fear tail reduces participation
in the worst drawdowns at an acceptable Sharpe cost — i.e. it is a cheap tail
hedge expressed through sizing, not options premium. Prior: skew is forward-
looking but **noisy and fast-flipping in crypto** (regime flips intraday), so it
may de-risk too late (coincident, not leading) — the study must test lead/lag.

### Mechanism
Add a `skew_scale(rr25_rank)` multiplier mirroring `vol_regime_scale`
(`risk/manager.py:191`): when the rolling percentile of RR25 is below
`skew_lo_pct` (e.g. 5–10th pct, deep put-skew), scale gross by
`skew_hi_fear_scale ∈ {0.3, 0.5, 0.7}`; otherwise 1.0. Off by default
(`skew_gate_enable=False`), exactly like the other overlays.

### Data gap (be honest)
`data/download_dvol.py` pulls the **DVOL index only** — a single ATM-ish vol
number, *not* per-strike IV, so RR25 cannot be computed from it. This study needs
a new `data/download_deribit_skew.py` to pull the 25-delta call/put IVs (Deribit
public option-chain API, keyless). **Spec the downloader as step 0**; if the API
proves unavailable keyless, fall back to a published RR25 series and mark the
limitation.

### Files (research only)
- `data/download_deribit_skew.py` (downloader spec), `analysis/research/research_skew_gate.py`,
  writeup `analysis/research_skew_gate.md`.

### Falsification protocol / acceptance bar
- **Lead/lag test:** regress next-day book drawdown on RR25 percentile at several
  lags; if RR25 only co-moves contemporaneously (no lead), the gate de-risks too
  late → refute.
- **Look-ahead guard:** RR25 at bar `t` uses option quotes timestamped ≤ `t`
  (memory `new_data_sources` records a prior on-chain look-ahead bug — same trap).
- **Adopt** only if the gate cuts max-DD with ΔSharpe ≥ −0.10 *and* a placebo
  (gate fired on a random matched-frequency schedule) does materially worse —
  proving it's the skew signal, not just "less time in market."

## Study F — Sustained-funding-extreme regime gate (contrarian sizing)

### Why (research grounding)
Distinct from both refuted funding-arb and the backlog *funding-carry tilt* (which
down-weights a sleeve **paying** rich funding). This is the **opposite tail**: a
*sustained extreme* in funding as a mean-reversion regime flag. BTC perp funding
went persistently negative through early 2026 — the longest negative streak since
the Nov-2022 bottom — and historically such streaks precede relief rallies
(multiple 2026 sources). The signal is the *persistence/extremity of the carry*,
not its instantaneous sign.

### Hypothesis
When aggregate funding sits in a sustained extreme (e.g. `N`-day mean funding
below the `q`-th historical percentile), the TS book's net-long sleeves get a
modest size *boost* (contrarian: extreme negative funding = capitulation, forward
returns positive); symmetric haircut at the rich-positive extreme. Prior toward
refutation: this is close to a standalone funding strategy (refuted) wearing a
sizing-gate hat — the discipline is that it may **only** modulate the *existing*
momentum exposure, never initiate a position against the trend.

### Mechanism
`download_funding_history.py` already provides the series. Compute rolling
`N`-day mean funding (`N ∈ {3, 7, 14}`), its historical percentile, and a
gate multiplier on the long leg when below `q ∈ {5, 10}`th pct (boost) / above
`{90, 95}`th (haircut). Gate ∈ {0.7 … 1.3}. Multiplies the momentum position;
never flips its sign.

### Files (research only)
- `analysis/research/research_funding_regime.py`, writeup `analysis/research_funding_regime.md`.
- Cross-links the backlog *funding-carry tilt* item — if both land, they compose
  (carry tilt = per-sleeve haircut; this = book-level regime boost).

### Falsification protocol / acceptance bar
- **Multiple-testing:** `N`×`q`×gate is a grid mined against a known historical
  regularity (relief-rally-after-negative-funding) → report deflated Sharpe
  (Item 1) and refute if the best cell dies under DSR.
- **No standalone alpha smuggling:** with the momentum signal zeroed, the gate
  alone must **not** be tradable (else it's a disguised funding strategy, already
  refuted). Run that ablation and report it.
- **Sign discipline:** assert in the study that the gate output is strictly a
  positive multiplier on the momentum position; it can shrink/boost, never invert.

## Sources (this round)
- ES / CVaR tail-risk management (Man Group): <https://www.man.com/insights/covering-your-tail-expected-shortfall>
- Position sizing in trend-following (Concretum): <https://concretumgroup.com/position-sizing-in-trend-following-comparing-volatility-targeting-volatility-parity-and-pyramiding/>
- Crypto IV skew / RR25 (CME): <https://www.cmegroup.com/articles/2026/bitcoin-options-volatility-spikes-and-recovery-signals.html>
- Designing funding rates for perpetuals (arXiv 2506.08573): <https://arxiv.org/pdf/2506.08573>
- Perp-futures microstructure across CEX/DEX (MDPI): <https://www.mdpi.com/2227-7072/14/5/103>

---

# Research round — 2026-05-31 (c)

> Same branch state. Third sweep on **signal-construction & timing** axes the
> project hasn't touched: meta-labeling the *validated* edge (the one defensible
> use of ML after ML-as-signal was refuted), an alternative trend-signal
> construction (breakout channels vs return-sign), and the empirically-ungrounded
> `rebalance_hour_utc` knob. Studies first.

## Study G — Meta-labeling the validated TSMOM signal (ML sizes, never directs)

### Why (research grounding)
Memory `ml_signal_findings` records ML refuted **as a primary signal** (LightGBM
52.99% OOS acc, Sharpe −1.87/−17.49; `hour` dominated features). Meta-labeling
(López de Prado, *Advances in Financial ML*) is the *complementary* technique:
the primary model stays the validated TSMOM signal; a secondary classifier only
decides **whether to act and how big** — a binary take/skip on each signal,
trained on triple-barrier outcomes. This is explicitly the use ML is *for* over a
profitable primary. The literature is **mixed** (Hudson & Thames: sometimes lifts
precision/F1; QuantConnect: "not a silver bullet") — so this is a genuine,
unsettled question, not a foregone win.

### Hypothesis
A meta-model that vetoes the low-conviction TSMOM signals (and/or up-sizes
high-confidence ones) improves the book's precision and Sharpe-after-cost vs
"always act on every signal." Strong prior toward refutation given this project's
ML history and the tiny universe — the value of the study is a *clean,
cost-honest* verdict on meta-labeling specifically (distinct from the
already-refuted primary-ML result).

### Mechanism
1. **Primary** = existing `tsmom_signals().direction` (no change).
2. **Triple-barrier labels** on each primary entry: profit-take / stop / vertical
   (time) barriers scaled by realised vol; label = did the signal make money
   before the vertical barrier (binary).
3. **Meta-features** = signal conviction (multi-horizon agreement, already in
   `direction`), realised vol, vol-of-vol, ADX — **explicitly exclude `hour`**
   (memory flags it as the spurious dominator). Train a shallow classifier
   (logistic first, then GBM) with **purged, embargoed** CV (ties to backlog item).
4. Position = primary direction × meta-probability (size), or × 1{p>τ} (veto).

### Files / env (research only)
- `analysis/research/research_meta_label.py` + writeup `analysis/research_meta_label.md`.
- **Env:** GBM path needs `.venv-ml` (Python 3.11) per memory `ml_signal_findings`;
  logistic baseline runs in the main `.venv`.

### Falsification protocol / acceptance bar
- **Baseline = "act on all signals":** the meta-model must beat it *net of the
  extra turnover its vetoes/re-entries cause*, on OOS folds only.
- **Purge/embargo mandatory:** 720-bar lookbacks leak badly (memory
  `tsmom_signal_enhancements`); without López de Prado purging the OOS is fiction.
- **No `hour` feature** — and verify by feature-importance that no
  timestamp-proxy sneaks in (the prior failure mode).
- **Adopt** only if OOS Sharpe-after-cost CI excludes the all-signals baseline
  AND the lift survives on SOL+ETH+BTC. Expect refutation; log the meta-model's
  OOS precision/recall so the negative is reusable.

## Study H — Donchian breakout as alternative/confirming trend signal

### Why (research grounding)
Every signal the project has tried is **return-sign momentum** (sign of trailing
return, multi-horizon mean — `_trailing_momentum`, `strategy/tsmom.py:114`).
Donchian/breakout (new N-day high/low) is a structurally different trend
primitive widely used in crypto trend bots and classic CTA systems; it fires on
*level* breaks, not *return sign*, so it can disagree with TSMOM in chop. The
literature consensus: breakouts excel in trends, whipsaw in ranges, and pair well
as a **confirmation filter** rather than a standalone replacement.

### Hypothesis
(a) A Donchian(`n`) breakout signal, vol-targeted identically to TSMOM, is *not*
materially better standalone (likely — it's the same trend factor in a noisier
wrapper); but (b) using a breakout **agreement filter** (only hold TSMOM exposure
when price is also outside the Donchian channel in the signal's direction) cuts
whipsaw turnover and shallows drawdowns at acceptable Sharpe cost.

### Mechanism
```
upper_n = rolling_max(high, n); lower_n = rolling_min(low, n)   # n ∈ {20,55,100} days
breakout = +1 if close > upper_{n,prev} ; -1 if close < lower_{n,prev} ; else hold
```
Test three forms: (1) breakout as standalone primary (vol-targeted); (2) breakout
as a **gate** on TSMOM (zero exposure when TSMOM and breakout disagree);
(3) blend (mean of the two signs, like the existing multi-horizon blend).

### Files (research only)
- `analysis/research/research_breakout.py`, writeup `analysis/research_breakout.md`.
  Reuse `_harness.py`; build the channel from cached OHLC; A/B every form vs
  baseline TSMOM with full fee+slippage accounting.

### Falsification protocol / acceptance bar
- **Leak-free:** breakout at bar `t` uses `upper/lower` from bars `< t` (prev),
  never the current bar's own high/low (classic look-ahead trap).
- **Cost-honest turnover:** report turnover for every form — a gate that improves
  gross Sharpe but trades more is refuted.
- **Adopt the gate** only if it reduces max-DD *and* turnover with ΔSharpe ≥
  −0.05 on all three assets; **refute the standalone** unless its Sharpe CI beats
  TSMOM's (it almost certainly won't — same factor, more noise).

## Study I — Empirically optimal rebalance hour (funding/spread-aware timing)

### Why (research grounding)
`TsmomDaemon.rebalance_hour_utc` defaults to `0` (`live/tsmom_daemon.py:93,397`)
with **no empirical basis** — it's a guessed knob on the live money path.
Perpetual funding settles on a fixed 8h cadence (00/08/16 UTC on Bybit) and
intraday spread/depth vary systematically (MDPI microstructure study). *When* a
daily-rebalanced book re-trades affects both the funding it pays on the new
position and the spread it crosses. The weekend effect was refuted (memory
`crypto_alpha_findings`) — this is a **different, intraday** question and is about
*cost*, not alpha.

### Hypothesis
Rebalancing in a specific hour window (e.g. just after a funding settlement, in
the deepest-liquidity hours) measurably lowers realised funding + execution cost
vs the arbitrary `hour=0`, without changing the signal. Prior: the effect is a
*cost* tightening (bps/rebalance), not a Sharpe transformation — so the bar is
"statistically real and worth setting a sane default," not "new alpha."

### Mechanism
On historical hourly bars + the funding series (`download_funding_history.py`),
simulate the daily book rebalanced at each hour `h ∈ 0..23`: attribute (i)
realised funding paid on the post-rebalance position over the next 24h, (ii) the
spread/slippage proxy at hour `h` (from intraday range / volume). Rank hours by
total cost; test stability across train/test halves.

### Files (research only)
- `analysis/research/research_rebalance_hour.py`, writeup
  `analysis/research_rebalance_hour.md`. **No daemon change** — output is a
  recommended default + evidence for a later one-line config update.

### Falsification protocol / acceptance bar
- **Out-of-sample stability:** the best hour on the first half must remain
  top-quartile on the second half — else it's noise and `hour=0` stands.
- **Magnitude honesty:** report the cost delta in bps/rebalance and annualised; if
  it's sub-bp, **refute as immaterial** and say the default knob is fine as-is.
- **No alpha claim:** assert the signal/returns are identical across hours pre-
  cost; this study moves *cost*, nothing else.

## Sources (this round)
- Meta-labeling (Hudson & Thames, empirical): <https://hudsonthames.org/does-meta-labeling-add-to-signal-efficacy-triple-barrier-method/>
- Meta-labeling caution (QuantConnect): <https://www.quantconnect.com/forum/discussion/14706/why-meta-labeling-is-not-a-silver-bullet/>
- Triple-barrier labeling primer (Quantreo): <https://www.newsletter.quantreo.com/p/the-triple-barrier-labeling-of-marco>
- Donchian breakout quantitative study: <https://ethan.science/Resources/Donchian_Project_Report.pdf>
- Intraday perp microstructure (MDPI): <https://www.mdpi.com/2227-7072/14/5/103>

---

# Research round — 2026-05-31 (d)

> Same branch state. Fourth sweep on **allocation, derivative-data, and execution-
> scheduling** axes: a new portfolio allocator family, a derivative-market data
> source the project has never ingested (open interest / liquidations), and a
> volume-participation execution schedule. Studies first.

## Study J — Hierarchical Risk Parity (+ Schur-complement) allocator

### Why (research grounding)
`analysis/portfolio_opt.py` offers equal / inverse-vol / min-var / Kelly /
MVO+turnover (memory `portfolio_construction`; equal-weight was hard to beat,
MVO+turnover the one win). It does **not** include **Hierarchical Risk Parity**
(López de Prado) — a quasi-diagonalisation + recursive-bisection allocator that
sidesteps the unstable covariance inversion min-var/MVO rely on, shown to work on
crypto portfolios (ScienceDirect "Beyond risk parity"). A 2024 result (**Schur
Complementary Allocation**, arXiv:2411.05807) unifies HRP and min-var as endpoints
of one family — worth testing the interpolation.

### Hypothesis
HRP (and the Schur interpolation between HRP and min-var) gives a more stable,
lower-turnover weight vector than min-var/MVO at comparable risk-adjusted return.
**Honest prior:** HRP's edge comes from *clustering many assets*; on this N=3
universe (SOL/ETH/BTC) the dendrogram is trivial and HRP likely collapses toward
inverse-vol — so the expected outcome is "≈ inverse-vol, no harm," and the real
value is having HRP/Schur in the comparison harness for if/when the universe grows.

### Mechanism
Add `hrp_weights(cov)` (correlation-distance linkage → quasi-diagonal →
recursive-bisection inverse-variance split) and `schur_weights(cov, gamma)`
(gamma interpolates HRP↔min-var) to `analysis/portfolio_opt.py`'s comparison set;
run them through the **existing** allocator backtest/comparison the other methods
already use. Sweep `gamma ∈ {0, 0.25, 0.5, 0.75, 1}`.

### Files (research only)
- Extend the comparison driver in `analysis/portfolio_opt.py` (research path only;
  no live wiring), writeup `analysis/research_hrp.md`.

### Falsification protocol / acceptance bar
- **Apples-to-apples:** same rebalance schedule, same cost model, same sleeves as
  the existing allocator comparison.
- **Adopt** only if HRP/Schur beats both equal-weight and inverse-vol on
  risk-adjusted return *or* matches them at materially lower turnover, with a
  bootstrap CI. **Refute → "collapses to inverse-vol at N=3"** is the expected,
  reusable result; keep the code for a larger universe.

## Study K — Open-interest / liquidation derivative-data gate

### Why (research grounding)
The project has ingested OHLCV, funding, DVOL, F&G, on-chain, gtrends, marketcap —
but **never open interest or liquidation data**, the two derivative signals most
cited for 2025-26 crypto regime/reversal detection (Gate, multiple sources). OI
*divergence* (price up, OI down = weak rally) and *liquidation clusters* (forced-
flow exhaustion) are classic crowding/exhaustion gauges. Bybit exposes both via
public endpoints — a genuinely new keyless data source.

### Hypothesis
An OI/liquidation **regime gate** (defensive sizing or signal confirmation) adds
value over the OHLCV-only book — e.g. de-gross when OI is climbing into a
stretched move (crowded), or fade exhaustion after a large liquidation cluster.
**Prior:** the project has refuted most alt-data (F&G, on-chain, gtrends, BTC.D,
DVOL-as-signal) — OI/liquidations are more *mechanically* linked to price than
those sentiment proxies, but the bar is the same and look-ahead is the main trap.

### Data (step 0)
New `data/download_oi.py` (Bybit `/v5/market/open-interest`) and
`data/download_liquidations.py` (Bybit liquidation stream/REST). Both keyless;
spec the exact endpoints, the bar-alignment to the OHLCV cache, and the
**timestamp-≤-t** alignment rule (memory `new_data_sources` flags a prior on-chain
look-ahead bug — same trap class).

### Files (research only)
- Downloader specs + `analysis/research/research_oi_liq.py`, writeup
  `analysis/research_oi_liq.md`.

### Falsification protocol / acceptance bar
- **Look-ahead guard (primary risk):** OI/liquidation features at bar `t` use only
  data timestamped ≤ `t`; demonstrate with a shifted-feature placebo that the
  edge vanishes when (correctly) lagged — i.e. confirm it survives *only* with
  causal alignment.
- **Bonferroni / DSR:** OI-divergence × liquidation-cluster × thresholds is a
  multi-hypothesis grid (memory `crypto_alpha_findings`: net-flow died under
  Bonferroni — same discipline here).
- **Adopt** only as a *gate* (multiplier on the momentum book), never a standalone
  primary, and only if the lift survives causal-alignment + DSR on SOL+ETH+BTC.

## Study L — Participation-of-volume (POV) execution scheduling

### Why (research grounding)
Execution today: maker-first re-quote (PR #120) + TWAP **for large orders only**
(memory `execution_optimization`). Neither adapts the child-order schedule to
*realised volume* — a POV (percentage-of-volume) scheduler caps participation at a
target rate of contemporaneous volume, the standard way to bound market impact on
larger clips without TWAP's clock-rigidity (relevant as the daemon's gross grows).

### Hypothesis
Scheduling a rebalance clip as a POV slice (trade ≤ `ρ%` of each interval's
volume) lowers realised impact vs the fixed-clock TWAP on the larger rebalances,
at acceptable timing risk. **Prior:** on a 3-asset daily book the clips are small
relative to BTC/ETH/SOL volume, so impact is already minimal — POV likely only
matters above a size threshold, mirroring the TWAP-large-only finding. The study
quantifies that threshold.

### Mechanism
Simulate over historical volume bars: child size each interval =
`min(remaining, ρ · interval_volume)`, `ρ ∈ {5, 10, 20}%`, bounded by the
maker-first chase guards (Item 3). A/B vs TWAP and vs single maker-first clip on
impact/slippage-vs-arrival across order-size buckets.

### Files (research only)
- Extend `analysis/execution_study.py` with a POV simulator, writeup
  `analysis/research_pov.md`. Production spec (post-verdict only): a
  `participation_rate` param on the large-order execution path, off by default.

### Falsification protocol / acceptance bar
- **Size-bucketed:** report impact by order-size bucket — the expected finding is
  "POV ≈ TWAP/maker-first below threshold X, better above it." Name X.
- **Timing-risk honest:** POV can lag a fast tape; report slippage-vs-arrival p95,
  not just the mean (a scheduler that minimises mean impact but fattens the tail
  on adverse moves is refuted for this book).
- **Adopt** only for orders above the measured threshold; below it, the existing
  maker-first/TWAP split stands.

## Sources (this round)
- HRP on crypto (ScienceDirect): <https://www.sciencedirect.com/science/article/abs/pii/S154461232030177X>
- Schur Complementary Allocation (HRP↔min-var unification): <https://arxiv.org/pdf/2411.05807>
- OI / funding / liquidation derivative signals (Gate, 2026): <https://web3.gate.com/crypto-wiki/article/how-do-derivatives-market-signals-predict-crypto-price-movements-in-2025-futures-open-interest-funding-rates-and-liquidation-data-explained-20260206>
- RL-Bayesian HRP (allocator context): <https://arxiv.org/pdf/2508.11856>

---

# Research round — 2026-05-31 (e)

> Fifth sweep on **feature stationarity, forward-looking risk, and validation
> rigor** — three López de Prado / vol-forecasting techniques the project's
> infra doesn't yet have. Studies M and O are *infrastructure* studies (they
> harden how every other study is judged); N is a sizing study. As always,
> falsifiable, cost-honest, leak-free.

## Study M — Fractional differentiation for stationary-yet-memoryful features

### Why (research grounding)
The signal/feature stack works on raw price (`close`) and integer-differenced
returns (`_trailing_momentum`, `realised_vol` — `strategy/tsmom.py:83,114`).
Returns are stationary but **memoryless**; prices are memoryful but **non-
stationary**. López de Prado's fractional differentiation differences by a real
`d ∈ (0,1)` to hit the minimum `d` that passes an ADF stationarity test while
**retaining maximum memory** — across 87 liquid futures, `d < 0.6` sufficed,
proving integer differencing (d=1, i.e. returns) systematically *over*-differences
and discards predictive memory (Hudson & Thames; Springer 10.1007/s12572-021-00299-5).

### Hypothesis
A fractionally-differenced price series (fixed-width window, threshold-truncated
weights) is a better input to the momentum/vol estimators than raw returns —
either lifting signal IC or stabilising the vol estimate. **Prior:** the project's
edge is robust-by-construction (multi-horizon sign blend), so frac-diff may add
little to the *sign* signal; the more plausible win is as a cleaner input to
future ML features (feeds Study G's meta-model) or vol estimation. Frame the
verdict accordingly.

### Mechanism
Add `frac_diff(series, d, thresh)` (fixed-width window per AFML ch.5): find the
min `d` passing ADF at the 95% level per asset; produce the fractionally-diff
series; A/B (a) momentum sign computed on frac-diff vs raw return, (b) frac-diff
as an additional meta-feature in Study G. Sweep `d ∈ {0.2,0.3,0.4,0.5,0.6}` plus
the ADF-min-`d`.

### Files (research only)
- `analysis/research/research_fracdiff.py` (+ a `frac_diff` helper), writeup
  `analysis/research_fracdiff.md`.

### Falsification protocol / acceptance bar
- **Stationarity check reported:** ADF stat + p-value per asset at the chosen `d`
  (the whole point is min-`d` passing ADF — show it passes).
- **Leak-free fixed-width window:** weights truncated below `thresh`; the value at
  bar `t` uses only `t` and earlier (the fixed-width method exists precisely to
  avoid the expanding-window backshift leak — verify).
- **Adopt** only if frac-diff features beat raw-return features in an OOS IC or
  Sharpe sense under purged CV (Study O), on SOL+ETH+BTC. If the sign-blend is
  already saturated, **refute for the signal** but note whether it helps Study G's
  meta-features — a partial, scoped verdict.

## Study N — Forward-looking (EWMA/GARCH) vol forecast for vol-targeting

### Why (research grounding)
Vol-targeting uses **trailing realised** vol (`realised_vol`,
`strategy/tsmom.py:83`): `weight = target_vol / realised_vol`. Trailing vol *lags*
regime changes — it sizes up into a vol spike and down into a calm-down, exactly
backwards at turning points. A **forecast** vol (EWMA/RiskMetrics λ, or a GARCH(1,1)
one-step-ahead) anticipates clustering and is the standard vol-targeting input in
the managed-vol literature. The project has EWMA nowhere in the sizing path.

### Hypothesis
Replacing trailing realised vol with a one-step-ahead vol *forecast* in the
vol-target denominator tightens realised-vol-vs-target tracking and improves
risk-adjusted return at turning points, at no extra data cost. **Prior:** EWMA is
a near-free win for tracking; GARCH adds estimation noise and may not beat EWMA on
a 3-asset daily book — expect "EWMA ≈ GARCH > trailing, marginally."

### Mechanism
Add `ewma_vol(returns, lam)` (λ ∈ {0.94 RiskMetrics, 0.97}) and optionally
`garch_forecast_vol(returns)` (statsmodels/arch one-step-ahead). Drop into the
`tsmom_signals` vol slot behind a `vol_estimator` switch; **control =
`realised_vol`**, calibrated to equal mean gross. Measure realised-vol-vs-target
tracking error (the primary metric) and Sharpe/Calmar (secondary).

### Files (research only)
- `analysis/research/research_vol_forecast.py`, writeup
  `analysis/research_vol_forecast.md`. (`arch` lib may need the `.venv` — note if
  an extra dep is required; EWMA is pure-numpy and dep-free.)

### Falsification protocol / acceptance bar
- **Leverage-matched** control (equal mean gross) — else it's just a leverage knob.
- **Leak-free:** the one-step-ahead forecast for sizing the `t→t+1` position uses
  data through `t` only (no in-sample GARCH fit over the whole series — refit/
  expanding or rolling).
- **Primary metric = tracking error** of realised book vol to target; adopt if
  EWMA/GARCH cuts tracking error AND ΔSharpe ≥ −0.05 on all assets. If trailing
  realised already tracks tightly at daily cadence, **refute and log** the
  tracking-error numbers.

## Study O — Combinatorial Purged Cross-Validation (CPCV) for the validation infra

### Why (research grounding)
Item 1 ships DSR + CSCV/PBO (memory `overfitting_audit`); the backlog adds purged
walk-forward. **CPCV** (López de Prado, AFML ch.12) is the stronger, unifying
upgrade: instead of one chronological OOS path, it draws `C(N,k)` combinatorial
train/test splits — **purged + embargoed** — yielding `φ` independent backtest
*paths*. With enough paths the backtest-Sharpe variance shrinks until the
false-discovery probability is negligible (mlfinlab; SSRN 4778909). It produces a
*distribution* of OOS Sharpes, not a point estimate — the right denominator for
this project's heavy search history.

### Hypothesis
CPCV gives a materially more honest OOS Sharpe distribution (and a directly-
computed PBO from path rank-degradation) than the single walk-forward path,
changing which configs look "real." Likely outcome: it *widens* the OOS Sharpe CI
and confirms the memory `overfitting_audit` finding (no config clears DSR>0.95) —
i.e. it should make the project *more* conservative, which is the point.

### Mechanism
Add `cpcv_paths(returns, n_groups=N, n_test=k, embargo)` to
`analysis/significance.py` (sibling to the existing `cscv_pbo`): generate the
`C(N,k)` purged+embargoed splits, reconstruct the `φ` paths, return the per-path
Sharpe distribution + a PBO computed from in-sample-best→OOS-rank degradation.
Default a sensible `(N,k)` (e.g. N=6, k=2 → 15 splits, φ=5 paths) and document
the path-count formula.

### Files (research only)
- Extend `analysis/significance.py` (research path), demo in
  `analysis/research_cpcv.py`, writeup `analysis/research_cpcv.md`.

### Falsification protocol / acceptance bar
- **Purge + embargo mandatory:** train obs whose label window overlaps any test
  group are dropped; an embargo gap follows each test group (the 720-bar lookback
  leaks hard — memory `tsmom_signal_enhancements`). Unit-style assertion: no
  train index lies within `[test_start − horizon, test_end + embargo]`.
- **Path-count correctness:** assert φ matches the `k·C(N,k)/N` formula for the
  chosen `(N,k)`.
- **Acceptance = adopted into the audit toolkit** if its PBO/Sharpe-distribution
  is internally consistent with the existing CSCV/PBO on a known case (validation
  of the validator), then used to re-judge the deployed book. This is infra: the
  "win" is a more honest denominator, not a new edge.

## Sources (this round)
- Fractional differentiation (Hudson & Thames): <https://hudsonthames.org/fractional-differentiation/>
- Frac-diff stationarity-vs-memory (Springer): <https://link.springer.com/article/10.1007/s12572-021-00299-5>
- CPCV (mlfinlab docs): <https://www.mlfinlab.com/en/latest/cross_validation/cpcv.html>
- CPCV method & paths (Towards AI): <https://towardsai.net/p/l/the-combinatorial-purged-cross-validation-method>
- Vol-targeting / managed vol (Research Affiliates, already in root sources): see top-of-doc Sources

---

# Research round — 2026-05-31 (f)

> **Reconciliation note (read first).** Per the cross-session memory index, the
> codebase has advanced past this doc's header state (`a46ac2b`): priority
> **Items 1–3 + purged/embargoed walk-forward shipped** (PRs #162/#178/#181/#183
> — DSR/PBO via `analysis/significance.cscv_pbo` + `deflated_sharpe_ratio`,
> book-level vol targeting, execution adverse-selection guards, IS/OOS embargo),
> and **PR #168 delivered HRP + a signal ensemble + Almgren-Chriss execution**,
> **PR #176 a regime crisis gate**. Consequences for the studies above:
> - **Study J (HRP/Schur) is SUPERSEDED** by PR #168's HRP — keep only the
>   *Schur-complement interpolation* (arXiv:2411.05807) as a possible extension if
>   PR #168 shipped plain HRP without it; otherwise drop J.
> - **Study C (laddered) / L (POV)** now sit *alongside* PR #168's Almgren-Chriss
>   scheduler — re-scope them as A/B challengers to AC, not to bare maker-first.
> - **Study O (CPCV)** remains net-new (it extends, not duplicates, the shipped
>   `cscv_pbo`). Studies A, B, D, E, F, G, H, I, M, N are unaffected.
>
> This round therefore pivots to the project's actual frontier: the book is
> **live and decaying** (memory: deployed TSMOM 2026-YTD Sharpe −0.26, fat tails
> kurt 25, regime-dependent, GH #174 open). The highest-value open work is no
> longer finding new alpha — it is **detecting decay, measuring realised execution,
> and bounding capacity** on the edge already in production.

## Study P — Live alpha-decay / regime-health monitor

### Why (research grounding)
The deployed book's 2026-YTD Sharpe is −0.26 vs a backtest 1.349 (memory
`quant_deepdive_session12`) — exactly the "calibrated at 2bps, realised at 4bps"
silent-erosion failure mode (kx.com live-TCA). Nothing in `live/` currently
*tests whether the live edge still matches the backtest distribution* — the
circuit breakers fire on equity/drawdown, not on **statistical alpha decay**.

### Hypothesis
A sequential monitor on the live equity/return stream can flag alpha decay or a
regime break **earlier and more specifically** than the existing drawdown
breaker — distinguishing "normal vol-scaled drawdown inside the bootstrap CI"
from "live Sharpe has structurally fallen out of its backtest distribution."

### Mechanism
A `live/alpha_monitor.py` (spec; research-validated first) computing, per
rebalance:
1. **CUSUM** of realised-minus-expected per-bar return (expected = 0 under the
   null of unchanged edge); alarm when cumulative deviation exceeds an
   ARL-calibrated threshold.
2. **Rolling live Sharpe vs the stationary-bootstrap backtest CI** (the CI infra
   exists in `analysis/significance.py`): flag when live Sharpe exits the lower
   bound for `k` consecutive windows.
3. **Page-Hinkley / SPRT** structural-break test on the equity curve as a second
   detector (agreement reduces false alarms).
Output: a graded health state (green/watch/decayed) → existing alerter
(`live/alerter.py`) + metrics (`live/metrics.py`), **not** an auto-flatten
(human-in-the-loop; memory `dynamic_risk_overlays` warns against runaway
automation).

### Files (research only)
- `analysis/research/research_alpha_decay.py` (back-test the detectors on the
  deployed series cache in `results/` — memory `quant_deepdive_session12`),
  writeup `analysis/research_alpha_decay.md`. Production `live/alpha_monitor.py`
  spec only.

### Falsification protocol / acceptance bar
- **ARL calibration:** false-alarm rate on *in-distribution* bootstrap resamples
  of the backtest returns must be ≤ a stated budget (e.g. 1/yr) — a monitor that
  cries wolf is worse than none.
- **Detection power:** on synthetic decayed series (Sharpe halved / sign-flipped
  at a known breakpoint), report detection delay; adopt only if it beats the
  drawdown breaker's delay at equal false-alarm rate.
- **Backtest on the real 2026 drawdown:** would it have flagged the −0.26 YTD
  regime before the drawdown breaker? Report the date it would have fired.

## Study Q — Post-trade transaction-cost analysis (TCA) framework

### Why (research grounding)
PR #120 + PR #168 ship maker-first + Almgren-Chriss execution and Item 3 logs an
`executions` table — but there is **no systematic post-trade TCA** turning those
rows into a verdict on whether live execution matches assumptions. Implementation
shortfall vs arrival-mid/VWAP is the industry standard (CFA Institute; kx.com).
Backtests assume `fee_bps=5.5 + slippage_bps=5.0` (`backtest_tsmom`); TCA is how
you check production isn't quietly paying double.

### Hypothesis
A standing TCA report over the `executions` table reveals whether realised
implementation shortfall matches the backtest's 10.5 bps assumption (memory
`execution_optimization`), per asset, per regime, per execution mode
(maker-first vs AC vs taker fallback) — and whether the maker-fill-rate holds in
production.

### Mechanism
`analysis/tca.py` (spec) reading the `executions` table: per order compute
**implementation shortfall** = signed (avg_fill − arrival_mid)/arrival_mid in bps;
decompose into spread, delay, and impact components; benchmark vs interval-VWAP;
aggregate by asset / mode / vol-regime / order-size bucket. Feed the realised
mean+p95 back as the *new* slippage assumption for the next backtest (closing the
sim-to-live loop).

### Files (research only)
- `analysis/research/research_tca.py` validating the IS decomposition on the
  logged/replayed fills, writeup `analysis/research_tca.md`. Production
  `analysis/tca.py` + a `/api/metrics/tca` endpoint spec only.

### Falsification / acceptance bar
- **Identity check:** the IS components must sum to total IS per order (decomposition
  is exact, not approximate) — assert it.
- **Actionable verdict:** the report must state, with a CI, whether realised
  slippage ≤ the 10.5 bps backtest assumption; if realised > assumption, that is
  the *finding* (backtests are optimistic → re-run gates with the live number).
- **No look-ahead in benchmarks:** arrival-mid is the quote at order-submit time,
  VWAP over the execution interval only.

## Study R — Strategy capacity / market-impact decay analysis

### Why (research grounding)
Every result in this project is at backtest scale; none bounds **capacity** — the
AUM at which the SOL/ETH/BTC book's own market impact erodes the edge. With an
Almgren-Chriss impact model now in the codebase (PR #168) and ADV available from
the OHLCV cache, capacity is computable and is the key input to live position
limits (the gross-exposure cap, memory `tsmom_live_hardening`, is currently a
risk cap, not a capacity-derived one).

### Hypothesis
There is an AUM `A*` beyond which projected impact cost (AC model × order size as
a fraction of ADV) overtakes the net edge per rebalance; `A*` is materially
*lower* for SOL than BTC (thinner book), so the binding constraint is the
highest-Sharpe sleeve. Quantify `A*` per asset and for the book.

### Mechanism
For a grid of AUM levels, size the daily rebalance orders, express each as a % of
that asset's ADV, run them through the AC impact model, subtract projected impact
from the backtest gross edge, and find the AUM where net Sharpe crosses a floor
(e.g. drops below the DSR-deflated bar). Stress with a thin-liquidity (high-vol)
sub-sample.

### Files (research only)
- `analysis/research/research_capacity.py` (reuse the AC model from PR #168 +
  ADV from the cache), writeup `analysis/research_capacity.md`.

### Falsification / acceptance bar
- **Monotonicity & sanity:** net Sharpe must be non-increasing in AUM; `A*` for
  SOL < ETH < BTC (else the impact model or ADV alignment is wrong — investigate).
- **Conservative impact:** use the AC params *as calibrated by Study Q's live TCA*
  if available, else the model default + a stated safety multiple; report `A*`
  under both.
- **Deliverable:** a recommended per-asset notional cap derived from `A*`, to feed
  the gross-exposure cap as a *capacity* bound, not just a risk bound.

## Sources (this round)
- Live TCA / drift detection vs alpha decay (KX): <https://kx.com/blog/drift-detections-blind-spot-how-live-tca-insights-help-firms-win-the-race-against-alpha-decay/>
- Alpha decay & transaction costs, multi-period (arXiv 2502.04284): <https://arxiv.org/abs/2502.04284>
- Trade strategy & execution / implementation shortfall (CFA Institute): <https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/trade-strategy-execution>
- Alpha decay (practitioner): <https://markrbest.github.io/alpha-decay/>

---

## Study S — Spread-adjusted volatility scaling

### Why (research grounding)
The vol-targeting path (`strategy/tsmom.py:83`, `live/tsmom_trader.py`) sizes
positions as `weight = target_vol / realized_vol`. This correctly shrinks in
high-volatility regimes, but **ignores the bid-ask spread dimension of risk**: in
crypto, spreads can widen 3–10× during stress *at the same time* as vol spikes,
making the true round-trip cost 2–4× the backtest assumption while sizing *stays
flat* (or even *increases* slightly as realised vol mean-reverts faster than
spreads normalise).

The Amihud (2002) illiquidity ratio and Kyle (1985) price-impact model both treat
normalised spread (`(ask−bid)/mid`) as an illiquidity proxy that is independently
predictive of intraday returns and costs. Grinold & Kahn (Active Portfolio
Management, ch. 14) derive that the optimal holding in the presence of transaction
costs is proportional to `α / (λ · cost²)` — bid-ask spread enters the denominator
*alongside* vol. Ignoring it systematically over-trades in illiquid windows.

### Hypothesis
Augmenting the vol-target denominator with a normalised spread term,
`weight = target_vol / (realized_vol + λ · spread_bps / 100)`, where `λ` is
calibrated to equalise the marginal contribution of one unit of vol-risk with one
unit of spread-risk, will reduce unnecessary churn in wide-spread regimes and
improve **net** (post-cost) Sharpe without materially reducing gross Sharpe.
**Prior:** the vol signal already captures most stress regimes; spread is
correlated with vol at low frequency but leads at the sub-hour horizon — the
incremental gain is expected to be modest (0.05–0.15 net Sharpe) but the
direction should be unambiguous.

### Mechanism
At each hourly bar, record `spread_bps = (ask − bid) / mid × 10_000` from the
best-quote response (already available in `execution/broker.py`). Compute a 4h
EWMA of spread to smooth microstructure noise. Calibrate `λ` by setting it so
that `λ · median_spread / 100 = 0.10 × median_realized_vol` (spread contributes
10% of the denominator at median liquidity; this preserves the vol-targeting
behaviour on ordinary days). Sweep `λ ∈ {0.05, 0.10, 0.20, 0.30, 0.50}` relative
to the above calibration point.

### Files (research only)
- `analysis/research/research_spread_sizing.py` — attach the spread series from
  the OHLCV cache (use high−low as a daily spread proxy where tick-level data is
  unavailable; flag the approximation clearly), run the sweep with purged CV;
  writeup `analysis/research_spread_sizing.md`.

### Falsification / acceptance bar
- **Correlation check first:** if `corr(spread_bps_ewma, realized_vol)` > 0.85
  over the full history, spread adds no independent information and the study is
  refuted as *redundant with vol* before sizing.
- **Net Sharpe must improve:** compare gross-Sharpe and net-Sharpe (with realistic
  fee + impact model) for spread-adjusted vs. vol-only sizing under purged OOS.
  If net Sharpe does not improve at the 68% bootstrap CI level, refute.
- **No artificial look-ahead:** the spread used at rebalance time `t` must be
  available at `t` (i.e., last known best-quote, not the bar's high−low which
  spans the future). Flag clearly if using high−low proxy.
- **Adopt:** only if improvement is replicated across all three assets (SOL/ETH/BTC)
  individually — a single-asset win is insufficient.

---

## Study T — Realised-skewness cascade gate

### Why (research grounding)
The Session-12 quant deep-dive (memory `quant_deepdive_session12`) found the
deployed TSMOM book has excess kurtosis ≈ 25 — extreme fat tails — and the 2026-YTD
Sharpe is −0.26, consistent with a leftward tail-clustering episode. Harvey &
Siddique (2000, *Journal of Finance*) show that **conditional skewness** predicts
next-period returns after controlling for mean and variance; assets with negative
skewness carry a premium *precisely because* investors dislike left-tail clustering.
In crypto, negative intraday skewness frequently precedes liquidation cascades that
amplify drawdowns across BTC/ETH/SOL simultaneously.

The existing risk overlays (VaR, drawdown de-risk, vol-regime, corr — `risk/manager.py`,
off by default) respond *after* drawdown has occurred. A realised-skewness gate
would respond to distributional shape *before* the loss event, as the distribution
begins to skew left.

### Hypothesis
Rolling short-window (24h, 48h) realised skewness of 1h log-returns, when it drops
below a threshold (e.g. −1.5 σ), is a *leading* indicator of the next 24–48h
drawdown and warrants reducing gross exposure to 50%. The gate should close
(restore sizing) when skewness normalises above −0.5. **Prior:** skewness is noisy
at short windows; the test may find p > 0.1 for predictive power after adjusting
for autocorrelation — refutation is the expected baseline.

### Mechanism
Compute `skew_24h[t]` = Fisher skewness of the last 24 × 1h log-returns; apply
scipy `stats.skew` or the unbiased estimator. Gate: if `skew_24h < −1.5`,
`gross_exposure_scalar *= 0.50`; if `skew_24h > −0.5`, restore to 1.0 (with a
1-bar cooldown to prevent flip-flopping). Sweep thresholds
`{−1.0, −1.5, −2.0, −2.5}` in combination with window lengths `{12h, 24h, 48h}`.

Back-test the gate's conditional-return predictive power separately (a gate is
only defensible if the post-gate regime truly has lower expected return or higher
downside, not just higher vol — the vol-regime overlay already handles vol).

### Files (research only)
- `analysis/research/research_skew_gate.py` — produce: (a) a scatter of
  `skew_24h[t]` vs `next_24h_return[t]` with a lowess fit; (b) conditional
  return distribution (gated vs non-gated bars); (c) full backtest comparison
  with and without the gate; writeup `analysis/research_skew_gate.md`.

### Falsification / acceptance bar
- **Predictive-power test first:** regress `next_24h_return` on `skew_24h` with
  Newey-West standard errors (lag=24). If the slope is not significant at p < 0.10,
  refute — do not proceed to the backtest.
- **Gate must not just be a vol surrogate:** partial-correlation after removing
  `realized_vol` must remain significant; otherwise the vol-regime overlay is
  sufficient.
- **Drawdown improvement required:** max drawdown during gated periods must be
  materially (>10%) shallower than an equal-time-window control sample matched on
  vol level.
- **No in-sample threshold fitting:** hold the last 20% of the sample strictly
  out-of-sample; choose thresholds on the first 80% only.

---

## Study U — Bayesian lookback re-weighting (live parameter adaptation)

### Why (research grounding)
The overfitting audit (memory `overfitting_audit`, PR #162) found that the SOL
lookback=720h is the primary source of edge (PBO=0.004) but that **no config
clears DSR>0.95** due to fat tails + 36-trial selection pressure. The production
system is therefore committed to a single lookback (720h) that was optimal on
historical data but may shift as market structure evolves (e.g., the 2025–2026
regime shift visible in Session 12). The current walk-forward reopt (`analysis/reopt.py`)
picks a *single winner* per window — it is a frequentist MAP estimator.

Bayesian model averaging (BMA) over the lookback grid maintains a posterior
`p(lb | data)` that is updated sequentially as new OOS bars arrive. If 720h
continues to dominate, the posterior collapses there and BMA = fixed-720h
(no harm done). If a regime shift makes a different lookback better, the posterior
re-weights adaptively *without a full refit*, keeping selection pressure bounded
(no new trial budget is consumed). This is the parametric equivalent of the
ensemble approach — "ensemble over the lookback axis" — and is more principled
than the winner-takes-all reopt.

References: Lo (2002) "The Statistics of Sharpe Ratios"; Hoeting et al. (1999)
"Bayesian Model Averaging"; the AFML chapter on feature importance ensemble
(López de Prado, ch. 8).

### Hypothesis
A BMA signal `signal_bma[t] = Σ_lb p(lb|data_{<t}) · signal(lb)[t]` has lower
realised parameter risk than the fixed-720h signal (lower variance of OOS Sharpe
across sub-periods) while retaining ≥ 95% of the peak-lb Sharpe. The posterior
should converge: if 720h is truly dominant, `p(720h | data)` > 0.8 within 30 days
of new data — this convergence test is itself a robustness check on the lookback
selection.

### Mechanism
Grid: `lb ∈ {168, 336, 504, 720, 1008}` hours (same as existing reopt). Prior:
uniform (non-informative). Likelihood update at each new OOS bar: for each `lb`,
compute the signed P&L attribution (1-bar log-return × prior-bar signal sign);
update the log-posterior as `log p(lb) += β · log_likelihood(lb)`, renormalise.
`β` is a **forgetting factor** (≈ 0.995) to down-weight stale observations.
The BMA signal is the posterior-weighted average of the five lookback signals at
each bar.

Run in research-mode replay: treat the last 6 months of backtest data as a live
stream; initialise uniform prior; compare BMA vs fixed-720h vs. MAP-reopt on
Sharpe, max-DD, and rolling Sharpe variance.

### Files (research only)
- `analysis/research/research_bma_lookback.py` — implement the sequential
  Bayesian update loop (pure-numpy, no probabilistic-programming dependency);
  produce posterior-trace plots, BMA vs baselines table, convergence test;
  writeup `analysis/research_bma_lookback.md`.

### Falsification / acceptance bar
- **Posterior convergence test:** run on 2022–2024 data; report `p(720h)` at
  6-month, 12-month, 24-month marks. If `p(720h) < 0.5` at 24 months, the 720h
  selection itself is questionable — escalate as a finding.
- **OOS Sharpe parity:** BMA net Sharpe must be ≥ 95% of fixed-720h on the OOS
  period; if it is lower, the averaging dilutes edge and the study is refuted as
  *harmfully diffuse*.
- **Complexity budget:** the BMA update is O(N_lb) per bar, trivially cheap; if
  the implementation requires any offline fitting step, it violates the spirit
  (online update only — flag and redesign).
- **Adopt** only if rolling-Sharpe std-dev across 6-month sub-periods is
  statistically lower for BMA than fixed-720h (F-test on variance, p < 0.10).

## Sources (this round)
- Amihud illiquidity ratio (2002): <https://www.sciencedirect.com/science/article/pii/S0304405X02002070>
- Conditional skewness in asset pricing / Harvey & Siddique (2000, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00247>
- Bayesian model averaging overview / Hoeting et al. (1999): <https://www.tandfonline.com/doi/abs/10.1080/01621459.1999.10473853>
- The Statistics of Sharpe Ratios / Lo (2002): <https://www.pm-research.com/content/iijfandd/18/4/36>

---

## Study V — Cross-exchange funding divergence as a positioning-crowdedness gate

### Why (research grounding)
Study F (absolute funding-extreme gate) triggers when Bybit funding is extreme in
*level* — but Bybit and Binance, the two dominant perp venues, frequently diverge
in funding rate even when neither is extreme. This divergence is a direct proxy for
**localised positioning imbalance**: when Bybit funding > Binance funding by a
material margin (e.g., >3 bps per 8h interval for ≥3 consecutive payments), longs
are crowded on Bybit relative to Binance. Arbitrageurs eventually flatten the
difference through cross-venue positions — and the forced unwind of the crowded
venue often triggers a short-term adverse return for the direction of the crowding.

The project already downloads Binance Vision funding via a keyless downloader
(memory `new_data_sources`). The raw differential is therefore computable without
new data infra. Crypto practitioners at BlockScholes and Paradigm routinely monitor
cross-venue basis as a positioning-crowdedness signal distinct from the absolute
level.

This is mechanistically distinct from Study F: Study F gates on *level* (both
venues extreme simultaneously = market-wide crowding); Study V gates on
*differential* (venue-specific crowding, even when absolute levels are moderate).
The two can be combined additively.

### Hypothesis
A sustained Bybit-minus-Binance funding differential greater than `+δ` bps for
the previous `k` consecutive 8h intervals (longs crowded on Bybit) predicts a
negative excess return over the following 8–24h for the affected asset. Conversely,
`−δ` predicts positive excess return (shorts crowded, squeeze risk). **Prior:** the
carry paper (refuted, memory `new_data_sources`) ruled out funding *level* as an
alpha source; the *differential* is a different test — refutation should be expected
but the mechanism is cleaner. Expected outcome: p-value marginal at 0.05–0.15 after
HAC correction.

### Mechanism
Compute `diff_bps[t] = funding_bybit[t] − funding_binance[t]` per asset, per 8h
interval. Gate: if `diff_bps` > `δ` for ≥ `k` consecutive intervals, flag as
"Bybit-crowded-long"; reduce TSMOM longs for that asset by 50%. Mirror for shorts.
Sweep `δ ∈ {1, 2, 3, 5}` bps and `k ∈ {2, 3, 5}`.

Cross-validate the gate's predictive power using purged CV (OOS window ≥ 6 months);
the gate must not coincide mechanically with absolute-funding extremes (partial
correlation check vs Study F trigger).

### Files (research only)
- `analysis/research/research_funding_divergence.py` — load Bybit funding from
  `live/metrics.py` SQLite (or the cache) and Binance Vision funding from the
  existing downloader; compute differential; run the HAC regression + backtest;
  writeup `analysis/research_funding_divergence.md`.

### Falsification / acceptance bar
- **Independence from Study F:** `corr(diff_bps, abs_funding_bybit)` < 0.6 over
  the full sample — if higher, this is just a noisier version of Study F; refute.
- **HAC regression:** Newey-West slope of `diff_bps[t]` on `next_8h_return[t]` must
  be significant at p < 0.10 per asset; aggregate across assets using a
  Fisher combined p-value. If no asset clears p < 0.15, refute.
- **Live data required:** if the Binance Vision funding cache does not have
  sufficient history (< 12 months per asset), flag the data gap and defer — do not
  fit on fewer than 1,000 funding observations per asset.

---

## Study W — Micro-price order-book imbalance for maker entry timing

### Why (research grounding)
The maker-first rebalance path (`execution/broker.py`, PRs #120/#168) quotes to the
live best bid or best ask and re-quotes unfilled remainder. The current quoting
target is the **mid** or **near side** — it does not incorporate *order book depth*.
The **micro-price** (`= (ask_qty·bid + bid_qty·ask) / (bid_qty + ask_qty)`) weights
the mid by depth: a book with 10× more bid volume than ask volume has a micro-price
materially *below* the arithmetic mid, predicting short-term downward pressure (the
ask side is thin and will move up on any buy pressure). Quoting *toward* micro-price
rather than the mid or near side should:
1. Improve fill rates on the favored side (quote closer to where price is drifting).
2. Reduce adverse selection (avoid posting aggressive limit orders into a book that
   is about to move against the order).

This is the Stoikov (2009) market-maker framework applied to a taker (the TSMOM
daemon is a slow directional trader, not a MM, but the same depth-weighting applies
to entry timing). Crypto HFT firms routinely use 5-level order-book imbalance as
the cheapest short-horizon alpha; a daily rebalancer can benefit at a much coarser
level.

### Hypothesis
Using micro-price as the quoting reference (instead of mid) improves **maker fill
rate** (fraction of orders filled without fallback to taker) by ≥3 percentage
points and reduces realised implementation shortfall per order by ≥1 bps,
measured in the `executions` table. **Prior:** the fill improvement is expected to
be small for a low-urgency daily rebalancer (the book depth changes faster than the
rebalance cycle) — the test may find the effect is statistically insignificant at
the order count available in live data; in that case, the research uses simulated
order-book replay.

### Mechanism
At rebalance time, request the 5-level order book snapshot (`execution/broker.py`
`fetch_order_book`). Compute `micro_price = (ask_vol_1·bid_1 + bid_vol_1·ask_1) /
(bid_vol_1 + ask_vol_1)` (level-1 sufficient; extend to L5 if available).
Quoting rule: if `micro_price > mid`, the book leans ask-light → post limit buy at
`micro_price − ε` (closer to ask than the mid quote); if `micro_price < mid`, post
limit sell at `micro_price + ε`.

Back-test using the recorded tick data in the executions SQLite (Study Q
infrastructure); if live order-book history is insufficient, use Binance Vision
L2 snapshots as a proxy with a disclaimer.

### Files (research only)
- `analysis/research/research_microprice.py` — replay the `executions` log with
  both the current mid-quoting rule and the micro-price rule; estimate fill rate
  improvement and IS improvement; also validate micro-price as a ≤5-minute return
  predictor (the fundamental claim); writeup `analysis/research_microprice.md`.

### Falsification / acceptance bar
- **Predictive validity first:** regress `next_5m_return` on `(micro_price − mid)/mid`
  using all available order-book snapshots; Newey-West p < 0.05 at the 1m horizon
  required. If not, micro-price carries no signal at our timescale — refute.
- **Fill-rate improvement ≥3 pp:** if the replay shows < 3 pp improvement in fill
  rate, the benefit is smaller than noise in the order-routing logic — refute as
  *not worth the complexity*.
- **No extra latency budget:** the order-book fetch must be a single additional API
  call per rebalance (we already call `best_quote`; a full L2 snapshot is ~1 RTT
  more). If the Bybit API rate-limit is binding at current rebalance frequency,
  flag and defer.
- **Adopt** only if both predictive validity and fill-rate bar are met, confirmed
  on OOS data (last 3 months of live execution logs strictly held out).

## Sources (this round)
- Cross-venue funding divergence / basis (BlockScholes perspective): <https://www.blockscholes.com/crypto-volatility-101>
- Micro-price and order book imbalance (Stoikov 2009, extended): <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1393472>
- Order book imbalance as a HF predictor (Cont, Kukanov & Stoikov 2013): <https://www.jstor.org/stable/43304866>

---

## Study X — VPIN flow-toxicity gate for maker adverse-selection control

### Why (research grounding)
The maker-first rebalance path (PRs #120/#168) deliberately posts limit orders to
capture the spread, but limit orders are adversely selected by informed flow: when
a large directional trader (or a liquidation cascade) sweeps the book, the limit
order fills against the informed direction and immediately loses. The
**Volume-synchronized Probability of Informed Trading (VPIN)**, introduced by
Easley, López de Prado & O'Hara (2012), measures order-flow toxicity from the
signed volume imbalance within equal-volume buckets — it does not require a
structural model (unlike the classical PIN). Empirically, VPIN spikes 30–60 minutes
*before* large adverse price moves, making it a practical pre-execution risk signal.

The project logs fills in the `executions` table (Item 3 / PR #147); Study Q adds
implementation shortfall decomposition. VPIN is the upstream diagnostic that
would tell us *when* IS was high due to informed flow vs. random noise — it closes
the loop between execution monitoring (Study Q) and execution decisions
(do we post maker at all, or skip to taker in this window?).

### Hypothesis
Elevated VPIN (above the rolling 90th-percentile threshold at rebalance time) is
associated with significantly higher maker adverse-selection cost (negative
realized spread, high IS) for TSMOM's limit orders. When VPIN is elevated, the
expected benefit of the maker-first path turns negative and switching to immediate
taker execution would reduce net cost. **Prior:** VPIN has been validated on equity
futures and crypto spot; at the daily rebalance timescale the signal may be stale
(VPIN is designed for HF applications) — refutation on this ground is expected.

### Mechanism
Compute VPIN using 1h volume-bucket aggregates (the available granularity):
`VPIN = |V_buy − V_sell| / V_bucket` averaged over `n = 50` buckets. Use OBV
divergence (close vs prev_close direction × volume) to classify buy vs sell volume
in the absence of tick data (`V_buy ≈ V × (close > open)`, a standard approximation
for OHLCV data). Compute the rolling 90th percentile of VPIN over the prior 30 days.

Gate test: at each rebalance event in the backtest/replay, flag whether VPIN was
above/below threshold; compare IS (from Study Q decomposition) across the two
groups. Secondary: in-simulation, disable maker-first in high-VPIN bars and compare
net execution cost.

### Files (research only)
- `analysis/research/research_vpin.py` — VPIN estimator (OHLCV-based), threshold
  calibration, comparison of IS conditioned on VPIN quintile; writeup
  `analysis/research_vpin.md`.

### Falsification / acceptance bar
- **VPIN predictive validity:** Spearman correlation between VPIN[t] and
  `|next_1h_return[t]|` must be significant (p < 0.05, HAC corrected). If VPIN
  has no contemporaneous relationship with short-horizon realized vol, it is not
  a useful toxicity proxy with OHLCV data — refute.
- **IS-conditional difference:** mean IS for high-VPIN rebalances must be
  statistically higher (t-test p < 0.10 on available executions sample) than
  low-VPIN rebalances. If not significant, the hypothesis is not supported at
  current order volume — defer to accumulate more live fills.
- **No look-ahead in VPIN:** VPIN at rebalance time uses only data available
  before order submission (lag the VPIN by at least one bucket). Assert this
  explicitly in code.
- **Adopt** (as a maker-first inhibitor): only if both predictive validity and IS
  conditional difference are confirmed, AND the net Sharpe with the gate ≥ the net
  Sharpe without (taker cost penalty must not outweigh the IS saving).

---

## Study Y — Beveridge-Nelson trend/cycle decomposition as a cleaner momentum signal

### Why (research grounding)
The TSMOM signal is `sign(sum of trailing log-returns over lb bars)` — equivalently,
it follows the **cumulative price change** over a window. But any I(1) price series
can be decomposed into a **permanent** (random walk, true trend) component and a
**transitory** (mean-reverting, cycle) component via the Beveridge-Nelson (1981)
decomposition. A positive total return over `lb` bars could be driven by either:
(a) a genuine trend increment in the permanent component → follow it; or (b) a
temporary overshoot in the transitory component that will mean-revert → fade it.

The current signal ignores this distinction: when the cycle component has
temporarily inflated the cumulative return, the TSMOM signal reads "positive
trend" but is actually chasing noise that will reverse. Extracting the permanent
component via a local-level state-space model (Kalman filter) or the
Watson (1986) spectral estimator would give a momentum signal that is
*intrinsically* de-noised. This is categorically different from fractional
differencing (Study M), which addresses stationarity of the input feature, not the
permanent/transitory decomposition of the price level itself.

References: Beveridge & Nelson (1981) *J. of Monetary Economics*; Watson (1986)
*J. of Econometrics*; Morley, Nelson & Zivot (2003, *ReStat*) for the state-space
form; Engel & Hamilton (1990) for the regime-switching variant.

### Hypothesis
A momentum signal constructed from the *permanent* component of the price series
(via Kalman-filtered random walk extraction) has higher IC and lower false-signal
rate than the raw return-based signal, because it ignores transitory overshoots.
**Prior:** for a high-volatility asset like SOL, the signal/noise ratio is low and
the transitory component is large — the BN decomposition may improve IC materially.
For BTC (lower vol, cleaner trend), the improvement may be smaller. The hypothesis
is plausible but the Kalman filter adds a tuning parameter (signal/noise variance
ratio `q = σ²_η / σ²_ε`) that must be estimated from data, introducing a new
overfitting surface.

### Mechanism
Model the log-price as `p_t = μ_t + c_t` where `μ_t = μ_{t-1} + η_t` (random
walk, permanent component) and `c_t` is AR(1) (transitory component). Estimate
the system via maximum likelihood (EM algorithm or scipy.optimize on the Kalman
likelihood). Extract the filtered `μ̂_t` series. Construct the BN-momentum signal:
`signal_BN = sign(μ̂_t − μ̂_{t−lb})` — same structure as current TSMOM but
substituting the permanent-component increment for the raw return.

Sweep `lb ∈ {168, 336, 504, 720}` and `q ∈ {0.01, 0.05, 0.10, 0.20}` (the
signal/noise ratio controlling how responsive the Kalman filter is). Estimate `q`
in-sample per asset; use fixed estimate in OOS. Also try the closed-form BN
decomposition from Morley et al. (2003) as a check.

Use purged CV (Study O infrastructure) throughout; hold the last 20% strictly OOS.

### Files (research only)
- `analysis/research/research_bn_decomp.py` — Kalman-filter BN decomposition,
  sweep, OOS comparison vs raw TSMOM; writeup `analysis/research_bn_decomp.md`.

### Falsification / acceptance bar
- **Filter validity check:** the permanent component `μ̂_t` must be I(1) and the
  transitory `ĉ_t = p_t − μ̂_t` must be stationary (ADF p < 0.05 per asset).
  If the decomposition fails this basic check, the model is misspecified — refute.
- **IC improvement required:** the information coefficient (rank correlation of
  `signal_BN[t]` with `next_24h_return[t]`) must exceed the raw TSMOM IC by ≥ 0.01
  in absolute terms under purged OOS — a threshold small enough to be economically
  meaningful but requiring a clean directional improvement.
- **No parameter creep:** if IC is only positive for the one (lb, q) pair that was
  also best in-sample, refute as overfitted. Require IC > raw TSMOM IC for ≥ 3 of
  the 16 (lb, q) grid points in OOS.
- **Adopt** only if OOS Sharpe improvement is > 0.10 and confirmed on SOL+ETH
  individually (BTC allowed to be neutral given its lower-vol regime).

## Sources (this round)
- VPIN flow toxicity / Easley, López de Prado & O'Hara (2012): <https://academic.oup.com/rfs/article/25/5/1457/1572899>
- Beveridge-Nelson decomposition (1981): <https://www.sciencedirect.com/science/article/pii/0304393281900162>
- State-space BN decomposition / Morley, Nelson & Zivot (2003): <https://direct.mit.edu/rest/article-abstract/85/3/664/57511>

---

## Study Z — Maximum Diversification (MD) allocator

### Why (research grounding)
`analysis/portfolio_opt.py` implements five allocators: equal-weight,
inverse-vol (risk parity), min-variance, half-Kelly, and MVO+turnover-penalty.
The portfolio construction study (memory `portfolio_construction`, PR #30) found
equal-weight is hard to beat in gross Sharpe; MVO+turnover is the only win on
net metrics (−43% turnover). Neither method maximises *diversification* explicitly.

Choueifong & Coignard (2008) introduced the **Maximum Diversification (MD)**
portfolio: `w* = argmax (wᵀσ / √(wᵀΣw))` — maximise the ratio of the weighted-
average asset volatility to portfolio volatility. The numerator is the sum of
standalone risks; the denominator is the portfolio risk. When correlations are
zero, MD = inverse-vol (risk parity). As correlations rise, MD systematically
over-weights the least-correlated asset, making it *adaptive to correlation regime*
without requiring expected-return estimates.

For the BTC/ETH/SOL book, MD is a 3-asset constrained quadratic problem solvable
in closed form when long-only. It requires only the covariance matrix (already
estimated for min-variance), adds no new estimation surface, and is theoretically
optimal for diversification capture. The prior from the portfolio study is that
equal-weight is a strong baseline — MD may tie or marginally improve; the study is
worth running because it's architecturally complementary to HRP (Study J) and
fills the final theoretical gap in the allocator toolkit.

### Hypothesis
The MD portfolio outperforms equal-weight on realised Sharpe in moderate-to-high
correlation regimes (cross-asset corr > 0.5) while matching it in low-correlation
regimes, because it systematically reduces weight on the more-correlated asset.
**Prior:** with only 3 assets, the benefit over risk parity is small (the
diversification ratio improves by less than 5% vs. equal-weight in typical
crypto correlations); expect a marginal improvement or tie.

### Mechanism
Add `_max_diversification(Σ, σ)` to `analysis/portfolio_opt.py`:
`w* = Σ⁻¹σ / (1ᵀΣ⁻¹σ)` (the closed-form solution under long-only, no
leverage constraint; verify by checking it maximises the diversification
ratio `wᵀσ / √(wᵀΣw)` at the solution). Use the same rolling 720h covariance
window as min-variance. Run `run_portfolio_backtest` with method=`max_div` against
the equal-weight and MVO+turnover baselines. Report Sharpe, max-DD, turnover,
and the diversification ratio over time.

### Files (research only)
- Add `_max_diversification` to `analysis/portfolio_opt.py` and a research script
  `analysis/research/research_max_div.py` that runs the comparative backtest;
  writeup `analysis/research_max_div.md`.

### Falsification / acceptance bar
- **Diversification ratio > equal-weight:** the realised diversification ratio
  (`wᵀσ / σ_portfolio`) must be higher for MD than equal-weight on average. If
  not, the implementation is wrong.
- **Sharpe at least equal:** OOS Sharpe (purged CV) must be within −0.05 of
  equal-weight. If MD reduces Sharpe more than 0.05, the diversification
  maximisation is harming risk-adjusted return — refute as **harmful in this
  universe**.
- **Turnover acceptable:** annualised turnover must be ≤ 1.5× equal-weight
  turnover; otherwise the rebalancing cost erodes any Sharpe gain.
- **Adopt** only if Sharpe improvement ≥ 0.05 over equal-weight AND over
  MVO+turnover on the OOS period — must beat both current best methods.

---

## Study AA — Crypto flash-crash scenario P&L stress test

### Why (research grounding)
All backtest metrics in this project are averages over a multi-year sample.
The quant deep-dive (Session 12, memory `quant_deepdive_session12`) found kurtosis
≈ 25 and a 2026-YTD drawdown of −26% Sharpe, consistent with tail events dominating
the distribution. Yet no report quantifies how the TSMOM book specifically behaved
during the four worst crypto flash-crash events in the backtest window:

| Event | Date | BTC peak-to-trough | Notable feature |
|---|---|---|---|
| COVID crash | 2020-03-12/13 | −50% in 24h | Broad asset liquidation |
| LUNA/UST collapse | 2022-05-09/12 | −37% in 1 week | Contagion to SOL |
| FTX collapse | 2022-11-08/10 | −26% + SOL −68% in 3 days | Correlated cascade |
| Yen carry unwind | 2024-08-05 | −25% intraday | Macro-driven deleveraging |

A **scenario stress test** isolates performance in each of these windows and asks:
(a) Did TSMOM's signal flip bearish before or after the crash onset? (b) What was
the per-event drawdown vs. the equivalent passive long? (c) Do the circuit breakers
and vol-regime overlay trigger in time? This is standard pre-live due diligence in
any systematic fund and is *missing* from this project's current reporting.

### Hypothesis
TSMOM's trend-following nature means it will be caught long at the onset of a
sudden crash (signal is based on 720h trailing return — cannot flip within hours)
but will exit and possibly reverse within 1–3 days as the loss accumulates in the
trailing window. The net scenario loss should be materially smaller than a passive
long, but the first 24–48h will show full long exposure. If the scenario losses
exceed 3× the average monthly drawdown, that is a **calibration finding** for the
circuit breaker thresholds.

### Mechanism
For each scenario, define a `[T_onset − 5d, T_onset + 10d]` window. Run the
standard `run_backtest` over this window (the full backtest data is already cached).
Report: daily signal values, position weights, cumulative P&L, drawdown vs.
passive equal-weight long, date of signal flip if applicable. Layer in the
circuit-breaker and vol-regime overlay (switching them on) to show the overlay's
effect in the actual crash window. This requires no new data infrastructure — only
a scenario-slicing wrapper around the existing backtest engine.

### Files (research only)
- `analysis/research/research_flash_crash.py` — scenario slicer, per-event tables,
  overlay-on vs. overlay-off comparison; writeup `analysis/research_flash_crash.md`.

### Falsification / acceptance bar
- **Data coverage check:** if the OHLCV cache does not have SOL data before
  2021-01-01, the COVID-2020 event is BTC/ETH only — flag and reduce scope.
- **Overlay activation check:** the vol-regime overlay must fire within the first
  48h of each event (otherwise the overlay threshold is mis-calibrated for crypto
  tail events). If it does not fire within 48h, report the calibration gap as a
  finding and suggest a tighter threshold.
- **No cherry-pick:** all four events must be reported; if any individual event
  shows worse performance than passive long for > 5 consecutive days post-onset,
  report it as a finding (not a reason to exclude the event).
- **Output:** a single table with {event, max_drawdown_tsmom, max_drawdown_passive,
  signal_flip_lag_hours, overlay_triggered_Y/N, overlay_triggered_lag_hours}
  suitable for inclusion in a live deployment risk report.

## Sources (this round)
- Maximum Diversification portfolio / Choueifong & Coignard (2008): <https://www.pm-research.com/content/iijpormgmt/34/4/40>
- FTX collapse timeline (Wikipedia / Reuters): <https://en.wikipedia.org/wiki/FTX_(company)>
- LUNA/UST collapse analysis (Chainalysis): <https://www.chainalysis.com/blog/how-terrausd-collapsed/>
- 2024 Yen carry unwind (BIS Quarterly, 2024-Q3): <https://www.bis.org/publ/qtrpdf/r_qt2409.htm>

---

## Study BB — Bootstrap confidence intervals on secondary backtest statistics

### Why (research grounding)
`analysis/significance.py` uses the stationary bootstrap (Politis & Romano 1994)
to produce a confidence interval on the **Sharpe ratio** only. But institutional
risk consumers (LPs, risk officers, the operator themselves) base deployment
decisions on a broader statistics set:

| Statistic | Current status |
|---|---|
| Sharpe ratio | ✅ bootstrap CI in significance.py |
| Max drawdown | ❌ point estimate only |
| Calmar ratio (CAGR / max-DD) | ❌ point estimate only |
| Monthly win-rate (% months > 0) | ❌ point estimate only |
| Skewness, excess kurtosis | ❌ reported but no CI |

Max drawdown and Calmar in particular have *wider* bootstrap CIs than Sharpe —
they are driven by tail samples, and the CI reflects genuine uncertainty about
whether the observed max-DD is the "true" max-DD or a lucky/unlucky realisation.
Opdyke (2007) formalises this for Sharpe; the stationary bootstrap generalises
naturally to any functional of the return path.

This study extends `significance.py` with a unified bootstrap report on all five
statistics. It has no alpha hypothesis — it is a **reporting and calibration** study
that sets more realistic expectations for live deployment and correctly scopes the
uncertainty in the backtest results.

### Mechanism
In `analysis/significance.py`, add `backtest_stats_ci(returns, B=10_000, block_len=None)`:
run the stationary bootstrap over the return series (same block-length selection
as `sharpe_ci`); for each bootstrap resample compute {Sharpe, max-DD, Calmar,
monthly-win-rate, skewness, excess-kurtosis}; return the 5th and 95th percentile
of each statistic across the B resamples. Report the 90% CI for all six statistics
in a single table.

Separately, test whether each statistic is significantly different from the
IID-returns null (i.e., does the point estimate fall outside the IID-bootstrap CI?
— if the max-DD CI under IID overlaps with the realised max-DD, the observed
drawdown is consistent with luck, not structural edge, and the CI on the Calmar is
correspondingly wide).

### Files (research only)
- Extend `analysis/significance.py` (research-mode addition; not a production
  change until validated) and a script `analysis/research/research_stats_ci.py`
  that runs the full CI report on the deployed TSMOM backtest; writeup
  `analysis/research_stats_ci.md`.

### Falsification / acceptance bar
- **IID recovery test:** generate 10,000 IID N(μ,σ) return series with the same
  mean and variance as the backtest; verify the CI function's coverage is ≈90%
  for all statistics. If coverage fails for any statistic (< 85% or > 95%),
  the bootstrap is misconfigured for that statistic — fix before reporting.
- **Sharpe CI must match existing:** the `backtest_stats_ci` Sharpe CI must be
  numerically consistent (within 5%) with the existing `sharpe_ci` from
  `significance.py`; if not, a bug is present.
- **Deliverable:** a formatted table with point estimates and 90% CI for all six
  statistics suitable for inclusion in a live deployment risk report. If the
  max-DD 90% CI lower bound is worse than −50%, flag explicitly as a live risk
  concern.

---

## Study CC — Urgency-weighted maker/taker switching policy

### Why (research grounding)
The maker-first path switches to taker after a fixed time-out (`post_only_timeout_s`
in `execution/broker.py`). This is a pure *time* threshold — it ignores the economic
cost of staying in maker mode when urgency is high. The standard framework
(Almgren & Chriss 2001, Avellaneda & Stoikov 2008) shows the optimal split between
a passive limit order and an aggressive market order depends on:

1. **Signal decay rate** — how fast does the expected edge erode if execution is
   delayed? (Study P monitors this at the strategy level; here we need it at the
   order level.)
2. **Market impact** — the taker cost vs. the value of speed.
3. **Fill probability** — a function of queue depth and micro-price (Study W).

The current time-out is the degenerate case where only (2) matters and (1)/(3)
are ignored. A richer policy: compute an **urgency score** at each re-quote step
= `|signal_strength| × realized_vol × time_since_submit / spread_bps`. When the
score exceeds a threshold, switch to taker. This keeps maker mode when the signal
is weak or spread is wide (taker expensive + low edge) and switches early when the
signal is strong, vol is high, and time is running (high edge + cheap to delay
costs more).

This synthesises infrastructure from Studies W (micro-price, fill probability),
Q (IS decomposition, spread cost), and X (VPIN), but is an independent
**execution decision** study — it optimises the switching rule, not the underlying
signal.

### Hypothesis
An urgency-score-based switching rule reduces average execution cost (IS per order)
by ≥2 bps vs. the fixed timeout, particularly for high-signal-strength orders,
without meaningfully reducing maker fill rate on low-urgency orders. **Prior:**
at daily rebalance frequency the signal is slow; urgency-score gains are expected
to be small (< 2 bps) — refutation is plausible. The study validates or
rules out this class of adaptive execution policy.

### Mechanism
Define `urgency_score[t] = |w_target − w_current| / spread_bps × realized_vol × t_elapsed_s`.
This is dimensionless (deviation to fill × cost of delaying per unit vol × time).
Set threshold `U* = 1.0` (calibrated so that at median signal strength, median vol,
and median spread, the timeout occurs at ~ the current hard timeout). Sweep
`U* ∈ {0.5, 1.0, 2.0, 3.0}`.

Replay the `executions` log with both policies; compute per-order IS under the
urgency-score rule vs. the time-only rule. If the urgency-score rule would have
triggered taker earlier for N% of orders (those with high signal × vol), report
the expected IS saving for those orders using the arrival-mid benchmark.

### Files (research only)
- `analysis/research/research_urgency_exec.py` — urgency score replay on the
  executions SQLite, IS comparison, sweep over `U*`; writeup
  `analysis/research_urgency_exec.md`.

### Falsification / acceptance bar
- **Urgency score must be computable at order time** — all inputs (`|w_target−w_current|`,
  `spread_bps`, `realized_vol`, `t_elapsed_s`) are available in the live execution
  path; verify none require future data.
- **IS improvement ≥ 2 bps** on the population of orders where the policy fires
  differently from the time-only rule. If < 2 bps, the gain is indistinguishable
  from spread noise at current order sizes.
- **Maker fill-rate neutral on low-urgency orders:** for orders where urgency score
  < threshold for the full timeout duration, the maker fill rate must not decrease
  (i.e., the urgency policy must not accidentally accelerate taker on low-signal
  orders vs. the baseline).
- **Adopt** only if (a) IS improvement ≥ 2 bps confirmed, (b) net Sharpe
  improvement ≥ 0.03 in backtest simulation of the new policy, (c) implementation
  adds only a single additional computation per re-quote step.

## Sources (this round)
- Bootstrap CIs for performance statistics / Opdyke (2007): <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=985264>
- Optimal execution and limit/market order split / Avellaneda & Stoikov (2008): <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1107135>
- Almgren & Chriss (2001) optimal execution: <https://www.math.nyu.edu/faculty/chriss/optliq_f.pdf>

---

## Study DD — TSMOM signal IC decay profile across prediction horizons

### Why (research grounding)
The TSMOM signal is evaluated at a **daily rebalance** frequency, implying the
edge is expected to persist for approximately 24h. But the signal's information
coefficient (IC = Spearman rank correlation of `signal[t]` with
`return[t+h]`) at different prediction horizons `h ∈ {1h, 4h, 8h, 24h, 48h, 7d}`
has never been profiled. Two important unknowns follow from this gap:

1. **Rebalance timing:** if peak IC is at h=4h (decays by h=24h), the daily
   rebalance is executing too slowly and an intra-day rebalance would capture more
   edge. Conversely, if IC peaks at h=48h, the strategy could rebalance every-other-
   day and save cost.
2. **Signal freshness vs. transaction cost trade-off:** Study Q's TCA framework
   measures the cost of each rebalance; the IC profile tells us whether each
   rebalance is buying signal decay-time or genuine predictive window.

Academic context: Grinold (1989) "The Fundamental Law of Active Management"
defines IC as the key input to the information ratio. Momentum IC profiles in
equities consistently show an initial IC peak at 1–3 months followed by reversal;
crypto TSMOM at the 720h lookback operates near this window and the decay may
look different from equity momentum. No profile of this specific strategy's IC
at sub-24h horizons exists in the project research.

### Hypothesis
IC is positive and maximised at h=24h (aligned with the rebalance frequency) for
the 720h lookback. At h=1h the IC is near zero (the signal is not designed for
intraday prediction); at h=7d the IC remains positive but lower (trend still alive
but weaker confirmation). **Prior:** given the strategy's documented edge is robust
at daily timescales, IC > 0 at h=24h is almost certain; the question is whether
intraday horizons also show IC > 0 (which would argue for more frequent rebalancing)
or whether the IC is entirely a daily phenomenon.

### Mechanism
Using the existing OHLCV cache at 1h resolution: for each bar `t`, compute
`signal_720h[t]` (the deployed signal); compute forward log-return at each
horizon `h ∈ {1, 4, 8, 12, 24, 48, 72, 168}` hours; compute Spearman IC(h) over
the full sample and separately per asset. Bootstrap the IC(h) curve (1,000
resamples) to get CI bands. Plot IC vs h with 90% CI bands.

Also compute the **IC information ratio** (mean IC / std IC across time) at each
horizon to distinguish persistent from volatile IC.

### Files (research only)
- `analysis/research/research_ic_decay.py` — IC sweep, bootstrap CI bands, IC-IR
  curve; writeup `analysis/research_ic_decay.md`.

### Falsification / acceptance bar
- **IC > 0 at h=24h required:** if the IC at the deployed rebalance horizon is
  not significantly positive (bootstrap 5th percentile > 0), this is a fundamental
  signal validity failure — escalate immediately.
- **IC profile monotonicity check:** report whether IC is monotone decreasing from
  some peak (expected for momentum) or has a secondary peak (unexpected — would
  suggest multiple signal regimes).
- **Rebalance-frequency implication:** if peak IC is at h < 12h, produce a
  supplementary comparison of daily vs. 12h rebalance in simulation; if at h > 48h,
  suggest every-other-day rebalance as a cost-saving investigation.

---

## Study EE — Purged CV embargo period calibration via autocorrelation decay

### Why (research grounding)
The purged cross-validation infrastructure (Study O / CPCV framework) uses an
embargo period between train and test folds to prevent label leakage through
autocorrelated features. The standard recommendation (López de Prado, AFML ch. 7)
is to embargo `h` bars, where `h` is the expected feature autocorrelation length.
The current implementation uses a fixed embargo. But the **optimal embargo length**
is data-dependent: if the TSMOM signal's autocorrelation decays to insignificance
within 5 bars, an embargo of 20 bars wastes data; if it persists for 50 bars,
an embargo of 5 bars still has leakage.

The correct calibration is: (1) compute the autocorrelation function (ACF) of
`signal_720h[t]` per asset; (2) find the first lag `h*` at which the ACF drops
below the Bartlett 95% significance band; (3) use `h* + 1` as the minimum embargo
length. This is a **one-time calibration** that makes all subsequent CV results
statistically valid, but it has never been done systematically for this signal.

The Ljung-Box test (already used in `analysis/significance.py` for the Newey-West
HAC correction) provides the ACF significance test. The serial dependence study
(`quant_serial_dependence.py`) may partially overlap — but this study is
specifically about the *embargo calibration* consequence, not serial dependence
as a standalone finding.

### Hypothesis
The TSMOM signal has significant autocorrelation up to approximately lb/10 bars
(≈ 72h for lb=720h), because the signal changes slowly as each bar's contribution
enters/exits the lookback window. The current fixed embargo period in Study O may
be shorter than this — producing slightly optimistic OOS results in all prior
studies. **Prior:** the effect is expected to be small (1–3% OOS Sharpe
over-estimation) but should be quantified precisely and corrected.

### Mechanism
For each asset: compute the ACF of `signal_720h[t]` up to lag 200h. Overlay the
Bartlett 95% significance band. Find `h* = min{h : |ACF(h)| < 1.96/√T}`. Also
compute the partial ACF to distinguish AR order from MA structure.

Compare: (a) the current embargo period used in Study O; (b) the ACF-calibrated
`h*`; (c) re-run the core PBO analysis (Item 1 / `analysis/significance.py`)
with the calibrated embargo and report whether the PBO estimate changes by >1%.
If the OOS Sharpe estimate changes by >5%, flag all prior OOS results as needing
recalibration.

### Files (research only)
- `analysis/research/research_embargo_calibration.py` — ACF/PACF per asset,
  `h*` computation, re-run of PBO with calibrated embargo; writeup
  `analysis/research_embargo_calibration.md`.

### Falsification / acceptance bar
- **ACF computation check:** use `statsmodels.tsa.stattools.acf` with Bartlett
  method; verify it matches a manual `np.correlate` computation on 100 bars.
- **Embargo impact quantified:** the study must report the delta in OOS Sharpe
  between the old and calibrated embargo — even if the delta is small, state it
  explicitly so all prior studies' results can be interpreted with the correct
  caveat.
- **Adopt the calibrated embargo:** if `h*` is materially different from the
  current fixed value (> ±20%), update the CPCV default embargo in
  `analysis/significance.py` and annotate all prior OOS results with the
  calibration uncertainty. This is an infrastructure fix, not a strategy change.

## Sources (this round)
- Fundamental Law of Active Management / Grinold (1989): <https://www.pm-research.com/content/iijpormgmt/15/3/30>
- Information coefficient and active return prediction: <https://www.cfainstitute.org/insights/articles/fundamental-law-of-active-management>
- Purged and embargo cross-validation / López de Prado (AFML ch. 7): <https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086>
- Bartlett confidence bands for ACF (statsmodels docs): <https://www.statsmodels.org/stable/generated/statsmodels.graphics.tsaplots.plot_acf.html>

---

## Study FF — Monte Carlo forward simulation of live P&L distribution

### Why (research grounding)
All current analysis is *retrospective* — it characterises the historical
distribution but does not project the forward distribution of outcomes for live
deployment. Before committing capital, a systematic live deployment plan requires
answers to: "What is the probability of a 30% drawdown in the next 6 months?",
"What capital buffer is needed to survive the 5th-percentile outcome?", and "What
is the expected time to recover from the estimated max-DD?"

Study BB (bootstrap CI on secondary stats) quantifies *retrospective* uncertainty.
Forward Monte Carlo simulation propagates that uncertainty *forward* using the
estimated return distribution as the generating process. The standard approach
(used by hedge funds and allocators) is to:
1. Fit a distribution to the backtest daily returns (potentially non-Gaussian,
   capturing the kurtosis-25 fat tails from Session 12).
2. Simulate N=10,000 paths over the target deployment horizon.
3. Compute the distribution of outcomes: final P&L, max-DD, Calmar, time-to-
   recovery.

This study provides the **go/no-go risk envelope** for live deployment: the
5th-percentile path defines the worst-likely-case scenario the operator must
be able to withstand. References: López de Prado (AFML ch. 14 on synthetic data);
risk capital adequacy models (Basel III VaR methodology).

### Hypothesis
At the fitted return distribution (Sharpe ≈ 1.35, kurtosis ≈ 25), a 30%
drawdown within 6 months of live deployment has a non-negligible probability (
>15%) under the fat-tailed distribution but a much lower probability (<5%) under
the Gaussian approximation. The study will quantify this gap and inform the
minimum capital reserve. **Prior:** the fat tails found in Session 12 make the
Gaussian forward simulation dangerously optimistic; the true 5th-percentile path
is expected to be significantly worse than the Gaussian equivalent.

### Mechanism
Fit a Student-t distribution to the backtest daily log-returns (parameters: `ν`
degrees of freedom, `μ`, `σ` estimated via MLE). As a robustness check, also fit
a skew-normal (capturing negative skewness) and a Gaussian mixture model (two
components for calm vs. crisis regimes). For each distribution:
- Simulate 10,000 daily return paths over {63, 126, 252} trading days (3/6/12
  months).
- Compute per-path: final CAGR, max-DD, Calmar ratio, number of daily losses > 5%.
- Report the 5th, 25th, 50th, 75th, 95th percentile of each statistic.

Include a "capital adequacy" calculation: the minimum capital multiple needed so
that the 5th-percentile max-DD does not exceed 20% of AUM (a typical LP
tolerance).

### Files (research only)
- `analysis/research/research_mc_simulation.py` — distribution fitting,
  10k-path simulation, quantile tables, capital adequacy chart; writeup
  `analysis/research_mc_simulation.md`.

### Falsification / acceptance bar
- **Distribution fit check:** the fitted Student-t (or chosen distribution) must
  pass a Kolmogorov-Smirnov test against the empirical backtest returns at p > 0.05;
  if it fails, use the best-fitting distribution from the candidate set.
- **Fat-tail gap quantified:** explicitly state the 6-month max-DD at the 5th
  percentile under (a) fitted distribution and (b) Gaussian approximation. If the
  gap is < 5 percentage points, the fat-tails finding from Session 12 does not
  materially impact forward planning — note this.
- **Deliverable:** a one-page risk report table with the three horizon × five
  quantile grid for {CAGR, max-DD, Calmar} and the capital adequacy
  recommendation, suitable for a live deployment risk appendix.

---

## Study GG — Regime-conditional IC analysis (does signal quality degrade in high-vol regimes?)

### Why (research grounding)
The vol-regime overlay (off by default, `risk/manager.py`) reduces gross exposure
when realised vol exceeds a threshold. This is a *risk* control — it reduces
position size in high-vol regimes. But the risk and signal-quality justifications
are separate questions: *is the TSMOM signal's predictive power (IC) lower in
high-vol regimes, independently of the vol level?* If IC degrades in high-vol
regimes, the overlay is doubly justified (both risk-reducing *and* quality-
preserving). If IC is regime-agnostic (constant across vol regimes), the overlay
is purely a risk control and should be calibrated only on risk considerations.

This distinction matters for three reasons:
1. **Overlay calibration:** if IC degrades in high-vol, the threshold for
   activating the overlay should be *lower* (activate earlier) than a pure-risk
   calibration implies.
2. **Alpha decay monitoring (Study P):** Study P monitors for regime-level alpha
   decay. If IC is known to be conditionally lower in high-vol regimes, Study P
   should condition on vol when declaring an alpha-decay event.
3. **Live deployment confidence:** if IC is consistently positive across all vol
   regimes, the strategy has higher deployment robustness; if IC is near-zero or
   negative in high-vol regimes, the live P&L will be volatile with genuine
   uncertain-sign periods.

References: Asness, Moskowitz & Pedersen (2013) "Value and Momentum Everywhere"
(regime-conditional momentum analysis); Harvey, Liu & Zhu (2019) "…and the
Cross-Section of Expected Returns" (regime conditioning and signal validity).

### Hypothesis
IC is lower in high-vol regimes but remains significantly positive. The vol-regime
overlay's sizing reduction is therefore justified on both risk and signal-quality
grounds, and the threshold should be set to activate when IC is predicted to fall
below a minimum IC threshold (rather than at an arbitrary vol percentile).
**Prior:** momentum strategies are known to perform worse in high-vol/crash regimes
(momentum crashes, Daniel & Moskowitz 2016) — the question is whether this is true
for a short-lookback TSMOM on crypto, where high-vol periods can actually be
persistent trends (bull runs also have high vol).

### Mechanism
Define four vol-regime quartiles using the trailing 30-day rolling realised vol
(computed from 1h returns). For each quartile, compute: (a) mean IC, (b) IC-IR,
(c) hit rate (% bars where signal and return have the same sign), (d) mean return
conditioned on each signal direction (+/−). Report per asset and for the book.

Significance test: for each quartile pair (low vs. high), test whether the IC
difference is significant using a Newey-West t-test on the `signal × return`
product series. If no quartile shows significantly different IC, the overlay is
purely a risk control.

Bonus: test whether the *change* in vol (vol momentum: is vol rising or falling?)
is a better conditioning variable than the vol level (relevant for Study N's
GARCH forecast).

### Files (research only)
- `analysis/research/research_regime_ic.py` — vol-quartile IC table, Newey-West
  tests, hit-rate analysis, vol-change conditioning check; writeup
  `analysis/research_regime_ic.md`.

### Falsification / acceptance bar
- **Quartile conditioning check:** verify the vol quartile breakpoints produce
  approximately equal bar counts (each quartile ≈ 25% of bars); if not, the
  bucketing is too coarse for the stat tests.
- **IC positive in all quartiles required for baseline:** if IC ≤ 0 in the lowest-
  vol quartile, the signal is not viable in calm markets — escalate as a major
  finding regardless of high-vol behaviour.
- **Regime-conditional significance standard:** the IC difference between extreme
  quartiles must be significant at p < 0.10 (Newey-West) to conclude regime
  dependence. Otherwise report as regime-agnostic.
- **Actionable calibration output:** if regime dependence is confirmed, produce
  a recommended vol threshold (expressed as a vol percentile) above which IC drops
  below a minimum IC floor of 0.03, to serve as the vol-regime overlay's
  data-driven calibration point.

## Sources (this round)
- Monte Carlo risk simulation / López de Prado (AFML ch. 14): <https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086>
- Momentum crashes / Daniel & Moskowitz (2016, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X16300824>
- Value and momentum everywhere / Asness, Moskowitz & Pedersen (2013, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12021>

---

## Study HH — Vol-target sensitivity sweep (target_vol 10%–30%)

### Why (research grounding)
The strategy's vol-target (`target_vol = 0.20`, i.e. 20% annualised) is
hardcoded in `strategy/tsmom.py`. The *theory* of vol-targeting predicts that the
**Sharpe ratio should be invariant to the vol-target level**: a higher target only
scales up both return and vol proportionally. If this invariance holds empirically,
any target from 10%–30% is equivalent on a risk-adjusted basis, and the choice
matters only for absolute P&L and drawdown level — not for Sharpe. If it does
*not* hold (e.g., Sharpe is lower at 30% because the higher leverage amplifies
transaction costs or margin-related friction), the optimal target is a calibration
parameter, not a free dial.

This is not in any existing research script. It is a direct production-config
calibration study — its output is a concrete recommendation for the `target_vol`
setting and a quantification of how much Sharpe degrades (or improves) with
leverage.

References: Moreira & Muir (2017) "Volatility-Managed Portfolios" (JF) — the
foundational paper on managed-vol strategies, which shows vol-targeting lifts
Sharpe for momentum portfolios; Hurst et al. (2017) on the role of leverage in
trend following.

### Hypothesis
Sharpe is approximately invariant to `target_vol` in the 10%–25% range (the
theory holds) but degrades at 30% because the leverage-adjusted position size
exceeds the exchange's effective liquidity in thin periods, amplifying impact
cost. **Prior:** the impact cost at current AUM levels should be small relative
to the Sharpe lift from vol-targeting; degradation at 30% may not be visible
at backtest scale (where impact is approximated by a fixed fee) but would be
real in live trading.

### Mechanism
Sweep `target_vol ∈ {0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30}`.
For each level, run `run_portfolio_backtest` with the vol-target parameter
replaced. Report: Sharpe, CAGR, max-DD, Calmar, mean daily gross leverage,
peak gross leverage (99th percentile), and estimated daily impact cost (using
AC model from Study R at each leverage level). Bootstrap CI on Sharpe to confirm
whether any observed difference is statistically significant or sampling noise.

### Files (research only)
- `analysis/research/research_vol_target_sweep.py` — parameter sweep with
  bootstrap CIs on Sharpe; writeup `analysis/research_vol_target_sweep.md`.

### Falsification / acceptance bar
- **Sharpe invariance null:** test whether the observed Sharpe values across the
  sweep are consistent with the null of Sharpe invariance (i.e., the variance
  across target levels is within the bootstrap CI of any single level). If
  invariance holds, report the finding as *positive* (the strategy is robust to
  the vol-target setting) and recommend the current 20% as a reasonable default
  with no compelling reason to change.
- **Leverage sanity:** peak gross leverage must not exceed 5× at any vol target
  in the sweep (a hard physical constraint given Bybit's max leverage); if it
  does, cap the sweep at the level where peak leverage = 5×.
- **Impact cost estimate included:** the impact cost at each target level must be
  estimated (even roughly) and the impact-adjusted Sharpe reported alongside the
  raw Sharpe. If the impact adjustment changes the optimal target, that is the
  primary finding.
- **Production recommendation:** the study must conclude with a specific
  recommendation (keep 20%, or change to X%) with a stated confidence.

---

## Study II — Post-drawdown return analysis (persistence vs. mean-reversion)

### Why (research grounding)
The drawdown de-risk overlay (off by default, `risk/manager.py`) reduces gross
exposure after the portfolio has entered a drawdown. The implicit assumption is
that drawdowns are *persistent*: the strategy has entered a bad regime, and
reducing size avoids further losses. But the opposite case — **mean-reversion of
the drawdown** — is plausible for momentum strategies: after a momentum strategy
enters a drawdown, the trend may have reversed and the strategy (which would
then flip its signal) is positioned to profit. If post-drawdown returns are
positive on average, the de-risk overlay *imposes a cost* by reducing size
at exactly the wrong time.

Daniel & Moskowitz (2016) document "momentum crashes" for equity momentum — the
strategy goes into deep drawdown during sharp trend reversals, and post-crash
returns can be either negative (persistent crash) or positive (recovery). For
crypto TSMOM with a 720h lookback, the signal lag means the crash phase is
likely shorter (720h = 30 days; signal may flip within 2–3 days of a sharp move)
than for longer-lookback equity momentum.

This study provides the *empirical* calibration for the drawdown de-risk overlay:
is it a cost-saving feature or an alpha-destroying one?

### Hypothesis
Post-drawdown returns (the 1d, 3d, 7d window after the portfolio crosses −5% /
−10% drawdown from peak) are **not significantly different from unconditional
returns** — the drawdown carries no predictive information for the next return,
consistent with the strategy having already priced in the regime change in its
signal. If so, the de-risk overlay is neither helpful nor harmful as an alpha
decision — but is justified purely as a *risk* control to limit worst-case loss.
**Prior:** for short-lookback crypto TSMOM, drawdowns are expected to be followed
by recovery as the signal adapts; equity momentum crash persistence may not apply.

### Mechanism
Define drawdown events: bars where the portfolio drawdown from its prior peak
exceeds `−d` for `d ∈ {3%, 5%, 10%, 15%}`. For each event, measure the
subsequent cumulative return over `{1d, 3d, 7d, 14d}` windows. Compare the
distribution of these post-event returns to the unconditional distribution using a
Wilcoxon signed-rank test (non-parametric, appropriate given the fat tails).

Also: split events by whether the TSMOM signal was still in the same direction as
the pre-drawdown signal vs. had already flipped. If post-event returns are better
when the signal has flipped (the strategy adapted), this confirms the signal's
mean-reversion capability and argues against the de-risk overlay.

### Files (research only)
- `analysis/research/research_post_dd.py` — event study (drawdown events ×
  forward return windows), Wilcoxon tests, signal-flip conditioning; writeup
  `analysis/research_post_dd.md`.

### Falsification / acceptance bar
- **Event count:** each `(d, window)` cell must have ≥ 30 events for the Wilcoxon
  test to have adequate power; if not, pool depths or reduce the window count.
- **Significance standard:** p < 0.10 Wilcoxon for any `(d, window)` pair to claim
  post-drawdown return is significantly different from unconditional.
- **Production implication:** if no significant persistence or mean-reversion is
  found, conclude the overlay is a *neutral* alpha decision and the current "off
  by default" setting is appropriate — it should only be enabled for risk-management
  reasons (capping max-DD), not for alpha reasons.
- **If persistence is found (p < 0.10 negative post-event returns):** this provides
  the empirical justification to enable the drawdown de-risk overlay by default,
  with the threshold parameter calibrated to the significant `d` level.

## Sources (this round)
- Volatility-managed portfolios / Moreira & Muir (2017, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12513>
- Momentum crashes / Daniel & Moskowitz (2016, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X16300824>
- Trend following and leverage / Hurst, Ooi & Pedersen (2017): <https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing>

---

## Study JJ — P&L concentration analysis (top-N return days)

### Why (research grounding)
A strategy whose Sharpe ratio is driven by a small number of large-return days is
**fragile in live deployment**: missing or mistiming those days — due to a circuit
breaker trigger, a data outage, or a broker API error — would devastate the
realised P&L. Conversely, a strategy whose P&L is uniformly distributed across
all trading days is more operationally robust.

The kurtosis-25 finding from Session 12 implies the top 1–5% of return days
likely contribute disproportionately to the total Sharpe. Quantifying *how
disproportionate* this is — the "top-N day contribution" curve — is the standard
practitioner tool for assessing operational robustness. No such analysis exists
for this project.

Lorenz (1905) concentration analysis applied to P&L: if the P&L Lorenz curve
is far from the diagonal, the strategy has high concentration. The Gini coefficient
of the absolute daily returns measures this in a single number. For context:
a Gini of 0.0 = perfectly uniform daily returns; a Gini of 1.0 = all P&L from
one day.

### Hypothesis
The top 5% of days (≈ 36 days in a 2-year backtest) account for ≥ 50% of the
total P&L, consistent with the kurtosis-25 fat-tailed distribution. This means
a live system that is unavailable for even 5 days per year faces significant
P&L shortfall risk. **Prior:** crypto trend-following strategies are well-known
for having concentrated P&L — the study is expected to confirm this and produce
a concrete missing-days impact estimate.

### Mechanism
Using the backtest daily return series: (1) sort returns by absolute magnitude;
(2) compute the cumulative contribution of the top N returns (N = 1, 5, 10, 20,
50, 100) to the total P&L; (3) compute the Gini coefficient; (4) separately
compute the contribution to Sharpe (i.e., if the top-N days are removed, what
is the Sharpe of the remaining days?). Repeat for the live P&L data if available.

Secondary analysis: are the top-N days systematically associated with high-VaR
regimes (when the vol-regime overlay would have reduced exposure)? If so, the
overlay is actively reducing exposure on the best days — a finding that would
argue against the overlay.

### Files (research only)
- `analysis/research/research_pnl_concentration.py` — Lorenz curve, Gini, top-N
  contribution table, overlay-interaction check; writeup
  `analysis/research_pnl_concentration.md`.

### Falsification / acceptance bar
- **Not a strategy test — no falsification condition.** This is a risk-reporting
  study; the output is a factual characterisation of P&L concentration. The study
  cannot be "refuted" but can be **inconclusive** if the backtest period is too
  short (< 500 trading days) to estimate the Gini coefficient reliably — flag if so.
- **Overlay interaction check required:** the report must explicitly state whether
  the top-N days would have had vol-regime or drawdown-de-risk overlay active,
  and estimate the P&L impact if the overlay had fired on those days.
- **Operational implication:** the report must state the expected annual P&L
  shortfall if the system is unavailable for the median top-N-day frequency (e.g.,
  "missing 5 random days per year has an expected P&L cost of $X at $100k AUM").

---

## Study KK — CUSUM online change-point detection for live regime shifts

### Why (research grounding)
Study P (live alpha-decay monitor) uses a rolling-window comparison of live vs.
historical Sharpe. This is a *batch* test: it waits for a full window of data
before issuing an alarm. The **CUSUM (Cumulative Sum) test** (Page 1954) is the
*sequential* alternative — it accumulates evidence of a distributional change
bar-by-bar and issues an alarm as soon as the cumulative deviation from the
in-control distribution exceeds a threshold. For live monitoring, CUSUM has:
(a) lower average detection delay than fixed-window tests at the same false-alarm
rate; (b) a clear stopping rule (reset the cumulative sum after an alarm is
issued and a regime change is confirmed).

The Page-Hinkley test (a one-sided CUSUM variant) is particularly suited for
monitoring whether the live signal's mean return has shifted downward (i.e., the
strategy is in a drawdown regime). It has been applied to algorithmic trading
monitoring in the market microstructure literature (Spokoiny 2009) and is standard
in statistical process control.

Combined with Study P's batch-window monitor, CUSUM provides an *early warning*
signal before the batch window accumulates enough data for significance, allowing
the operator to investigate sooner.

### Hypothesis
A one-sided Page-Hinkley CUSUM applied to the daily log-return of the TSMOM
book would have issued an alarm during the 2026-YTD drawdown period earlier than
the batch-window monitor in Study P, with fewer false alarms than a simple
rolling-mean-crossing rule. **Prior:** CUSUM has lower detection delay at the
cost of slightly more false alarms; the calibration of the detection threshold
is the key parameter.

### Mechanism
Define the in-control distribution as the historical mean daily log-return `μ₀`
(from the full backtest). At each live bar `t`, update:
`M_t = max(0, M_{t-1} + (r_t − μ₀ − δ/2))` where `δ` is the minimum drift
to detect (e.g., `δ = −0.003` for a daily mean shift of −0.3%). Alarm when
`M_t > h` (threshold). Calibrate `h` to achieve the desired average run length
(ARL) of false alarms, e.g. ARL = 500 days (less than one false alarm per 2 years).

Back-test the CUSUM alarm on the historical return series: compare
(a) alarm date for the 2026-YTD drawdown, (b) alarm date under Study P's
rolling-window test, (c) false alarms in the non-drawdown period.

Also compare two-sided CUSUM (detects both upward and downward mean shifts) for
a more general regime-change detector.

### Files (research only)
- `analysis/research/research_cusum.py` — CUSUM/Page-Hinkley implementation
  (pure numpy), ARL calibration via simulation, historical alarm backtest,
  comparison vs. Study P rolling-window; writeup `analysis/research_cusum.md`.

### Falsification / acceptance bar
- **ARL validation:** simulate the CUSUM on 10,000 i.i.d. return paths with the
  in-control distribution; verify the empirical ARL matches the target ARL within
  ±20%. If not, the threshold calibration is wrong — fix before historical backtest.
- **Earlier detection required:** the CUSUM alarm in the 2026-YTD drawdown period
  must fire ≥ 5 days before the Study P rolling-window alarm, OR fire with fewer
  cumulative false alarms in the prior in-control period. If neither condition
  holds, CUSUM adds no value over Study P's approach — refute as redundant.
- **Production path:** the Page-Hinkley update is O(1) per bar; it can run as a
  single Python line in the live daemon's monitoring loop with no state beyond
  `M_t`. If the implementation requires more, flag over-engineering.
- **Adopt** as a companion to Study P: if CUSUM provides earlier detection, add
  it to `live/health.py` as a secondary alarm (informational, not circuit-breaker)
  alongside the rolling-window monitor.

## Sources (this round)
- CUSUM / Page-Hinkley original paper (Page 1954): <https://www.jstor.org/stable/2333009>
- P&L Lorenz / Gini concentration (practitioner): <https://en.wikipedia.org/wiki/Gini_coefficient>
- Sequential change detection for trading / Spokoiny (2009): <https://www.jstor.org/stable/20441473>

---

## Study LL — Signal EMA smoothing to reduce flip-flopping and unnecessary turnover

### Why (research grounding)
The TSMOM signal is a multi-scale sign blend (a weighted average of
`sign(trailing_return_lb)` across lookbacks). When the signal is near zero —
e.g., the 720h return is a small positive — it flips sign with a single adverse
bar, triggering a full position reversal and paying the round-trip cost twice
(once to exit, once to re-enter). The MVO+turnover win from PR #30 showed that
**turnover reduction is the primary lever for net Sharpe improvement** in this
strategy; the turnover penalty in MVO addressed cross-asset churn. Signal EMA
smoothing addresses a different source of churn: *temporal flip-flopping* of
a single asset's signal near the boundary.

A **simple EMA filter** on the daily signal value — `s_ema[t] = λ·s[t] + (1−λ)·s_ema[t-1]`
— produces a signal that is slower to flip but carries more inertia in a trend.
This is the "momentum in momentum" concept: if yesterday's signal was +1 and
today's raw signal is −0.1 (near-flip), the EMA still yields a positive smoothed
signal, avoiding an expensive position reversal. The trade-off is signal lag:
the EMA introduces delay in detecting genuine trend reversals.

The no-trade band study (R14) was refuted as "no robust improvement" — but it used
a *position* dead zone. Signal EMA is a different mechanism (temporal smoothing of
the signal, not a position-level threshold), so the prior refutation does not apply.

### Hypothesis
An EMA filter with `λ ∈ {0.5, 0.7, 0.8, 0.9}` (half-life of 1, 2, 3, and 6
days respectively) reduces annualised turnover by 10–30% while sacrificing
< 0.05 Sharpe, yielding a net Sharpe improvement of 0.02–0.10 after accounting
for transaction cost savings. **Prior:** the impact is expected to be small at
the daily rebalance frequency (one flip per day is not catastrophic), but the
direction (turnover ↓, net Sharpe ↑) should be unambiguous.

### Mechanism
Apply the EMA filter to the portfolio signal (the weighted-average signal across
lookbacks, *before* the vol-targeting step). Use `position_direction = sign(s_ema[t])`
(still binary, just smoother). Sweep λ and compare: gross Sharpe, net Sharpe
(with cost model from backtest), annualised turnover, max-DD.

Important: the EMA must be computed purely on **in-sample** signal history — no
look-ahead. The filtered signal at bar `t` uses only `s[t], s[t-1], ...`.

### Files (research only)
- `analysis/research/research_signal_ema.py` — λ sweep, turnover vs. net Sharpe
  table, position-flip analysis; writeup `analysis/research_signal_ema.md`.

### Falsification / acceptance bar
- **Turnover improvement required:** annualised turnover must decrease by ≥10%
  for at least two λ values in the sweep; if not, the signal is already
  smooth enough and EMA adds only lag.
- **Net Sharpe ≥ baseline:** net-Sharpe (post-cost) with EMA must exceed the
  baseline net-Sharpe; if not, the lag damage exceeds the cost saving — refute.
- **No look-ahead in EMA:** the EMA recursion must be verified to use only data
  available at each bar; add a test that reverses the time series and shows the
  EMA output changes (confirming causal ordering).
- **Adopt** only if net-Sharpe improvement ≥ 0.03 at the selected λ, confirmed
  under purged OOS on the last 25% of the backtest period.

---

## Study MM — Funding-adjusted return attribution: momentum P&L vs. carry P&L

### Why (research grounding)
The backtests simulate funding cost as a drag (`funding_bps × |position|` per
8h interval, as a fixed cost). But funding rate *also depends on position
direction*: a long position in a positive-funding market pays funding, while a
short position *receives* funding. TSMOM's signal is a trend signal; it is long
when prices have been rising, which is exactly when funding tends to be positive
(the crowd is long and paying longs to be long). This means TSMOM is
*structurally* long into funding payment headwinds much of the time.

A funding-adjusted return decomposition answers: "Of the gross P&L, how much
comes from the mark-to-market price movement (momentum return) vs. the
accumulated funding payments (carry)?". The funding carry study (memory
`new_data_sources`) was refuted as a *standalone* strategy, but this study is
not asking whether carry is a standalone alpha — it is asking **how much of the
reported TSMOM Sharpe is actually carry** (which would disappear if funding were
neutral or inverted). If 30% of the Sharpe is carry-derived, the strategy has
hidden exposure to funding regime flips.

This is standard practice in managed-futures attribution — decomposing "trend" vs.
"carry" contributions. Koijen et al. (2018, "Carry") formalize this for futures;
the same decomposition applies to crypto perpetual futures.

### Hypothesis
TSMOM's reported Sharpe contains a modest carry component (< 15%) because while
the strategy is often long in positive-funding regimes, the 720h lookback means
it is also short in bearish periods when funding can also be positive (shorts
receiving funding). The carry component is therefore partially self-cancelling
and the *majority* of the Sharpe is momentum. **Prior:** the funding carry study
showed funding is noise as a standalone; as a TSMOM component, it is expected to
be a small positive contributor.

### Mechanism
For each bar `t`: `total_return[t] = mtm_return[t] + carry_return[t]` where
`mtm_return[t] = position[t] × price_change[t]` and `carry_return[t] = position[t] ×
funding_rate[t] × (-1 if long else +1)`. Sum both components over the full
backtest and compute their respective Sharpe ratios. Also compute the Pearson
correlation between `signal[t]` and `funding_rate[t]` to quantify how often
TSMOM is aligned with or against the funding crowd.

Report: total Sharpe, momentum-only Sharpe, carry-only Sharpe, carry-adjusted
Sharpe (assuming zero carry). Repeat per asset (SOL/ETH/BTC) and for the book.

### Files (research only)
- `analysis/research/research_carry_attribution.py` — P&L decomposition,
  per-asset tables, signal-funding correlation; writeup
  `analysis/research_carry_attribution.md`.

### Falsification / acceptance bar
- **Accounting identity:** `sum(total_return) = sum(mtm_return) + sum(carry_return)`
  must hold exactly (not approximately); assert this in code.
- **Carry component bounded:** if carry accounts for > 30% of total Sharpe, this
  is a **major finding** — the strategy has significant hidden carry exposure and
  its performance during funding inversions (e.g. sustained negative BTC funding,
  which occurred during the 2022 bear market) warrants a specific alert.
- **Funding data coverage:** the attribution requires per-8h funding rate data;
  if the Binance Vision funding cache does not cover the full backtest period,
  flag the gap and run on the covered sub-period only.
- **No strategy change implied:** this is a diagnostic study, not a strategy
  modification. The output informs *how to interpret live P&L* (momentum P&L
  vs. carry P&L) and whether a carry-inversion scenario warrants a specific alert
  in the live metrics dashboard.

## Sources (this round)
- Signal smoothing and momentum lag (practitioner): <https://blog.thinknewfound.com/2016/11/risk-managed-momentum/>
- Carry / Koijen, Moskowitz, Pedersen & Vrugt (2018, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X18300807>
- Funding rate and perpetual futures basis (Deribit/BlockScholes): <https://insights.deribit.com/market-research/funding-rates-explained/>

---

## Study NN — Fundamental Law of Active Management validation

### Why (research grounding)
Grinold (1989) formalised the relationship between signal quality and strategy
performance in the **Fundamental Law of Active Management (FLAM)**:
`IR ≈ IC × √(BR)` where:
- `IC` = information coefficient (signal's predictive correlation with forward
  returns — measured in Study DD);
- `BR` = breadth (approximate number of independent bets per year);
- `IR` = information ratio ≈ Sharpe ratio (for zero benchmark).

For the TSMOM book: `BR ≈ 3 assets × 365 daily rebalances = 1,095 bets/year`
(an upper bound; actual independence is lower due to cross-asset correlation).
If Study DD finds `IC = 0.04` at the 24h horizon, the FLAM predicts
`IR ≈ 0.04 × √1095 ≈ 1.32` — remarkably close to the deployed Sharpe of 1.35.
This match (or mismatch) is informative:

- **Match:** confirms the strategy is theoretically near-optimal; the Sharpe
  should be sustainable as long as IC is maintained.
- **Realized > theoretical:** the strategy captures additional non-momentum
  alpha (possibly carry from Study MM, or regime-conditional alpha from
  Study GG) not captured by the simple FLAM.
- **Realized < theoretical:** transaction costs, cross-asset correlation
  (reducing effective breadth), or non-stationarity are eroding below the
  theoretical ceiling — these are the primary places to improve.

Clarke, de Silva & Thorley (2002) extend the FLAM to account for correlations
(`IR = IC × √(BR/(1 + (N−1)ρ))` where ρ is the average pairwise signal
correlation across assets), which will be important for the BTC/ETH/SOL book.

### Hypothesis
The realized Sharpe ≈ FLAM-predicted Sharpe after adjusting for cross-asset
signal correlation (ρ_signal ≈ 0.6 between ETH/SOL signals). The adjusted breadth
`BR_eff = BR / (1 + 2 × 0.6) ≈ 500`, giving a predicted Sharpe closer to
`0.04 × √500 ≈ 0.89` — still positive but below the realized 1.35, suggesting
the carry and other components account for the residual 0.46 Sharpe. **Prior:**
the reconciliation will not be perfect (the FLAM is an approximation for IID
binary signals, not continuous returns with fat tails), but the order-of-magnitude
match would be a useful sanity check.

### Mechanism
Using IC values from Study DD and the realized Sharpe from the full backtest:
1. Compute the basic FLAM prediction: `IR_basic = IC × √BR`.
2. Compute the correlation-adjusted prediction: `IR_adj = IC × √(BR / (1 + (N-1) × ρ_signal))`.
3. Decompose the residual (realized − predicted) into: (a) carry component from
   Study MM, (b) IC variation across vol regimes from Study GG, (c) unexplained.
4. Report the full attribution table.

This study depends on Study DD being completed first; it should be scheduled
after DD's IC estimates are available. Mark it as **dependent on Study DD**.

### Files (research only)
- `analysis/research/research_flam_validation.py` — depends on Study DD output;
  FLAM calculation, correlation adjustment, residual decomposition; writeup
  `analysis/research_flam_validation.md`.

### Falsification / acceptance bar
- **Dependency:** this study requires Study DD's IC estimates. If Study DD is
  not yet run, mark as blocked.
- **Residual < 0.50 Sharpe:** the unexplained residual (after carry and
  regime-conditional components) must be < 0.50 Sharpe units. If larger, the
  FLAM framework is missing a component — investigate.
- **No new model fitting:** the FLAM calculation uses only IC (from Study DD),
  the realized Sharpe (from the backtest), and pairwise signal correlations
  (from the existing data); no new parameters should be estimated.

---

## Study OO — Rebalance cadence optimisation (daily vs. 2-day vs. weekly)

### Why (research grounding)
The live daemon rebalances daily (once per UTC day) — a design choice, not an
optimised parameter. Reducing rebalance frequency directly reduces transaction
cost: at a round-trip of ~10.5 bps and 365 rebalances per year, the total cost
burden is ~38 bps/year per position. Halving the frequency saves ~19 bps/year.
The question is whether the signal IC decays enough in 48h–168h to make the
gross Sharpe loss worse than the cost saving.

Study DD's IC decay profile provides the empirical input: if IC at 48h is 80%
of IC at 24h, a 2-day cadence loses 20% of IC but saves 50% of transaction cost
— likely a net win. If IC halves by 48h, the cadence reduction is harmful.

This study does not require Study DD to be completed first (it can run
simultaneously and simply notes the IC interpretation once available), but the
IC decay profile is the key prior for interpreting the result.

Hurst, Ooi & Pedersen (2017) document that trend following returns are robust
across rebalance frequencies from daily to monthly for long-lookback signals;
for short-lookback signals (720h = 30 days), daily rebalancing may be more
important.

### Hypothesis
A 2-day (48h) cadence achieves ≥95% of the gross Sharpe of daily rebalancing
while cutting transaction costs by ≥40%, yielding a higher net Sharpe. A weekly
cadence (7 days) cuts costs further but reduces gross Sharpe enough to make
the net effect ambiguous. **Prior:** at a 720h lookback, the signal should be
stable enough for 48h cadence; 7-day cadence may miss short-term trend extensions
that contribute to the IC at the 24–72h horizon.

### Mechanism
In the backtest, modify the rebalance frequency parameter: instead of rebalancing
every bar, only update positions every N bars `N ∈ {1, 2, 3, 5, 7, 14}` days
(holding the previous position on non-rebalance days). Compute gross Sharpe,
net Sharpe (applying cost per rebalance), and annualised turnover for each N.
Also compute the annualised transaction cost as a fraction of gross return (the
"cost drag") to show how the Sharpe net of costs changes with N.

Bonus: test whether the IC at each cadence (signal computed fresh every N days
vs. daily signal averaged over N days) differs from Study DD's per-day IC.

### Files (research only)
- `analysis/research/research_rebalance_cadence.py` — cadence sweep on the
  existing backtest engine, net Sharpe vs. cost drag table; writeup
  `analysis/research_rebalance_cadence.md`.

### Falsification / acceptance bar
- **Net Sharpe comparison is the primary metric:** gross Sharpe is secondary;
  the study is specifically about net (post-cost) performance.
- **Cost model explicit:** the per-rebalance cost must be stated clearly (round-
  trip fee + estimated slippage) and sensitivity of the result to this assumption
  reported (what cost assumption would flip the 2-day vs. daily comparison?).
- **Adopt** (change production cadence): only if the 2-day (or longer) cadence
  achieves net-Sharpe ≥ daily net-Sharpe + 0.05 under purged OOS, AND the
  maximum drawdown does not increase by more than 5 percentage points. The
  improvement must be consistent across all three assets.
- **Do NOT adopt weekly or longer** unless the IC decay from Study DD confirms
  IC remains > 0.03 at the 7-day horizon.

## Sources (this round)
- Clarke, de Silva & Thorley (2002) extended FLAM with correlation: <https://www.cfainstitute.org/research/financial-analysts-journal/2002/the-fundamental-law-of-active-portfolio-management>
- Fundamental Law / Grinold (1989): <https://www.pm-research.com/content/iijpormgmt/15/3/30>
- Trend following rebalance frequency / Hurst, Ooi & Pedersen (2017): <https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing>

---

## Study PP — TSMOM signal independence test (cointegration across assets)

### Why (research grounding)
The equal-weight TSMOM portfolio derives diversification from three *independent*
momentum signals — one per asset. But if the signals are cointegrated (driven by
a common latent trend, e.g. broad crypto market risk-on/off), the effective
number of independent bets is < 3, the effective breadth in Study NN's FLAM
calculation is overstated, and the diversification claim in the risk reporting
is weakened.

Engle & Granger (1987) and Johansen (1988) provide cointegration tests for
a system of I(1) series. Applying these to the per-asset TSMOM *signals*
(not returns — signals are bounded and may not be I(1), but the signal series
can be tested for common factor structure via principal component analysis or
for Granger causality) addresses the question: "Does BTC's TSMOM signal
Granger-cause ETH's and SOL's signals with a lag, or are they contemporaneously
correlated only?"

The cross-asset spillover study (R2) was refuted: "BTC return does not predict
ETH/SOL returns 1–4h later." This study is different — it tests whether the
TSMOM *signals* (30-day trailing signals) are driven by a common factor, not
whether short-horizon returns spill over.

### Hypothesis
The three TSMOM signals are driven by a single common factor (the broad
crypto trend) at high correlation (ρ_signal > 0.7) but are *not* cointegrated
(they are stationary bounded series, not I(1)). The principal component analysis
would show PC1 explains > 70% of signal variance. This is a structural finding —
it means the portfolio is effectively a leveraged single-factor bet on the crypto
trend direction, not a diversified portfolio. **Prior:** the Session-12 quant
deep-dive found ~0 BTC beta *in returns*, which is reassuring, but the signal
correlation may still be high even if return correlations are moderate.

### Mechanism
1. Extract per-asset daily TSMOM signals for the full backtest period.
2. Compute pairwise Pearson and Spearman correlations between the three signals.
3. Run PCA on the 3×T signal matrix; report the variance explained by PC1, PC2, PC3.
4. Run Granger causality tests (lag = 1, 3, 5 days) between the three signals.
5. Separately, compute pairwise signal correlations *conditional on the BTC signal*
   (partial correlation); if the BTC–ETH/SOL partial correlation drops to near zero
   after conditioning on BTC, the signals share a common BTC factor.

### Files (research only)
- `analysis/research/research_signal_independence.py` — correlation matrix, PCA,
  Granger causality, partial correlation analysis; writeup
  `analysis/research_signal_independence.md`.

### Falsification / acceptance bar
- **High correlation is expected:** ρ_signal > 0.5 between ETH and SOL is
  anticipated and is not a refutation. The study is **refuted as a concern**
  (i.e., diversification is adequate) if PC1 explains < 50% of variance *and*
  no Granger causality is significant at p < 0.05. If PC1 > 70%, the
  effective breadth must be revised in Study NN.
- **Action if common factor confirmed:** if PC1 > 70%, add a recommendation
  to compute an "effective N" for the FLAM (e.g., `N_eff = 1 / sum(pc_weights²)`
  using the portfolio weights in PC space) and report it alongside the standard
  breadth in the deployment risk report.

---

## Study QQ — OHLCV cache data-quality audit (outlier detection)

### Why (research grounding)
The entire backtest, signal computation, and risk modelling rests on the
OHLCV cache. The data pipeline (PRs #149, #152, #188–196) adds format
validation and crash-safety. But it does **not** perform statistical outlier
detection — a bar with a 50% return in one hour, or a bar with zero volume,
passes format checks but is almost certainly a data error (exchange outage,
bad tick aggregation, or a stale price). These "phantom" bars can distort:
(a) the vol estimator (a spurious high-return bar inflates trailing vol),
(b) the signal (a spurious trend direction change triggers an unnecessary
rebalance), and (c) the backtest Sharpe (the backtest "benefits" from
correctly following a phantom signal).

The data pipeline includes quality checks at load time (`csv_loader validate=`
from memory `data_pipeline`). This study complements those checks with
*retrospective* statistical outlier detection on the cached data, using
domain-aware thresholds (e.g., no single 1h bar should have a return > 25%
for BTC/ETH, or > 40% for SOL, outside of known extreme events).

### Hypothesis
There are ≤ 10 outlier bars per asset in the full backtest window, all
attributable to known extreme events (FTX collapse, LUNA crash — covered in
Study AA). If more than 10 unexplained outliers per asset are found, the cache
has data-quality issues that should be flagged and corrected before
running further research.

### Mechanism
For each asset: (a) compute the distribution of 1h absolute log-returns; (b) flag
bars where `|log_return| > mean + 8σ` (8-sigma filter) as statistical outliers;
(c) also flag bars with zero volume, bars where `high < low`, or bars where
`close < low` or `close > high` (structural inconsistencies); (d) cross-reference
outlier dates against the known crash events (Study AA).

Produce a report of: (i) outlier count per asset, (ii) outlier date/time and
return magnitude, (iii) whether the outlier is in a known crash window, (iv)
estimated impact on the trailing-vol estimator if the bar is present vs. excluded.

### Files (research only)
- `analysis/research/research_data_quality.py` — outlier detection, structural
  check, crash-event cross-reference, vol-impact estimate; writeup
  `analysis/research_data_quality.md`.

### Falsification / acceptance bar
- **Not a strategy study — no falsification condition.** The study produces a
  data quality report. The acceptance bar is:
  - If ≤ 10 unexplained outliers per asset: report as **PASS** and recommend no
    data correction; the backtest is not materially affected.
  - If > 10 unexplained outliers: report as **FLAG** — investigate each one
    and, where clearly erroneous, impute the bar (e.g., use the mean of the
    surrounding bars) and re-run the core backtest to check whether any key
    metrics change by > 5%. If they do, the results should be re-reported with
    the cleaned data.
- **Structural check 100% pass rate required:** bars with `high < low` or
  `close > high` are definitively wrong; any such bars must be corrected or
  excluded before any further research on that asset.

## Sources (this round)
- Engle-Granger cointegration test: <https://en.wikipedia.org/wiki/Cointegration>
- Johansen cointegration procedure: <https://en.wikipedia.org/wiki/Johansen_test>
- Data quality in financial backtesting / practitioner: <https://www.pm-research.com/content/iijfandd/33/3/7>

---

## Study RR — Cross-sectional skewness premium within the BTC/ETH/SOL universe

### Why (research grounding)
Study T (time-series skewness gate) tests whether an asset's *own* recent
skewness predicts its *own* next-period return. A complementary **cross-sectional**
question is: at any given rebalance, does the asset with the most negative recent
skewness among {BTC, ETH, SOL} tend to *underperform* the others over the next
24h–7d? If so, dynamically under-weighting the highest-negative-skewness asset
relative to equal-weight could add cross-sectional alpha — a skewness-weighted
tilt on top of the TSMOM signal direction.

This is distinct from Study T in two ways:
1. It is *cross-sectional* (ranking assets by skewness, not using each asset's
   skewness in isolation).
2. It is not a *gate* (it doesn't remove exposure; it tilts weights toward less-
   skewed assets within the existing signal direction).

Harvey & Siddique (2000) provide the theoretical grounding: assets with more
negative co-skewness with the market earn a premium. In a 3-asset portfolio, the
"market" is the equal-weight portfolio itself; the cross-sectional skewness spread
between assets may predict the within-portfolio winner.

### Hypothesis
The asset with the most negative 48h realized skewness among the three assets
underperforms the others by ≥0.5% over the next 24h, on average. **Prior:**
in a 3-asset universe the cross-sectional variation is limited; the effect is
likely to be weak and p > 0.10 after HAC correction. Refutation is the expected
outcome, but the study disambiguates time-series (Study T) from cross-sectional
skewness effects.

### Mechanism
At each rebalance bar, rank the three assets by their 48h realized skewness.
Define: `signal_skew[t] = rank_skewness[t]` (1=most positive, 3=most negative).
Regress `forward_24h_return[t] - equal_weight_mean_return[t]` (excess return
vs. equal-weight) on `signal_skew[t]`, with Newey-West HAC correction (lag=24h).
Significance standard: p < 0.10. If significant, backtest a tilt: weight the
lowest-negative-skew asset 10% higher and highest-negative-skew asset 10% lower
within the TSMOM portfolio.

### Files (research only)
- `analysis/research/research_xsec_skewness.py` — rank-skewness regression,
  cross-sectional IC analysis, tilt backtest; writeup
  `analysis/research_xsec_skewness.md`.

### Falsification / acceptance bar
- **HAC regression not significant:** if the skewness rank slope is not
  significant at p < 0.10, refute as **no cross-sectional skewness premium
  in this 3-asset universe**.
- **Independence from Study T:** partial correlation of the cross-sectional
  skewness rank with each asset's own skewness level (Study T's signal) must be
  < 0.5; if higher, this is just a noisy version of Study T.
- **Tilt backtest only if regression significant:** do not backtest the weight
  tilt unless the regression is significant — avoid selecting on backtest
  performance.

---

## Study SS — Transaction cost activation threshold: minimum edge per rebalance

### Why (research grounding)
The strategy rebalances daily regardless of the signal strength or the estimated
round-trip cost for that particular rebalance. But on days when the signal is
near zero (expected gross return ≈ 0) and the spread is wide (high round-trip
cost), the strategy should not trade: `expected_gross_PnL_per_bar < round_trip_cost`
makes rebalancing value-destroying. This is the economic foundation of the
no-trade band (refuted as "no robust improvement" in R14), but framed differently:
not as a *position dead zone* (R14's approach) but as a *rebalance economic test*.

The key difference from R14: R14 filtered on position-deviation size; this study
filters on the *forward-expected P&L* of executing the rebalance vs. its cost.
The input is: `expected_edge = |signal_strength| × realized_vol × target_vol × notional`
and `round_trip_cost = spread + fee × 2`. If `expected_edge < round_trip_cost`,
skip the rebalance this bar.

References: Grinold & Kahn (Active Portfolio Management, ch. 14) on the condition
for profitable trading in the presence of costs; Almgren & Chriss (2001) on the
optimal execution "reservation price" at which it becomes better to not trade.

### Hypothesis
On ≈ 15–25% of daily rebalance bars, the expected edge per rebalance does not
cover the round-trip cost, and skipping these bars improves net Sharpe by
reducing unnecessary cost. **Prior:** the no-trade band (R14) was refuted as
"no robust improvement" — the mechanism here is different (economic threshold vs.
position dead zone) but the result may be similar. If refuted, the study confirms
that the daily calendar-driven rebalance is already near-optimal and the economic
threshold does not improve it.

### Mechanism
For each daily bar in the backtest, compute:
- `|signal_strength|` = absolute value of the mean signal across lookbacks (0 to 1).
- `expected_vol` = trailing realised vol at that bar.
- `expected_gross_return_bps = |signal_strength| × expected_vol × target_vol × 10_000 / √252`
  (the expected one-bar contribution to the strategy's edge, in bps).
- `round_trip_cost_bps` = 2 × fee_bps + 2 × half_spread_bps (estimated from
  the market or from Study Q's live IS data).

Activation threshold: skip rebalance if `expected_gross_return_bps < round_trip_cost_bps`.
Sweep the threshold multiplier `k ∈ {0.5, 1.0, 1.5, 2.0}` (so `skip if edge < k × cost`).
Compare net Sharpe, gross Sharpe, and turnover for each k.

### Files (research only)
- `analysis/research/research_activation_threshold.py` — edge/cost calculation,
  threshold sweep, net Sharpe comparison, skip-rate analysis; writeup
  `analysis/research_activation_threshold.md`.

### Falsification / acceptance bar
- **No-trade band prior:** this study should explicitly document that R14 (no-
  trade band) was refuted and explain why this is a different test. The
  independence must be stated in the writeup.
- **Net Sharpe improvement required:** net-Sharpe at the selected k must be ≥
  baseline + 0.03. If not, the cost saving from skipped bars is outweighed by
  missing bars with genuine edge — refute.
- **Skip rate bounded:** if the threshold skips > 30% of bars, the strategy is
  effectively running at < 70% of its designed frequency; this may introduce
  unacceptable tracking error vs. a consistent-rule strategy — flag if skip
  rate > 30%.
- **Adopt** only if the improvement is replicated on all three assets individually
  and is robust to the cost assumption (report results for both 8 bps and 13 bps
  round-trip costs).

## Sources (this round)
- Cross-sectional skewness pricing / Harvey & Siddique (2000, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00247>
- Grinold & Kahn active portfolio management trading condition: practitioner reference
- Optimal execution reservation price / Almgren & Chriss (2001): <https://www.math.nyu.edu/faculty/chriss/optliq_f.pdf>

---

## Study TT — Break-even transaction cost sensitivity

### Why (research grounding)
The backtest cost model (`fee_bps=5.5 + slippage_bps=5.0 = 10.5 bps` round-trip)
is an assumption, not a measured value. Study Q (post-trade TCA) will measure
the live IS — but before going live, the operator needs to know:
"If the true cost turns out to be 15 bps or 20 bps (not 10.5 bps), does the
strategy still have positive net Sharpe?"

The **break-even cost** is the round-trip transaction cost at which the net
Sharpe crosses zero. It is the single most important risk parameter for live
deployment: if the break-even cost is 25 bps, the strategy has a large margin
of safety; if it is 12 bps (just above the backtest assumption), the strategy is
fragile to cost over-runs. This study produces this number.

Transaction cost sensitivity is standard pre-live analysis in systematic trading
(AQR, Man AHL all publish cost sensitivity metrics; Koijen et al. 2018 uses it
for carry strategies). The current project has no such analysis.

### Hypothesis
The break-even cost is approximately 20–30 bps round-trip (2–3× the backtest
assumption), giving a safety margin of ~10–20 bps before the strategy turns
Sharpe-negative. **Prior:** at a gross Sharpe of ~1.35 and annualised turnover
of ~365 round-trips per position per year, the gross edge per round-trip is
approximately `(1.35 × 20%) / 365 ≈ 74 bps` — suggesting a very wide safety
margin. But the actual leverage-adjusted calculation may differ; the study
will produce the precise number.

### Mechanism
Sweep `round_trip_bps ∈ {5, 8, 10.5, 13, 15, 18, 20, 25, 30, 40, 50}`.
For each cost level, run `run_portfolio_backtest` with the cost parameter
replaced. Report gross Sharpe, net Sharpe, and the annualised cost drag (total
transaction cost / starting AUM). Plot `net_Sharpe(cost)` and mark the
break-even point and the 90% CI lower bound on break-even (if the realized
Sharpe is at the 5th-percentile bootstrap CI, at what cost does the strategy
become Sharpe-negative?).

Also compute the break-even separately for each asset (SOL break-even is lower
than BTC due to higher turnover from more volatile signal) and for the full book.

### Files (research only)
- `analysis/research/research_cost_sensitivity.py` — cost sweep, break-even
  calculation, CI-adjusted break-even, per-asset analysis; writeup
  `analysis/research_cost_sensitivity.md`.

### Falsification / acceptance bar
- **Not a falsifiable hypothesis** — this is a sensitivity analysis. The study
  is **complete** when it produces a table of `net_Sharpe(cost)` for all cost
  levels and a clearly stated break-even point with a CI-adjusted lower bound.
- **Required deliverable:** "The strategy remains Sharpe-positive up to X bps
  round-trip cost at the point estimate and up to Y bps at the 5th-percentile
  Sharpe CI. The backtest assumption of 10.5 bps provides a Z bps safety margin."
- **Live deployment gate:** if Study Q (TCA) reports a realised IS materially
  above the backtest assumption, cross-reference with this study to determine
  whether the live cost is still within the safety margin.

---

## Study UU — Drawdown attribution by market regime

### Why (research grounding)
The strategy's max drawdown and drawdown-recovery profile are aggregate statistics.
But different market conditions produce drawdowns for different reasons:
- **High-vol regime:** vol-targeting reduces gross exposure, but the lag means
  the first day of a vol spike is still at full size.
- **High-corr regime:** diversification benefit disappears; all three assets
  move together.
- **Low-IC regime:** the signal is wrong, not just volatile — a genuine
  regime change.
- **Random/idiosyncratic:** within the fat tail of the i.i.d. distribution.

Understanding which regime causes the most drawdown time and drawdown magnitude
would inform which overlays (vol-regime, correlation, drawdown de-risk) should
be enabled in production and how aggressively. Currently all overlays are off
by default; the activation decision should be data-driven.

This study is a **synthesis** of Study GG (regime-conditional IC), Study II
(post-drawdown returns), and Study AA (flash-crash scenarios) — it applies
the regime labelling framework to every historical drawdown, not just the four
major crash events.

### Mechanism
Define drawdown events: any consecutive sequence of bars where the portfolio is
more than 3% below its prior peak. For each such period, compute:
- Dominant vol regime (above/below 75th-percentile vol during the drawdown)
- Dominant corr regime (cross-asset correlation above/below 75th-percentile)
- Dominant IC regime (rolling 7-day IC below 25th-percentile = "low IC")
- Whether overlapping with a known flash-crash event (from Study AA)

Produce a classification: each drawdown period is labelled with its primary
regime driver. Compute: (a) drawdown frequency by regime, (b) mean drawdown
depth by regime, (c) drawdown duration by regime. Report what fraction of total
drawdown time and drawdown depth is attributable to each regime.

### Files (research only)
- `analysis/research/research_dd_attribution.py` — drawdown event detection,
  regime labelling, frequency/depth/duration tables; writeup
  `analysis/research_dd_attribution.md`.

### Falsification / acceptance bar
- **Not a falsifiable hypothesis** — this is a diagnostic study. The acceptance
  bar is completeness: all drawdown periods > 3% from peak must be labelled;
  no drawdown period should be unclassified.
- **Actionable output:** the report must state which regime is the primary
  driver of drawdown *depth* (not just frequency) — this is the regime for
  which an overlay activation would provide the greatest risk reduction.
- **IC regime labelling requires Study DD:** if Study DD (IC decay) has not been
  run, the IC regime cannot be labelled — note the dependency and run the study
  with vol + corr labelling only until DD is available.
- **Overlay recommendation:** conclude with a specific recommendation: "Enable
  [overlay] by default because it addresses the regime responsible for X%
  of total drawdown depth." Only recommend enabling an overlay if its responsible
  regime accounts for > 40% of total drawdown depth.

## Sources (this round)
- Transaction cost sensitivity in systematic trading / AQR (practitioner): <https://www.aqr.com/Insights/Research/White-Papers/Trading-Costs>
- Regime-conditional drawdown analysis in managed futures: AHL / Man Group research
- Drawdown duration and depth / practitioner: <https://www.pm-research.com/content/iijpormgmt/33/1/96>

---

## Study VV — Vol estimator lookback sensitivity (independent of signal lookback)

### Why (research grounding)
The vol-targeting formula is `weight = target_vol / realized_vol(lb_vol)` where
`lb_vol` is the volatility lookback. Currently this is *implicitly* identical to
the signal lookback (`lb_signal = 720h`), i.e., `realized_vol` is computed over
the same 720h window as the momentum signal. But the optimal vol estimation window
and the optimal signal window are not necessarily the same parameter:

- **Signal lookback** determines how much historical trend to follow.
- **Vol estimator lookback** determines how quickly the denominator adapts to
  regime changes in volatility.

Study N (GARCH/EWMA vol forecast) proposes replacing trailing realised vol with a
one-step-ahead vol forecast. But before going there, a simpler question: is the
720h vol estimation window already optimal, or would a shorter window (168h, 336h)
or longer window (1440h, 2160h) improve net Sharpe by making the denominator more
(or less) responsive?

Moreira & Muir (2017) show that vol-targeting with a *short* estimator window (1
week) generates the most Sharpe lift for momentum strategies; a 1-month window
(720h) may be over-smoothing the denominator response.

### Hypothesis
A shorter vol estimation window (168h–336h) makes the denominator more responsive
and reduces sizing into spikes, improving net Sharpe by 0.05–0.15 at the cost of
higher position turnover. A longer window (1440h+) reduces turnover but lags
too much, reducing net Sharpe. **Prior:** the Moreira & Muir (2017) finding
argues for a short window; for crypto (highly mean-reverting vol at short scales),
a medium window (336h–504h) may be the optimum.

### Mechanism
Sweep `lb_vol ∈ {48, 96, 168, 336, 504, 720, 1008, 1440, 2160}` hours, *holding
`lb_signal` fixed at 720h*. For each `lb_vol`, run the full backtest and report:
gross Sharpe, net Sharpe, max-DD, annualised turnover, and the realized tracking
error of portfolio vol vs. 20% target (how well does the sizing actually achieve
the target vol for each window length?). The tracking-error metric is new and
specific to this study — it directly measures the vol-targeting quality.

### Files (research only)
- `analysis/research/research_vol_lb_sweep.py` — independent vol lookback sweep,
  tracking error metric, head-to-head vs. 720h; writeup
  `analysis/research_vol_lb_sweep.md`.

### Falsification / acceptance bar
- **Net Sharpe improvement required:** the optimal `lb_vol` must achieve net Sharpe
  ≥ baseline (720h/720h) + 0.03 on OOS. If no alternative window beats the
  baseline, conclude that using the signal lookback as the vol lookback is already
  near-optimal.
- **Tracking error must improve OR be neutral:** shorter windows should improve
  vol tracking (realized vol closer to 20% target); if a shorter window increases
  tracking error (counterintuitively), investigate.
- **Adopt** only if net Sharpe improvement is confirmed under purged OOS and is
  consistent across all three assets. The new `lb_vol` becomes a separately
  configurable parameter in `strategy/tsmom.py` (currently it is implicitly `lb_signal`).

---

## Study WW — Tail risk benchmarking vs. passive spot crypto

### Why (research grounding)
All risk statistics (max-DD, CVaR, kurtosis) for the TSMOM book are reported in
isolation. There is no comparison to the alternative of simply holding the same
assets passively. A systematic comparison answers: "Is the TSMOM strategy providing
genuine risk-adjusted improvement over a passive benchmark, or is it simply a
leveraged long-only crypto position?"

Three benchmarks are natural:
1. **Passive BTC spot** (1× long BTC, rebalanced quarterly).
2. **Passive equal-weight BTC/ETH/SOL** (1× long all three, monthly rebalance).
3. **Vol-scaled passive** (same 20% vol-target applied to the equal-weight
   passive — removes the timing signal but preserves the vol-targeting effect).

Comparing TSMOM's Sharpe, max-DD, CVaR, and Calmar to all three benchmarks:
(a) If TSMOM > Benchmark 3 (vol-scaled passive), the momentum signal is adding
    alpha beyond vol-scaling alone.
(b) If TSMOM's CVaR < any benchmark, the strategy has superior tail-risk control.
(c) If TSMOM < Benchmark 2 (equal-weight passive) in any metric, the strategy
    is destroying value in that dimension.

The Session-12 quant deep-dive computed Jensen alpha vs. BTC (memory
`quant_deepdive_session12`). This study extends that comparison to the three
benchmarks above and adds tail-risk metrics (CVaR, kurtosis) that were not
included in the Session-12 report.

### Hypothesis
TSMOM Sharpe > Benchmark 3 (vol-scaled passive) confirms the momentum signal
adds genuine alpha. TSMOM max-DD < Benchmark 2 (equal-weight passive) confirms
the signal provides drawdown control. CVaR comparison may be ambiguous (fat tails
in TSMOM due to kurtosis=25 may exceed the passive benchmark). **Prior:** the
Jensen alpha finding (22.9%/yr) strongly suggests (a) is true; (b) is more
uncertain given the kurtosis.

### Mechanism
Construct the three benchmark return series from the OHLCV cache (same period as
the TSMOM backtest). Apply the same vol-target to Benchmark 3. Compute for all
four series (TSMOM + 3 benchmarks): Sharpe, CAGR, max-DD, Calmar, 95% CVaR,
excess kurtosis, and the 90% bootstrap CI on Sharpe. Report as a single comparison
table. The bootstrap CI bands allow determining whether TSMOM's Sharpe advantage
is statistically significant vs. Benchmark 3 (the most demanding comparison).

### Files (research only)
- `analysis/research/research_benchmark_comparison.py` — passive benchmark
  construction, four-way comparison table, bootstrap CIs; writeup
  `analysis/research_benchmark_comparison.md`.

### Falsification / acceptance bar
- **TSMOM Sharpe > Benchmark 3 at 90% CI required:** if the bootstrap CI of
  `Sharpe_TSMOM − Sharpe_B3` does not exclude zero, the momentum signal is not
  significantly better than vol-scaled passive — a major finding that would
  question the strategy's value-add.
- **CVaR comparison reported unconditionally:** even if TSMOM's CVaR is worse
  than a benchmark, report it without omitting it. Fat-tailed CVaR is not a
  reason to refute the strategy but must be disclosed in the deployment risk report.
- **Deliverable:** a four-row, eight-column comparison table suitable for
  inclusion in a deployment risk appendix, with statistical significance markers
  on the Sharpe comparison.

## Sources (this round)
- Volatility-managed portfolios benchmark comparison / Moreira & Muir (2017, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12513>
- CVaR and tail risk in managed futures / Agarwal & Naik (2004): <https://academic.oup.com/rfs/article-abstract/17/1/63/1571741>
- Passive crypto benchmark construction / practitioner: Hashdex Crypto Index

---

## Study XX — Profit factor analysis and P&L distribution shape metrics

### Why (research grounding)
The primary performance metric in this project is the Sharpe ratio. But the Sharpe
ratio is a mean/variance statistic that does not capture the *shape* of the P&L
distribution — specifically the ratio between winning and losing trades, and how
the strategy handles its losing periods. Two strategies with the same Sharpe can
have very different characters: one might have 90% positive days but small losses
that accumulate, another might have 55% positive days with large winners.

**Profit factor** = `sum(positive_daily_returns) / |sum(negative_daily_returns)|`
is the classic trend-following industry metric for distribution shape. A profit
factor > 1.0 means the strategy is profitable overall; values > 1.5 are considered
strong for trend following. **Win rate** (% of days with positive return) and
**payoff ratio** (mean winner / |mean loser|) decompose the profit factor:
`profit_factor = win_rate × payoff_ratio / (1 - win_rate)`.

For TSMOM, these metrics are not currently reported anywhere in the project. They
matter for live deployment because:
- A low win rate (< 45%) with high payoff ratio is psychologically demanding
  (many small losses interspersed with occasional large gains) — operators need
  to know this to avoid premature circuit-breaker activation.
- A high win rate with low payoff ratio is psychologically easier but may
  indicate a mean-reverting strategy masquerading as momentum.

### Mechanism
Using the daily portfolio return series from the backtest:
- Compute: profit factor, win rate, payoff ratio, mean winner, |mean loser|,
  largest single-day gain, largest single-day loss.
- Compute these metrics separately for: (a) full backtest, (b) bull market sub-
  periods (BTC > 200-day MA), (c) bear market sub-periods.
- Plot the rolling 90-day profit factor to show regime-dependence.
- Compare to typical trend-following benchmarks (industry average profit factor
  for managed futures is ~1.5–2.5; Sharpe ~0.5–0.8 with low win-rate/high payoff).

This is purely a reporting and characterization study — no new signal or overlay.

### Files (research only)
- `analysis/research/research_profit_factor.py` — profit factor table, win-rate
  breakdown, rolling profit factor chart; writeup `analysis/research_profit_factor.md`.

### Falsification / acceptance bar
- **Not falsifiable** — this is a reporting study. The acceptance bar is
  completeness: report all six metrics for all three sub-periods (full, bull, bear).
- **Industry benchmark context required:** include a sentence comparing to typical
  managed-futures/CTA profit factors (~ 1.5–2.5) so the numbers are interpretable.
- **Win rate surprise check:** if win rate > 60% (unusually high for trend
  following), investigate whether the signal is actually mean-reverting at the
  daily level despite being momentum-labeled — report the finding.

---

## Study YY — Directional IS asymmetry (buys vs. sells)

### Why (research grounding)
Study Q (TCA) will measure total implementation shortfall (IS) across all orders.
But IS may systematically differ between **buy orders** and **sell orders**:
- In bull markets: buy orders compete with retail inflow and have higher IS;
  sell orders execute quickly against eager buyers.
- In bear markets: sell orders queue behind cascading sellers; buy orders
  are easy but counter-trend.
- For a TSMOM strategy: long entries are buys (in bull periods), short entries
  are sells (in bear periods); if IS is higher in the direction of the crowd,
  the strategy is paying a crowding premium on entries.

An IS asymmetry finding (e.g., buy IS = 12 bps vs. sell IS = 8 bps) would:
1. Require adjusting the backtest cost model to use direction-specific costs.
2. Inform whether the TSMOM strategy's *long* side is less cost-efficient than
   its *short* side — relevant for Study B (long-bias gate) calibration.
3. Support an asymmetric execution policy: use more aggressive maker-first on
   sells (which are easier to fill passively in bull markets) vs. buys.

This is complementary to Studies W (micro-price), X (VPIN), and CC (urgency),
but is specifically about the *direction-level* average — a simpler diagnostic
that requires only the order direction and IS from the `executions` log.

### Hypothesis
Buy IS > sell IS in bull market periods (positive TSMOM signal) by ≥ 2 bps,
because buy orders are competing with the same directional crowd as the signal.
In bear market periods (negative TSMOM signal), sell IS > buy IS. **Prior:** the
directionality of crypto order flow is pronounced; buy-side crowding in bull runs
is well-documented. The 2 bps threshold is achievable at the daily rebalance
timescale.

### Mechanism
Using the `executions` SQLite log (from Study Q's TCA infrastructure):
For each order, the direction (buy/sell) is available from the `side` column.
Compute: `mean_IS_buys`, `mean_IS_sells`, `std_IS_buys`, `std_IS_sells`,
and a Welch t-test for equality of means. Condition on: (a) overall bull/bear
period (BTC rolling 30d return > 0 vs. < 0); (b) vol regime (high/low). Produce
a 2×2 table (direction × vol regime) of mean IS with confidence intervals.

If live order data is insufficient (< 30 orders per direction), use simulated IS
from bid-ask spread data (the methodology from Study Q's replay approach).

### Files (research only)
- `analysis/research/research_is_asymmetry.py` — directional IS comparison,
  Welch t-test, 2×2 regime table; writeup `analysis/research_is_asymmetry.md`.

### Falsification / acceptance bar
- **Welch t-test p < 0.10** for the buy vs. sell IS difference in at least one
  vol × market-direction sub-condition. If no condition shows significance,
  conclude IS is direction-agnostic at the daily rebalance timescale — refute.
- **Minimum order count:** each cell in the 2×2 table must have ≥ 20 orders;
  if not, pool or reduce the conditioning variables.
- **Backtest cost model update:** if buy IS > sell IS by ≥ 2 bps with p < 0.10,
  produce an updated cost model (`fee_long_bps`, `fee_short_bps`) and run the
  sensitivity sweep from Study TT with the asymmetric model to check whether
  the break-even cost estimate changes.
- **Adopt** direction-specific costs in the backtest model only if the asymmetry
  is statistically confirmed and changes the net Sharpe estimate by ≥ 0.02.

## Sources (this round)
- Profit factor in trend following (AHL / Man Group): industry practitioner reference
- Directional IS asymmetry in equities / Keim & Madhavan (1998): <https://www.sciencedirect.com/science/article/pii/S0304405X97000430>
- Buy-sell order flow asymmetry in crypto / Easley et al. (2012 VPIN): <https://academic.oup.com/rfs/article/25/5/1457/1572899>

---

## Study ZZ — OHLC vol estimator bias correction (Rogers-Satchell / Yang-Zhang)

### Why (research grounding)
The vol-targeting denominator (`realized_vol`, `strategy/tsmom.py:83`) uses the
**close-to-close** estimator: `σ² = mean(r²)` where `r = log(close_t / close_{t-1})`.
This is the simplest estimator but has two well-known biases:

1. **Drift bias:** when the asset has a non-zero mean return (which is precisely
   the condition TSMOM exploits — the signal is positive when there is upward
   drift), close-to-close vol overestimates variance by `mean_return²`. For a
   daily mean return of 0.3% and daily vol of 3%, this is a `(0.003)² / (0.03)² = 1%`
   bias per day — small but systematic.

2. **Efficiency:** close-to-close estimators have the highest sampling variance
   among OHLCV estimators. Rogers & Satchell (1991) and Yang & Zhang (2000) show
   that OHLCV estimators can achieve the same precision with 5–8× fewer bars.
   For a vol-targeted strategy, higher-precision vol estimation means more accurate
   position sizing — closer to the 20% target.

The **Rogers-Satchell (RS)** estimator: `σ²_RS = mean(h·(h−c) + l·(l−c))` where
`h/l/c = log(high/open), log(low/open), log(close/open)`. The **Yang-Zhang (YZ)**
estimator adds a correction for opening gaps. Both are unbiased under drift and
more efficient than close-to-close.

### Hypothesis
The current close-to-close estimator systematically *over-estimates* vol in strong-
trend periods (positive mean) because the squared mean return inflates the variance
estimate. Replacing with the Rogers-Satchell estimator reduces position over-sizing
in trending periods and improves realized-vol-to-target tracking error (from Study
VV's framework). **Prior:** the bias is expected to be small in a 720h window
(the daily drift contribution is squared, hence ≈ 1% bias); the efficiency
improvement may be more meaningful in short-vol-window versions (Study VV's 168h
optimal).

### Mechanism
Implement `realized_vol_rs(highs, lows, opens, closes, lb)` using the RS formula;
implement `realized_vol_yz(highs, lows, opens, closes, lb)` using the YZ formula
(which corrects for opening jumps). Compare to the existing close-to-close over
the full backtest:
- Correlation between RS and close-to-close estimates (expected: high, ~0.95).
- Mean bias (RS − close-to-close) in trending periods (BTC positive 30d return).
- Realized-vol tracking error (how closely does the strategy achieve 20% when
  using RS vs. close-to-close as the denominator?).
- Net Sharpe comparison between the three estimators.

### Files (research only)
- `analysis/research/research_vol_estimator.py` — RS and YZ implementation,
  bias comparison, tracking error, net Sharpe comparison; writeup
  `analysis/research_vol_estimator.md`.

### Falsification / acceptance bar
- **Bias quantification required:** the mean (RS − close-to-close) must be
  computed conditional on trending and mean-reverting periods; even if < 1%,
  state it explicitly.
- **Net Sharpe improvement ≥ 0.02:** if the RS estimator does not improve net
  Sharpe by ≥ 0.02 (despite better tracking), the gain is practically negligible
  at the current rebalance frequency — refute as *too small to justify complexity*.
- **Adopt** only if net Sharpe improvement is ≥ 0.02 AND confirmed under purged
  OOS. The RS implementation adds high/low OHLCV inputs (already in the cache);
  it does not add new data requirements.

---

## Study AAA — Maintenance-gap bias correction in the hourly vol estimator

### Why (research grounding)
Bybit undergoes scheduled maintenance approximately once per month (30–60
minutes), during which the OHLCV bar for that hour shows zero volume and zero
return (or a gap). The Study QQ (data quality audit) will identify these bars.
But beyond identification, there is a statistical problem: the vol estimator
sees a 0% return bar during maintenance, which *underestimates* realised vol
for that period. If there is actual unobserved price movement during the
maintenance window (which occurs — the price can move substantially while Bybit
is offline, visible on other exchanges), the vol estimator is biased downward
during these periods, causing the strategy to *over-size* positions immediately
after a maintenance window.

This is distinct from Study QQ (which identifies outliers) and Study ZZ (which
addresses the estimator's mathematical form). This study specifically asks: does
the maintenance gap bias cause a measurable post-maintenance IS increase or a
measurable over-sizing event in the backtest?

### Hypothesis
Maintenance-window bars (zero-return, zero-volume) create a downward bias in
the trailing 720h vol estimate of approximately 1/(720) × typical_vol per
maintenance event — a very small effect at the 720h scale but potentially
meaningful at shorter vol windows (168h). Post-maintenance bars have higher-
than-expected IS due to resumed price discovery. **Prior:** the effect is expected
to be negligible at the 720h scale but may matter for the 168h vol window
(Study VV's potential optimum).

### Mechanism
Step 1: identify maintenance bars using the zero-volume heuristic from Study QQ.
Step 2: quantify the vol estimate bias introduced by each zero-return bar at
`lb ∈ {168, 336, 720}` hours.
Step 3: test whether the position size on the bar immediately following each
maintenance period is unusually large (IS > median IS by > 1σ in the executions
log). Step 4: propose a correction: replace zero-return maintenance bars with
the interquartile range (IQR) of the surrounding bars as an imputed vol estimate.

### Files (research only)
- `analysis/research/research_maintenance_gap.py` — maintenance bar detection,
  vol bias estimate, post-maintenance IS check, imputation effect; writeup
  `analysis/research_maintenance_gap.md`.

### Falsification / acceptance bar
- **Data availability:** if Bybit's maintenance schedule is not inferable from
  the OHLCV data alone (some maintenance windows produce filled bars via
  interpolation), the study is limited to the zero-volume proxy — flag this.
- **Bias is trivial at 720h:** if the vol bias at 720h < 0.5%, classify as
  **negligible at deployment scale** and recommend no correction for the
  default configuration. If the bias > 0.5% *and* post-maintenance IS is
  significantly elevated, recommend the imputation correction.
- **Short-window implication:** if the effect is ≥ 1% bias at 168h (the potential
  Study VV optimum), this is a reason to *not* adopt the 168h vol window without
  the maintenance-bar imputation.

## Sources (this round)
- Rogers-Satchell (1991) OHLC vol estimator: <https://www.risk.net/journal-of-derivatives/1506285/estimating-variance-from-high-low-and-closing-prices>
- Yang-Zhang (2000) drift-independent vol estimation: <https://www.tandfonline.com/doi/abs/10.3905/jod.2000.319096>
- Exchange maintenance and price discovery gaps: practitioner / Bybit support docs

---

## Study BBB — Composite regime health score (ensemble of regime indicators)

### Why (research grounding)
The project has developed multiple regime-detection overlays — each studied
individually and most kept off-by-default because individual overlays are noisy:
vol-regime (risk/manager.py), correlation overlay (refuted in isolation), skewness
gate (Study T), drawdown de-risk (risk/manager.py), and the proposed CUSUM alarm
(Study KK). Each individual signal fires false alarms — the vol-regime overlay
alone activates in benign high-vol periods that don't precede drawdowns.

**Ensemble methods** reduce noise: combining N independent (or weakly correlated)
binary signals into a composite score improves signal quality. The **composite
regime health score** = count of regime indicators simultaneously flashing warning,
on a scale of 0 (no warning) to K (all K indicators warning). A threshold of ≥ 2
simultaneous warnings provides a much lower false-alarm rate than any single
indicator at the same sensitivity.

This is the risk management equivalent of meta-labeling (Study G) for alpha:
just as meta-labeling adds a secondary binary classifier to approve trades, the
composite health score is a secondary classifier over regime indicators. The key
empirical question is whether the composite score has meaningfully lower false-alarm
rate than any individual component.

### Hypothesis
A composite score using vol-regime, skewness, and drawdown-speed signals (rate
of current drawdown vs. historical distribution) achieves: (a) ≥ 80% of the
true-alarm rate of each individual indicator, (b) ≤ 40% of the false-alarm rate.
The net result is a lower-noise regime warning that can be enabled by default
with acceptable cost. **Prior:** composite binary classifiers consistently
outperform individual components (Random Forest intuition applies here);
the question is whether the cost of delayed detection (waiting for ≥ 2 indicators)
is acceptable.

### Mechanism
Define K = 4 binary regime flags, computable from existing data at each daily bar:
1. `vol_flag[t]` = (trailing 24h vol > 80th-percentile trailing 720h vol).
2. `skew_flag[t]` = (trailing 24h skewness < −1.5) from Study T.
3. `dd_speed_flag[t]` = (current drawdown speed > 80th-percentile drawdown speed)
   where drawdown speed = `max_dd / days_since_peak`.
4. `ic_flag[t]` = (rolling 7d IC < 25th-percentile IC) — requires Study DD.

`health_score[t] = sum(flag_1, ..., flag_4)`. Gate: reduce gross exposure to 50%
if `health_score ≥ 2`. Compare: individual flags (Studies A, T, existing overlays)
vs. the composite at threshold = 2 and threshold = 3.

### Files (research only)
- `analysis/research/research_regime_ensemble.py` — composite score computation,
  false-alarm / true-alarm confusion matrix for each flag individually and the
  ensemble, backtest comparison; writeup `analysis/research_regime_ensemble.md`.

### Falsification / acceptance bar
- **Define "true alarm":** a true alarm is a flag fire that is followed by a
  drawdown of ≥ 5% within the next 5 bars; a false alarm is any other fire.
  Compute precision and recall for each component and the composite.
- **Composite must dominate all individual components:** if the composite
  (threshold ≥ 2) does not have both higher precision AND higher recall than at
  least 2 of the 4 individual flags, the ensemble is not adding value.
- **Net Sharpe ≥ baseline with composite enabled:** if enabling the composite
  gate reduces net Sharpe vs. the no-gate baseline by > 0.05, refute as
  **too costly** even if the alarm quality improves.
- **Adopt** only if the composite can replace all individual overlays (currently
  all off-by-default) with a single, lower-noise gate that has documented
  precision/recall and is safe to enable by default.

---

## Study CCC — Signal-triggered adaptive rebalance (direction change + calendar backup)

### Why (research grounding)
The live daemon rebalances daily (calendar-triggered). But the momentum signal
changes direction rarely — the 720h lookback means a direction flip requires
~30 days of sustained return in the opposite direction. On days where the signal
direction is stable, the daily rebalance is *only* needed to maintain the vol-
targeted weight (rebalancing due to price drift vs. target weight), not to act
on a new signal. The cost of this "maintenance rebalance" is real (round-trip
cost) but the expected alpha from it is near zero.

An **adaptive rebalance trigger** would fire when: (a) the signal direction
*changes* (a genuine direction flip — the high-value trade), OR (b) the weight
deviation from target exceeds a threshold (maintenance rebalance when drift is
large), OR (c) a calendar backup fires if neither (a) nor (b) have triggered
for >N days (ensuring the vol-targeting remains accurate). This combines the
direction-change signal from the signal EMA (Study LL) with the cadence study
(Study OO) into a single adaptive policy.

Compared to:
- Study OO (cadence): uses a fixed frequency (every 2 days); CCC uses an
  event-driven trigger.
- Study LL (signal EMA): smooths the signal to reduce false flips; CCC uses
  the EMA-smoothed signal *as the trigger* condition.
- Study SS (activation threshold): uses the expected edge vs. cost; CCC uses
  the signal direction change as the trigger.

### Hypothesis
The adaptive trigger fires ≈ 50–60% as often as the daily calendar trigger
(reducing turnover by 40–50%), captures ≥ 95% of the gross alpha of the daily
schedule (since direction changes contain most of the alpha), and achieves higher
net Sharpe (by 0.05–0.15). **Prior:** the cadence study (OO) showed 2-day cadence
may be optimal; the adaptive trigger is an OO that dynamically determines the
2-day cadence based on signal stability rather than calendar.

### Mechanism
Define the trigger policy: rebalance if (`|signal_ema[t] − position_direction[t-1]| > 0.5`)
OR (`|weight[t] − target_weight[t]| > weight_deviation_threshold`) OR
(`days_since_last_rebalance > max_days`). Sweep `weight_deviation_threshold ∈ {0.05, 0.10, 0.15}`
and `max_days ∈ {3, 5, 7}`. Compare to the daily baseline and to Study OO's
every-2-days cadence.

Report: rebalance frequency (fires per year), gross Sharpe, net Sharpe, max-DD,
and turnover for each policy variant.

### Files (research only)
- `analysis/research/research_adaptive_rebalance.py` — trigger policy
  implementation, policy grid sweep, Sharpe/turnover comparison; writeup
  `analysis/research_adaptive_rebalance.md`.

### Falsification / acceptance bar
- **Direction change must be the primary alpha event:** if ≥ 80% of the gross
  alpha is concentrated in bars where the trigger fires (i.e., rebalance bars
  have significantly higher |return| than non-rebalance bars in the adaptive
  policy), the trigger is correctly identifying the high-value moments. If the
  distribution of returns across rebalance and non-rebalance bars is similar,
  the adaptive trigger is not meaningfully selective — refute as **no advantage
  over fixed cadence**.
- **Net Sharpe improvement ≥ 0.05 over daily:** must beat the daily baseline
  net Sharpe by ≥ 0.05 under purged OOS, confirmed across all three assets.
- **Max calendar backup ≤ 7 days:** the `max_days` backup ensures the vol target
  does not drift; constraining this to ≤ 7 days is a hard safety requirement
  (not a sweep choice); any result with `max_days > 7` is excluded from adoption.

## Sources (this round)
- Ensemble methods for regime detection / Breiman (2001, ML): <https://link.springer.com/article/10.1023/A:1010933404324>
- Signal-triggered vs. calendar execution (practitioner): AHL / Man Group trend-following frameworks
- Threshold rebalancing and costs / Busse, Chordia & Goyal (2010): <https://www.jstor.org/stable/20869247>

---

## Study DDD — Full P&L attribution (signal × vol-targeting × allocation)

### Why (research grounding)
The strategy's P&L arises from three distinct decisions made at each rebalance:
1. **Signal decision** — direction of each position (long/short per asset), driven
   by the 720h momentum signal.
2. **Vol-targeting** — magnitude of each position, driven by `target_vol / realized_vol`.
3. **Allocation** — how the total budget is split across the three assets
   (currently equal-weight).

These three contributions can be isolated via a Brinson-Hood-Beebower (BHB, 1986)
attribution decomposition adapted to a long-short framework. The decomposition
answers: "If the vol-targeting were perfect but the signal were random, what would
the Sharpe be?" (answer: ~0); "If the signal were perfect but the vol-targeting
were uniform, how much Sharpe would be lost?" (the vol-targeting contribution).

Study MM decomposed P&L into momentum vs. carry. Study WW benchmarks against
passive. This study decomposes the *strategy's own* P&L into its three mechanical
components — the most granular attribution level possible within the existing
strategy architecture. No similar analysis exists in this project.

### Mechanism
Define three counterfactual portfolios:
- **Counterfactual 1 (signal-only):** direction = TSMOM signal, magnitude = 1/3
  of AUM per asset (equal-notional, no vol-targeting). Measures pure directional
  alpha of the signal.
- **Counterfactual 2 (vol-target-only):** direction = 1 (always long, no signal),
  magnitude = `target_vol / realized_vol`. Measures pure vol-targeting benefit
  over buy-and-hold.
- **Counterfactual 3 (allocation-only):** equal-weight equal-notional passive.
  The baseline.

Actual strategy P&L = Counterfactual 1 + (interaction between signal and
vol-targeting) + allocation residual. Compute each component's annualised Sharpe
contribution and plot the Sharpe attribution bar chart.

Also compute the **conditional attribution**: what fraction of the signal
contribution comes from long positions vs. short positions (tests asymmetry),
and what fraction from each asset.

### Files (research only)
- `analysis/research/research_pnl_attribution.py` — three counterfactuals,
  BHB decomposition, Sharpe contribution chart; writeup
  `analysis/research_pnl_attribution.md`.

### Falsification / acceptance bar
- **Accounting identity:** the sum of the three components must equal the actual
  strategy P&L within floating-point precision. Assert this.
- **Signal must dominate:** the signal contribution must account for ≥ 50% of
  the total net Sharpe; if not, the strategy's alpha is primarily from
  vol-targeting or allocation — a significant finding that would reframe the
  strategy as a "vol-managed index" rather than a momentum strategy.
- **Deliverable:** a Sharpe attribution table and bar chart for inclusion in the
  live deployment risk report.

---

## Study EEE — Maker fill rate sensitivity analysis

### Why (research grounding)
The maker-first execution path (PRs #120/#168) assumes the limit order fills at
the maker price for a significant fraction of orders, generating the spread-saving
benefit (≈ 5 bps per fill vs. taking the spread). The net Sharpe improvement
from adopting maker-first was estimated at +0.20–0.36 (memory `execution_optimization`).
But this improvement *critically depends on the fill rate* — if only 30% of orders
fill at the maker price, the actual saving is 30% × 5 bps = 1.5 bps, far less than
assumed.

Before live deployment, understanding **at what fill rate the maker-first path
becomes worse than a taker-only path** (the break-even fill rate) is essential.
If the break-even fill rate is 20% (i.e., maker-first beats taker-only as long as
≥ 20% of orders fill passively), the strategy has a large margin of safety. If
the break-even is 60%, a mild liquidity crunch could flip the sign of the
execution advantage.

This is the maker-first equivalent of Study TT (break-even cost sensitivity):
a deployment safety check on a key assumption.

### Hypothesis
The break-even fill rate for maker-first vs. taker-only is approximately 30%
(i.e., as long as > 30% of orders fill at the maker price, maker-first is
preferred). This is computed as: `maker_saving = fill_rate × spread_bps`;
break-even at `maker_saving = taker_premium = taker_fee − maker_fee ≈ 0.5 bps`.
At spread = 5 bps and 0.5 bps fee premium: break-even = 0.5/5 = 10% fill rate
— a surprisingly low bar that suggests maker-first is robust. But the actual
fill rate may interact with adverse selection (Study X / VPIN) and the backtest
IS assumption.

### Mechanism
Parameterize the fill rate as `p_fill ∈ {0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.00}`.
For each fill rate: the effective cost = `p_fill × maker_fee + (1 - p_fill) × taker_fee + p_fill × (-spread/2) + (1 - p_fill) × spread/2`.
Run the backtest with the effective cost per fill-rate scenario. Report:
- Net Sharpe for each fill rate
- Break-even fill rate (where net Sharpe = taker-only net Sharpe)
- 90% CI on the break-even fill rate from the Sharpe bootstrap

Also test the fill rate conditioned on vol-regime: if fill rate drops to 0.30
in high-vol regimes (limit orders not filled when the book is one-sided), the
maker-first path should switch to taker in those regimes automatically.

### Files (research only)
- `analysis/research/research_fill_rate_sensitivity.py` — fill-rate sweep,
  break-even calculation, vol-conditioned fill rate estimate; writeup
  `analysis/research_fill_rate_sensitivity.md`.

### Falsification / acceptance bar
- **Break-even must be stated clearly:** report `p_fill*` (break-even fill rate)
  with a 90% CI. If `p_fill* < 0.20`, maker-first is robust; if `p_fill* > 0.50`,
  the strategy is sensitive to execution conditions and should auto-switch to
  taker in low-liquidity regimes.
- **Vol-conditional break-even:** if the break-even fill rate is higher in
  high-vol regimes (> 0.40), recommend that the vol-regime overlay automatically
  switches to taker-only when activated — an actionable recommendation regardless
  of the overall break-even.
- **Adopt** the vol-conditioned taker-switch recommendation if confirmed.

## Sources (this round)
- Brinson-Hood-Beebower attribution (1986): <https://www.cfainstitute.org/en/research/financial-analysts-journal/1986/determinants-of-portfolio-performance>
- Maker vs. taker fill rate in crypto / Bybit execution docs: practitioner reference
- Limit order fill rates and adverse selection / Glosten & Milgrom (1985): <https://www.sciencedirect.com/science/article/pii/0304405X85900443>

---

## Study FFF — Statistical power analysis for live alpha monitoring

### Why (research grounding)
Study P (live alpha-decay monitor) and Study KK (CUSUM sequential test) are
diagnostic tools for detecting when the live strategy has entered a "no-edge"
regime. But neither answers the prescriptive question: **how many days of live
trading data are needed before a "continue vs. stop" decision has acceptable
statistical power?**

This is a **Type I / Type II error tradeoff analysis**:
- Type I error (false negative): stopping a still-profitable strategy because
  early live data looks bad by chance.
- Type II error (false positive): continuing a dead strategy because early live
  data looks good by chance.

For fat-tailed returns (kurtosis=25, as in the deployed TSMOM book), the required
sample size for a given power is *much larger* than the Gaussian approximation
implies — the same kurtosis that widens the Sharpe CI (Study BB) makes the
live monitoring decisions uncertain for longer. This study computes, for a given
`(α, β, true_Sharpe, null_Sharpe)` specification, the minimum live trading days
required for reliable monitoring.

References: Lo (2002) "The Statistics of Sharpe Ratios" (derives the required
observation window for a given precision); Stein (1956) on the difficulty of
estimating expected returns from short samples; Cohen (1988) on statistical power
analysis.

### Hypothesis
Under the fitted fat-tailed return distribution (Student-t from Study FF), the
minimum live history for a 90% power test at α=0.05 (H0: Sharpe=0; H1: Sharpe=1.35)
is approximately 180–360 days — substantially more than the Gaussian 60–90 day
estimate. This implies the live strategy must run for at least 6–12 months before
a "the edge is gone" conclusion is statistically defensible. **Prior:** fat tails
increase the required sample by the kurtosis-inflation factor (`~√(1 + kurtosis/4)`);
for kurtosis=25, the factor is ~2.5×.

### Mechanism
Using the fitted Student-t distribution from Study FF:
1. Parameterize the power analysis: `α ∈ {0.01, 0.05, 0.10}`,
   `β ∈ {0.80, 0.90, 0.95}`, `true_Sharpe ∈ {0.5, 1.0, 1.35, 2.0}`.
2. For each combination, use Monte Carlo (10,000 simulated paths from the fitted
   distribution) to compute the minimum N days where the t-test of
   `H0: mean_return = 0` rejects at level α with probability β.
3. Compare to the Gaussian approximation (`N_gauss = ((z_α + z_β) / Sharpe)²`).
4. Report as a `(α, β, N_required_fattail, N_required_gaussian)` table.

Bonus: compute the **sequential power** — if the CUSUM test (Study KK) is used
instead of a fixed-N t-test, how does the expected detection delay compare to
the fixed-N approach?

### Files (research only)
- `analysis/research/research_power_analysis.py` — Monte Carlo power analysis,
  fat-tail vs. Gaussian comparison, sequential power supplement; writeup
  `analysis/research_power_analysis.md`.

### Falsification / acceptance bar
- **Coverage test:** simulate 1,000 paths under the null (Sharpe=0); the test
  must reject in ≤ α × 1,000 cases. Assert this before reporting power estimates.
- **Deliverable:** a table showing `N_required` for the primary
  `(α=0.05, β=0.90, true_Sharpe=1.35)` case under the fitted distribution and
  under Gaussian. The table is directly usable as a "minimum monitoring period"
  guideline in the deployment documentation.

---

## Study GGG — Correlation-regime-adaptive allocation (equal-weight vs. max-div switching)

### Why (research grounding)
Study Z (Maximum Diversification portfolio) found that max-div can improve on
equal-weight in moderate-to-high correlation regimes. Study J (HRP) found HRP
is competitive in low-correlation regimes. The allocation choice currently is
static: equal-weight always. But both max-div and HRP converge *to* equal-weight
when correlations are zero — so in low-correlation regimes, the choice is irrelevant.
The regime where the choice *matters* is the high-correlation regime (ρ > 0.5
between BTC/ETH/SOL), where max-div would under-weight the highest-corr asset.

This study tests a **dynamic switching rule**: use equal-weight when the pairwise
correlation average `ρ̄ < 0.4`, use max-div when `ρ̄ ≥ 0.4`. The threshold is
motivated by the Study Z finding (the diversification benefit of max-div vs. equal
only materialises when correlations are high). The switching rule adds a single
parameter (the threshold) and requires only the rolling covariance matrix (already
computed for the correlation and min-var overlays).

This is distinct from the correlation overlay (which *reduces gross exposure* in
high-corr regimes) and from Study Z (which uses max-div *always*). It is an
*adaptive allocation policy* that uses the regime to select the allocation method.

### Hypothesis
The dynamic switching rule achieves higher net Sharpe than either equal-weight
or max-div alone because: (a) in low-corr regimes, equal-weight is as good as
max-div and uses less computation / has no estimation error; (b) in high-corr
regimes, max-div reduces over-weighting the most-correlated (highest-risk) asset.
**Prior:** the improvement is expected to be modest (0.02–0.08 Sharpe) since the
correlation regime switches slowly and the allocation difference between equal-
weight and max-div is small at typical crypto correlations.

### Mechanism
At each rebalance, compute `ρ̄[t]` = mean of pairwise Pearson correlations over
the trailing 720h window (BTC-ETH, BTC-SOL, ETH-SOL). If `ρ̄[t] < threshold`,
use equal-weight; else use max-div weights from Study Z's implementation. Sweep
`threshold ∈ {0.3, 0.4, 0.5, 0.6}`. Compare gross Sharpe, net Sharpe, and turnover
to always-equal-weight and always-max-div.

Report how often the switching rule activates (what fraction of bars are in
"high-corr → max-div" mode) and whether this fraction clusters in time (it should
— correlation regimes are persistent).

### Files (research only)
- `analysis/research/research_adaptive_allocation.py` — requires Study Z's
  `_max_diversification` implementation; switching rule backtest; writeup
  `analysis/research_adaptive_allocation.md`.
- **Dependency on Study Z:** if `_max_diversification` is not yet in
  `analysis/portfolio_opt.py`, implement it in this research script first.

### Falsification / acceptance bar
- **Improvement over both baselines required:** the switching rule must achieve
  net Sharpe ≥ max(equal-weight net Sharpe, max-div net Sharpe) + 0.02 under
  purged OOS. If it falls between the two baselines, it's just a weighted average
  and not a genuine adaptive improvement — refute.
- **Regime persistence check:** the mean duration of "high-corr" regimes must be
  ≥ 5 days for the switching rule to make practical sense (sub-5-day regime
  oscillation would create excessive turnover). Report the regime durations.
- **Adopt** only if the Sharpe improvement ≥ 0.02, the correlation persistence
  condition is met, and the additional turnover from allocation switching does not
  exceed 20% of total strategy turnover.

## Sources (this round)
- Statistical power / Cohen (1988) Statistical Power Analysis for the Behavioral Sciences
- Lo (2002) "The Statistics of Sharpe Ratios": <https://www.pm-research.com/content/iijfandd/18/4/36>
- Correlation-regime-adaptive allocation (practitioner): AQR multi-asset trend following

---

## Study HHH — Minimum viable historical backtest length for reliable Sharpe estimation

### Why (research grounding)
Study BB produces bootstrap CIs on backtest statistics for the *observed* sample
length. Study FFF produces the minimum *live* history for reliable monitoring.
This study completes the triangle by asking the *retrospective* question:
**how many months of historical data are needed for the backtest Sharpe CI to
have width < 0.5** (i.e., Sharpe ± 0.25, narrow enough to distinguish a
Sharpe-1 strategy from a Sharpe-0 strategy)?

For fat-tailed returns (kurtosis=25), the CI width for a fixed sample N is
proportional to `√((1 + SR²/4·(κ−1) + ...) / N)` (Lo 2002, equation 4), which
is substantially wider than the Gaussian `√(1/N)`. If the current 4-year backtest
does not meet the < 0.5 CI width criterion, additional historical data (going back
further than the cache covers) or a stronger asset universe would be needed.

This study closes the statistical completeness picture: BB (how wide is the CI for
the given sample?) + FFF (how long to trust live data?) + HHH (how much backtest
history is needed?).

### Hypothesis
Under the fitted fat-tailed distribution, the current ~4-year backtest achieves
a 90% CI width of approximately 0.6–0.8 (wider than the 0.5 target). Extending
to 6 years would achieve width < 0.5. **Prior:** Lo (2002) shows that for a fat-
tailed return process with kurtosis 25, the required sample is ~3–4× the Gaussian
estimate, so 4 years → 12-16 years (Gaussian) → ~4-6 years (fat-tail adjusted)
for the CI width target. The result will show whether the current data is adequate.

### Mechanism
Using the same fitted Student-t distribution from Study FF:
1. For sample lengths N ∈ {6, 12, 18, 24, 36, 48, 60} months, simulate 10,000
   paths of length N.
2. For each path, compute the sample Sharpe ratio.
3. Report the 90% CI width (95th − 5th percentile of the Sharpe distribution)
   as a function of N.
4. Find `N*` = the minimum N where the 90% CI width < 0.5.
5. Compare to the Gaussian prediction: `N_gauss* = (z_{0.95} × √(1 + SR²/4) / 0.25)²`.

Report the result as a single sentence: "The strategy requires at least N* months
of historical data for a Sharpe estimate with 90% CI width < 0.5; the current
X-month backtest achieves a CI width of Y."

### Files (research only)
- `analysis/research/research_backtest_length.py` — Monte Carlo CI width vs. N,
  fat-tail vs. Gaussian comparison; writeup `analysis/research_backtest_length.md`.

### Falsification / acceptance bar
- **Coverage test:** simulate 1,000 paths of the *actual* backtest length; the
  90% CI must contain the true Sharpe (1.35) in ≥ 90% of paths. Assert this
  before reporting results.
- **Deliverable:** a single table with N vs. CI width and a clear statement of
  whether the current backtest length is sufficient.

---

## Study III — Omega ratio and gain-to-pain ratio for fat-tailed return characterisation

### Why (research grounding)
The Sharpe ratio characterises mean/variance but is meaningless for
fat-tailed returns as a *complete* risk-adjusted return measure — it cannot
distinguish between a strategy with symmetric fat tails (kurtosis=25 from both
large gains and losses) and one with asymmetric fat tails (kurtosis=25 from large
losses only). The Session-12 finding of kurtosis=25 deserves a more complete
distributional performance measure.

Two widely-used alternatives:
1. **Omega ratio** (Shadwick & Keating 2002): `Ω(τ) = ∫_{τ}^∞ [1−F(r)] dr / ∫_{-∞}^{τ} F(r) dr`
   where F is the empirical CDF and τ is the threshold return (usually 0).
   The Omega ratio uses the full distribution without assuming normality.
2. **Gain-to-pain ratio** (Jack Schwager): `GPR = sum(positive monthly returns) / |sum(negative monthly returns)|`.
   A simpler metric in the same spirit as the profit factor (Study XX) but at
   monthly rather than daily granularity.

For the TSMOM book: if Omega(0) > 1, the strategy is profitable (which we know);
the useful question is whether Omega(0) is materially higher than the passive
benchmark (Study WW's comparison), and whether the gain-to-pain ratio is in
the range typical for trend followers (GPR > 1.5 is strong).

### Mechanism
Compute for the TSMOM backtest and all three passive benchmarks from Study WW:
- `Omega(0)`: integrate the empirical CDF above and below 0.
- `Gain-to-pain ratio` (monthly): compute from the monthly aggregated returns.
- `Sortino ratio` (downside deviation Sharpe): `return / downside_vol` where
  downside_vol = `std(negative returns only)`.
- `Calmar ratio` (already in Study BB): for completeness in the comparison table.

Produce a single four-row (TSMOM + 3 benchmarks) × five-column (Sharpe, Omega,
GPR, Sortino, Calmar) comparison table.

### Files (research only)
- `analysis/research/research_alt_metrics.py` — Omega ratio, GPR, Sortino, five-
  way comparison table; writeup `analysis/research_alt_metrics.md`.

### Falsification / acceptance bar
- **Not falsifiable** — this is a reporting study. The acceptance bar is:
  report all five metrics for all four series; cross-reference with Study BB
  (which provides bootstrap CIs for Sharpe and Calmar already — the Omega and
  GPR CIs should be added here using the same bootstrap).
- **Industry context required:** include a reference point: "A typical trend
  following CTA has Omega(0) ≈ 1.3–1.8 and GPR ≈ 1.2–2.0." If TSMOM falls
  materially outside this range, investigate.
- **Kurtosis context:** if the Omega ratio is low despite a positive Sharpe,
  the strategy has unusually fat *negative* tails; if high, it has fat
  *positive* tails. State this interpretation explicitly.

## Sources (this round)
- Omega ratio / Shadwick & Keating (2002): <https://www.tandfonline.com/doi/abs/10.1080/713702324>
- Gain-to-pain ratio / Schwager (practitioner): Hedge Fund Market Wizards
- Sortino ratio / Sortino & van der Meer (1991): <https://www.pm-research.com/content/iijpormgmt/17/4/27>

---

## Study JJJ — Chow test for structural breaks in strategy Sharpe

### Why (research grounding)
The Session-12 quant deep-dive reported a 2026-YTD Sharpe of −0.26, vs. the
full-sample Sharpe of 1.35. This raises the question: has the strategy's edge
experienced a **structural break** — a permanent shift in the mean return or
return variance — at some identifiable date? Or is the 2026-YTD performance
within the fat-tailed distribution of expected outcomes?

The **Chow (1960) breakpoint test** is the canonical tool for testing structural
breaks in a regression: given a hypothesised breakpoint date T*, test whether the
pre-T* and post-T* return series have the same mean and variance. For TSMOM, the
natural candidate breakpoints are the dates identified in Study AA (FTX collapse,
LUNA crash, 2024 carry unwind) and the 2025–2026 calendar year boundary.

Study KK (CUSUM) is the *sequential* version — it detects breaks as they happen.
The Chow test is *retrospective* — it tests whether specific candidate breakpoints
are statistically significant, and crucially, answers "is the 2026-YTD drawdown
consistent with a permanent structural break or a temporary bad draw?"

### Hypothesis
The 2026-YTD period does *not* represent a structural break: the Chow test at
the 2026-01-01 breakpoint will not reject at p < 0.10, because the 2026-YTD
sample is too short (< 6 months) to achieve statistical power for a Sharpe shift
from 1.35 to −0.26 at the fat-tailed distribution. The FTX-collapse breakpoint
(2022-11-08) may be more significant (it correlates with a regime change for SOL
specifically). **Prior:** Study HHH showed that N* months of live data are needed
for reliable Sharpe estimation; a 5-month sample (2026-YTD) is unlikely to reach
statistical significance for a break.

### Mechanism
Using the daily portfolio return series from the backtest and any available live
data:
1. For each candidate breakpoint `T* ∈ {2021-05-01, 2022-05-09, 2022-11-08, 2024-01-01, 2024-08-05, 2026-01-01}`:
   - Fit an OLS regression of `return ~ 1 + D_post` where `D_post = 1{t > T*}`.
   - Compute the Chow F-statistic for the break (equivalently: run the Chow test
     as `F = [(RSS_full − RSS_pre − RSS_post)/2] / [(RSS_pre + RSS_post)/(N−4)]`).
   - Report the F-statistic and p-value.
2. Also run the **CUSUM of squared residuals (Brown, Durbin & Evans 1975)** to
   detect unknown breakpoints.
3. Cross-reference any significant breaks with the Study AA flash-crash events.

### Files (research only)
- `analysis/research/research_chow_break.py` — Chow tests at candidate breakpoints,
  CUSUM of squared residuals, cross-reference with flash-crash dates; writeup
  `analysis/research_chow_break.md`.

### Falsification / acceptance bar
- **HAC standard errors required:** the daily returns are autocorrelated; the
  Chow F-statistic must use HAC-robust standard errors (Newey-West), not the
  standard OLS variance.
- **Multiple testing correction:** with 6 candidate breakpoints, a Bonferroni
  correction (`α* = 0.05 / 6 = 0.0083`) is required for claiming significance.
- **Actionable conclusion:** the study must state whether any breakpoint is
  significant at the corrected α* level. If none: conclude "no evidence of
  structural break; 2026-YTD performance is within the fat-tailed distribution."
  If significant: identify which event caused the break and recommend adjusting
  the backtest to use only post-break data for forward simulation.

---

## Study KKK — Round-trip cost decomposition (fee, slippage, and funding drag)

### Why (research grounding)
The backtest uses a fixed-cost model: `fee_bps = 5.5 + slippage_bps = 5.0 = 10.5 bps`
per round-trip. Study TT (break-even cost sensitivity) tests the Sharpe sensitivity
to the total cost. Study Q (TCA) measures the total IS. But **no study decomposes
the total cost into its three economic components**:

1. **Exchange fee** (paid to Bybit, known exactly from the fee schedule): for
   maker = 0.02%, taker = 0.055% per side, so the deployed maker-first path pays
   approximately 0.02% × fill_rate + 0.055% × (1 - fill_rate) per side.
2. **Market slippage** (the price impact of the order): from the IS decomposition
   in Study Q; conceptually the bid-ask bounce and queue impact.
3. **Funding drag** (the carry cost of holding the perp position): from Study MM's
   carry attribution; on average a positive cost when long in positive-funding markets.

Understanding the *relative size* of these three components is essential for
prioritising cost reduction efforts: if fee is 70% of total cost, volume-based
fee tiers are the top priority; if slippage is 70%, execution improvement (CC, W, X)
is the top priority; if funding drag is 70%, the funding regime gate (F, V) becomes
the most cost-relevant overlay.

### Hypothesis
At the current deployment scale, **exchange fee dominates** (≈ 50–60% of total
cost) because the order sizes are small (low market impact) and the funding drag
is partially self-cancelling (the strategy is long and short across assets and
across time). **Prior:** the fee schedule is fixed and well-known; slippage at
small AUM is a few bps; funding averages ~0.7 bps/8h per memory `live_metrics`.

### Mechanism
From the available data:
- **Fee component:** compute exactly from the fee schedule × number of rebalances
  per year × average order size; for maker-first at 80% fill rate:
  `fee = 0.8 × 0.02% + 0.2 × 0.055% = 0.027% per side = 0.054% round-trip = 5.4 bps`.
- **Slippage component:** from Study Q's IS data (if available) or from the
  historical spread × order size model.
- **Funding drag component:** from Study MM's carry attribution (annualised
  funding cost as a fraction of gross return).

Produce a single table: `{fee_bps, slippage_bps, funding_bps, total_bps}` for
each asset and for the book. Report each as a fraction of the gross CAGR and the
gross Sharpe.

### Files (research only)
- `analysis/research/research_cost_decomp.py` — fee/slippage/funding decomposition,
  fraction of gross return, sensitivity to maker fill rate; writeup
  `analysis/research_cost_decomp.md`.

### Falsification / acceptance bar
- **Accounting identity:** `fee + slippage + funding ≈ total_cost`; the sum must
  match the backtest net-vs-gross Sharpe difference within 10%. If it doesn't,
  there's a missing cost component — investigate.
- **Prioritisation output:** clearly state which component is largest and what
  the specific cost-reduction action is for that component (fee → negotiate Bybit
  VIP tier; slippage → execute Study CC/W; funding → activate Study F gate).
- **No new data required:** this study uses only: (a) the known fee schedule,
  (b) the carry attribution from Study MM, (c) the IS estimate from Study Q;
  if either of the latter two are unavailable, use the backtest cost assumption
  as a proxy and flag the approximation.

## Sources (this round)
- Chow (1960) structural break test: <https://www.jstor.org/stable/1910133>
- Brown, Durbin & Evans (1975) CUSUM of squared residuals: <https://www.jstor.org/stable/2335405>
- Exchange fee tier schedules / Bybit: practitioner reference (Bybit fee structure docs)

---

## Study LLL — Cross-exchange OOS validation on Binance perpetuals

### Why (research grounding)
All backtests use Bybit perpetual OHLCV data. The strategy validation is therefore
*in-exchange* — the signal was tuned on one exchange's data and validated on the
same exchange's data. A truly **out-of-sample** test would use a different exchange
with independent price discovery.

Binance perpetuals have the highest liquidity and most complete historical data for
BTC/ETH; SOL perpetuals on Binance are also available. The project already has a
keyless **Binance Vision funding downloader** (memory `new_data_sources`), and the
same Binance OHLCV data can be downloaded via the public Binance API (or Binance
Vision). Running the *identical* TSMOM signal (lookback=720h, same parameters) on
Binance data would validate whether the edge is specific to Bybit's microstructure
or is genuine across the broader market.

This is the **strongest robustness test** available: same signal, same parameters,
different exchange, different microstructure, independent price series. If the
Sharpe on Binance is within 0.3 of the Bybit Sharpe (after adjusting for Binance's
different fee structure), the edge is exchange-agnostic.

### Hypothesis
TSMOM on Binance achieves Sharpe ≥ 0.8 (at least 60% of the Bybit Sharpe of 1.35)
with net Sharpe adjusted for Binance fee rates. The two Sharpe estimates are not
significantly different (bootstrap CI overlap). **Prior:** Binance and Bybit track
the same underlying assets; the momentum effect is in the underlying, not the
exchange. The main risk is that Binance's different fee structure and liquidity
changes the net Sharpe materially.

### Mechanism
1. Download Binance USDM perpetual OHLCV at 1h resolution for BTC/ETH/SOL
   via the Binance public API (same format as the existing data pipeline).
2. Run `run_portfolio_backtest` with Binance data and Binance fee parameters
   (`maker_fee = 0.02%, taker_fee = 0.04%` for Binance standard tier).
3. Align the sample period to match the Bybit backtest (clip to the shorter
   history where both exchanges have data).
4. Report: Sharpe, max-DD, correlation between Bybit and Binance daily P&L,
   and a Welch t-test on whether the mean return difference is significant.

### Files (research only)
- `analysis/research/research_binance_oos.py` — Binance data download, identical
  signal run, Bybit vs. Binance comparison table; writeup
  `analysis/research_binance_oos.md`.

### Falsification / acceptance bar
- **Data coverage check:** if Binance SOL perp data starts later than Bybit's,
  note the shorter SOL sample period; run the BTC/ETH analysis on the full overlap
  period.
- **Same parameters strictly:** the Binance backtest must use *identical* lookback,
  vol-target, and signal parameters as the Bybit backtest; no re-optimisation.
- **Exchange OOS bar:** Binance net Sharpe ≥ 0.80 required to confirm the edge is
  exchange-agnostic. If Binance Sharpe < 0.80 but Bybit-Binance P&L correlation
  > 0.8, the lower Sharpe is likely explained by higher fees or different microstructure
  — note this and do not refute the edge.
- **Adopt** (no strategy change): this study validates or raises a concern about
  the edge's generality; it does not modify the production strategy.

---

## Study MMM — Strategy crowding proxy: TSMOM signal vs. OI trend correlation

### Why (research grounding)
The TSMOM signal is a simple, widely-known indicator (30-day trend following).
As more market participants adopt similar momentum strategies, the signal becomes
*crowded*: many traders are simultaneously long or short the same assets.
Crowding has two consequences: (a) entry cost increases (everyone entering at the
same time drives up the fill price), (b) exit cost increases catastrophically
(everyone exits simultaneously, triggering the "momentum crash" documented by
Daniel & Moskowitz 2016).

A proxy for strategy crowding is the **correlation between the TSMOM signal and
the trend in open interest (OI)**. When the signal is long and OI is rapidly
increasing (more long positions being opened), the crowd is aligned with the signal
— crowding risk is high. When the signal is long but OI is flat or declining,
the crowd is less concentrated — crowding risk is lower.

The project has access to OI data via the Study K (OI/liquidation gate) pipeline.
Study K uses OI for cascade risk detection; this study uses OI *trend* for
crowding detection — a different mechanism.

### Hypothesis
`corr(signal[t], Δ_OI[t])` is significantly positive (> 0.3) during bull market
periods and significantly negative (< -0.3) during bear markets, confirming that
the TSMOM signal is correlated with crowd positioning. **Prior:** momentum
strategies are by construction trend-following, so OI should grow when the signal
is long (more longs being added) — the positive correlation is expected. The
question is whether *high crowding* (above-median corr×signal) predicts worse
forward returns (the crowding penalty).

### Mechanism
For each bar `t`:
- `signal[t]` = TSMOM signal direction (±1).
- `delta_oi[t]` = log(OI[t] / OI[t-24h]) (24h OI change in log-returns).
- `crowding_proxy[t] = signal[t] × delta_oi[t]` (positive when signal and OI
  trend are aligned; negative when contra-trend).

Regress `next_24h_return[t]` on `crowding_proxy[t]` with Newey-West HAC. If the
slope is significantly negative (high crowding → worse forward return), the
crowding proxy is a leading indicator of future under-performance.

Secondary: conditioned on high crowding proxy, compare to Study K's OI spike gate
— do they fire simultaneously, or are they detecting different phenomena?

### Files (research only)
- `analysis/research/research_crowding_proxy.py` — crowding proxy time series,
  regression, conditioning on OI gate vs. crowding; writeup
  `analysis/research_crowding_proxy.md`.

### Falsification / acceptance bar
- **Independence from Study K check:** partial correlation of `crowding_proxy`
  with Study K's OI spike gate flag must be < 0.5; if higher, this is just a
  restatement of Study K's gate — refute as redundant.
- **Regression significance required:** the HAC regression slope must be negative
  and significant at p < 0.10 to claim crowding predicts adverse returns. If the
  slope is positive or insignificant, refute.
- **OI data coverage:** the study requires OI data at 1h resolution; if the
  Bybit OI history in the cache covers < 12 months, flag the limited sample.
- **Adopt** (as a crowding-signal gate): only if the regression is significant,
  the effect size is ≥ 0.5% per unit of crowding proxy per 24h, and the gate
  is independent of Study K's spike detector.

## Sources (this round)
- Momentum crashes and crowding / Daniel & Moskowitz (2016, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X16300824>
- Open interest as a market indicator / practitioner (Futures magazine): <https://www.mfk.de/wp-content/uploads/2013/02/OI_and_volume_in_futures_markets.pdf>
- Cross-exchange microstructure / Makarov & Schoar (2020, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X20301064>

---

## Study NNN — Minimum viable account size (lot-size rounding impact on Sharpe)

### Why (research grounding)
The backtest assumes continuous position sizes (any fraction of a unit). But Bybit
requires discrete lot sizes: BTC minimum 0.001 BTC, ETH minimum 0.01 ETH, SOL
minimum 0.1 SOL. At small AUM, the rounding error between the continuous target
weight and the nearest achievable lot size is a significant fraction of the
intended position. For example, at $10k AUM with 33% SOL allocation ($3,333
target), SOL at $150 = 22.2 SOL target → rounds to 22 SOL ($3,300) — a 1% sizing
error. At $1k AUM ($333 target), SOL at $150 = 2.2 SOL → rounds to 2 SOL ($300)
— a 10% sizing error.

The rounding error has two effects:
1. **Signal dilution:** the realised position direction may differ from the target
   (e.g., a target weight of +0.03 rounds to 0 — the position is not taken).
2. **Vol-target miss:** the realised vol is lower than the 20% target because
   the position is smaller than intended.

There is an AUM threshold below which these rounding effects reduce the realised
Sharpe by > 0.1 — this is the **minimum viable account size** for deployment.

### Hypothesis
The minimum viable AUM (rounding degradation < 0.1 Sharpe) is approximately
$30k–$50k for the BTC/ETH/SOL book at current price levels. Below this, the
SOL sleeve (smallest price per lot) degrades most. Above $100k, the rounding
error is < 1% of any target position and the Sharpe degradation is negligible.
**Prior:** at $10k, the SOL lot-size rounding is ~5–10% of the target position;
at typical vol=20% this creates ~0.02–0.04 Sharpe degradation, but position-
missed-entirely events (target = 0.03, rounds to 0) may create larger spikes.

### Mechanism
Implement discrete rounding in the backtest position sizing: `actual_size =
round(target_size / lot_min) × lot_min` for each asset. Run the full backtest
at `AUM ∈ {5k, 10k, 20k, 30k, 50k, 75k, 100k, 200k}` USD. For each AUM level,
report the mean rounding error per position (% of target), the fraction of bars
where any sleeve is rounded to 0 (signal lost entirely), and the resulting Sharpe.
Find `AUM*` = minimum AUM where Sharpe degradation < 0.1.

Use dynamic asset prices (BTC/ETH/SOL vary by day), not fixed prices, to ensure
the rounding error at each bar reflects the actual lot/dollar ratio that day.

### Files (research only)
- `analysis/research/research_min_account_size.py` — discrete rounding in
  backtest, AUM sweep, degradation curve; writeup
  `analysis/research_min_account_size.md`.

### Falsification / acceptance bar
- **Not falsifiable** — this is a calibration study. The output is a stated
  minimum viable AUM and the degradation table.
- **Price-dynamic required:** the rounding must use daily asset prices (not
  a fixed price) since the lot/dollar ratio changes with price. Static-price
  approximation is acceptable for the summary but must be flagged.
- **Deliverable:** "The strategy is viable above $X AUM. Below $Y AUM, the SOL
  sleeve is frequently rounded to zero and Sharpe degrades by > 0.1. Minimum
  recommended capital: $Z."

---

## Study OOO — Expected drawdown recovery time (analytical + Monte Carlo)

### Why (research grounding)
After a drawdown event (flash crash, Study AA; or Study II's post-DD analysis),
the operator needs to know: "How long should I expect to wait before the portfolio
returns to its high-water mark?" This is the **expected recovery time**, a function
of the drawdown depth, the strategy's expected return, and the return variance.

For a log-normal process with drift `μ` and vol `σ`, the expected first-passage
time back to the high-water mark after a drawdown of magnitude `d` is approximately
`τ(d) = d / (μ − σ²/2)` (the reciprocal of the drift-adjusted return). For a
Sharpe of 1.35 with vol=20%, `μ ≈ Sharpe × σ = 0.27`/year, so `τ(0.20) ≈ 0.20 / 0.27 ≈ 9 months`.

But this formula assumes log-normal returns. Under the fat-tailed Student-t
distribution (kurtosis=25, from Study FF), the expected recovery time is longer
(fat tails introduce occasional large down-days that set back the recovery). The
Monte Carlo simulation (Study FF) can directly estimate the recovery time
distribution.

This is operationally critical: the operator needs to know whether a 6-month
drawdown recovery expectation is realistic or whether circuit-breaker thresholds
should be calibrated to a shorter/longer horizon.

### Mechanism
Using the fitted Student-t distribution from Study FF:
1. **Analytical estimate:** compute `τ_gauss(d)` for `d ∈ {0.05, 0.10, 0.15, 0.20, 0.30}` using the Gaussian formula.
2. **Monte Carlo estimate:** for each drawdown magnitude `d`, simulate 10,000 recovery paths starting at `−d` from the high-water mark. Record the first-passage time back to 0. Report the 25th, 50th (median), 75th, and 95th percentile of recovery time.
3. **Fat-tail inflation factor:** compute `τ_fattail(d) / τ_gauss(d)` — how much longer does recovery take under the true distribution vs. the Gaussian approximation?

Report as a table: `{drawdown_depth, τ_gauss_months, τ_median_fattail_months, τ_95pct_fattail_months}`.

### Files (research only)
- `analysis/research/research_recovery_time.py` — analytical + MC recovery time,
  fat-tail inflation factor; writeup `analysis/research_recovery_time.md`.

### Falsification / acceptance bar
- **Distribution dependency:** this study depends on Study FF's fitted Student-t
  distribution. If Study FF is not yet run, use the empirical backtest return
  distribution instead.
- **Deliverable:** a single table with recovery time quantiles for each drawdown
  level; a stated recommendation: "At the historical Sharpe, a 20% drawdown has
  a 95th-percentile recovery time of X months. Circuit breakers should be set
  with this recovery horizon in mind."
- **Cross-reference Study II:** if Study II finds post-drawdown returns are
  mean-reverting (faster recovery), the MC estimate should be compared to the
  empirical post-DD recovery data.

## Sources (this round)
- Lot-size rounding in futures trading: practitioner reference (Bybit contract specs)
- First-passage time in diffusion processes / Wald (1947): statistical sequential analysis
- Expected drawdown recovery / Magdon-Ismail, Atiya et al. (2004, Finance Research Letters): practitioner-oriented drawdown analytics

---

## Study PPP — Parametric stress scenarios (custom forward shocks)

### Why (research grounding)
Study AA replays four *specific historical* flash-crash events. But risk managers
also need to understand the strategy's behaviour under *parametric* scenarios —
user-defined shocks that may not have historical precedents. Regulatory stress
testing (Basel III, AIFMD) requires scenario analysis under extreme but plausible
events, not just historical replay.

The key parametric scenarios for the TSMOM crypto book:
1. **Correlated crash:** all three assets drop X% simultaneously within 24h.
2. **Liquidity drought:** bid-ask spreads widen to 5× normal for 48h while
   price is flat (high cost, no trend).
3. **Sustained vol spike:** realised vol doubles for 5 consecutive days, triggering
   the vol-regime overlay repeatedly.
4. **Signal flip lag:** the asset price reverses 15% in 48h but the signal does
   not flip for 5 days (stuck at the wrong direction due to the 720h trailing
   window).

These scenarios are *mechanistically interpretable* — they directly test specific
model assumptions — unlike the historical replays in Study AA. Combined, they
form a **scenario-based P&L matrix** that complements Study FF's statistical
Monte Carlo.

### Mechanism
For each scenario, define a 10-day synthetic return path that implements the
shock (using deterministic path segments, not random simulation). Run the
backtest engine on the synthetic path with all overlays (on/off). Record:
per-day P&L, position sizes, overlay triggers fired, realised vs. target vol.

For the correlated crash scenario: sweep crash magnitude `X ∈ {10%, 20%, 30%,
40%, 50%}` and report the maximum 1-day drawdown and the circuit breaker trigger
date. For the signal-flip-lag scenario: compute the maximum loss during the lag
window and report how many bars pass before the circuit breaker fires.

### Files (research only)
- `analysis/research/research_stress_scenarios.py` — synthetic path constructor,
  four scenario classes, overlay-on vs. overlay-off tables; writeup
  `analysis/research_stress_scenarios.md`.

### Falsification / acceptance bar
- **Not falsifiable** — this is a scenario analysis. The acceptance bar is
  completeness: all four scenario classes must be reported with at least 3
  magnitude levels each.
- **Circuit breaker test required:** each scenario must explicitly state whether
  the circuit breakers would fire and at what magnitude they activate. If the
  circuit breakers do not fire in the 50% correlated crash scenario, the
  thresholds are miscalibrated — flag this.
- **Deliverable:** a scenario matrix table `{scenario, magnitude, 1d_max_drawdown,
  circuit_breaker_triggered_Y/N, circuit_breaker_lag_days}` for inclusion in
  the deployment risk report.

---

## Study QQQ — Monthly Sharpe cohort stability

### Why (research grounding)
The annualised Sharpe of 1.35 is an average. But the operator experiences the
strategy month by month, not as an annual aggregate. What is the distribution
of the **monthly Sharpe ratio** (monthly return / monthly volatility)? More
practically: what fraction of months have negative P&L, and what is the worst
expected monthly drawdown at the 5th percentile?

This is different from:
- Study BB (bootstrap CI on the full-sample Sharpe): that gives uncertainty about
  the mean; this gives the *distribution* of realised monthly outcomes.
- Study FF (Monte Carlo forward simulation): that projects the cumulative P&L; this
  profiles the *cross-sectional* distribution of individual months.
- Study XX (profit factor): that's at the daily level; this is monthly.

For operator planning and LP management, the monthly distribution is the most
practically relevant risk metric: "How often will I have to explain a bad month?"

### Hypothesis
Approximately 30–35% of months are negative (consistent with a Sharpe of 1.35 and
moderate fat tails); the worst 5th-percentile month is approximately −5% to −8%;
the best 95th-percentile month is approximately +10% to +15%. These numbers set
realistic expectations for a live deployment operator. **Prior:** for a 1.35-Sharpe
strategy with 20% annual vol, the monthly vol is `0.20/√12 ≈ 5.8%`; a negative
month has approximately `Φ(−Sharpe/√12) ≈ Φ(−0.39) ≈ 35%` probability under
Gaussian. Fat tails will make the tails wider.

### Mechanism
From the backtest daily returns:
1. Aggregate to monthly returns (product of daily returns).
2. Compute the empirical distribution: mean, std, skewness, kurtosis of monthly
   returns; 5th, 25th, 50th, 75th, 95th percentiles.
3. Also compute the rolling monthly Sharpe ratio (monthly return / monthly vol)
   and its distribution over time.
4. Plot a histogram of monthly returns with the Gaussian approximation overlaid
   to visualise fat-tail effects.
5. Report the "negative month frequency" and the "worst 5th-percentile month"
   as the primary operator-facing metrics.

### Files (research only)
- `analysis/research/research_monthly_distribution.py` — monthly P&L aggregation,
  distribution analysis, Gaussian vs. empirical comparison, rolling monthly
  Sharpe; writeup `analysis/research_monthly_distribution.md`.

### Falsification / acceptance bar
- **Not falsifiable** — this is a reporting study. Acceptance bar: report all
  five quantiles and the negative-month frequency; cross-reference with Study FF
  (the MC projection should produce similar monthly statistics if the distribution
  fit is correct — assert this consistency).
- **Operator communication deliverable:** "On average, the strategy has X% negative
  months. The worst expected 1-in-20 month is approximately −Y%. Under the fat-
  tailed fitted distribution, the worst expected 1-in-20 month is −Z% (compared
  to −Y% under the Gaussian approximation)."

## Sources (this round)
- Scenario analysis in portfolio risk / Basel Committee on Banking Supervision: <https://www.bis.org/publ/bcbs128.htm>
- Monthly return distributions in trend following / Hurst, Ooi & Pedersen (AQR): practitioner reference
- Rolling Sharpe ratio and stability: practitioner reference (CFA level 3 risk management)

---

## Study RRR — Effective number of bets: P&L concentration by asset (HHI)

### Why (research grounding)
The FLAM validation (Study NN) computed the theoretical breadth as `BR = 3 × 365`.
The P&L concentration study (Study JJ) computed concentration *by day*. But neither
measures concentration **by asset** — which sleeve (BTC, ETH, or SOL) contributes
disproportionately to the total P&L.

The **Herfindahl-Hirschman Index (HHI)** applied to P&L: `HHI = sum_i (p_i)²`
where `p_i = |gross_PnL_i| / |total_gross_PnL|`. From HHI, the **effective
number of bets** (assets) is `N_eff = 1 / HHI`. If `N_eff ≈ 3`, the three assets
contribute equally and diversification is working; if `N_eff ≈ 1.2`, one sleeve
dominates and the portfolio behaves like a single-asset strategy.

This is the cross-asset complement to Study JJ (concentration by day). Together:
- Study JJ: are the best *days* concentrated? (temporal concentration)
- Study RRR: are the best *sleeves* concentrated? (cross-asset concentration)

Combined with the FLAM validation (Study NN), `N_eff` provides the *empirical*
breadth (vs. the theoretical `BR = 3` assumed in NN). If `N_eff = 1.5`, the
effective breadth in the FLAM should be revised from 3 to 1.5, revising the
FLAM-predicted Sharpe accordingly.

### Mechanism
Using the daily per-asset P&L series from the portfolio backtest:
- Compute `p_i = sum_t |PnL_i[t]| / sum_i sum_t |PnL_i[t]|` for `i ∈ {BTC, ETH, SOL}`.
- Compute `HHI = sum_i p_i²` and `N_eff = 1 / HHI`.
- Also compute the *signed* P&L share (which asset contributes most to positive
  P&L vs. which contributes most to losses).
- Compute rolling 90-day HHI to show whether concentration changes over time
  (is the 2026-YTD period more concentrated, consistent with one asset dominating?).

### Files (research only)
- `analysis/research/research_asset_hhi.py` — P&L HHI, N_eff, rolling concentration,
  signed breakdown; writeup `analysis/research_asset_hhi.md`.

### Falsification / acceptance bar
- **Not falsifiable** — reporting study. Acceptance bar: report HHI, N_eff, and
  rolling 90d HHI. Cross-reference with the FLAM study (NN) to update the effective
  breadth estimate.
- **Deliverable:** "The effective number of independent bets is N_eff = X (out of 3).
  The SOL/ETH/BTC sleeve contributes Y%/Z%/W% of absolute P&L. The FLAM-effective
  breadth should be revised from 3 to N_eff in Study NN."
- **High concentration flag:** if `N_eff < 1.5`, one asset dominates the P&L;
  the strategy is not genuinely diversified across the three assets — recommend
  investigating whether the equal-weight allocation is masking a single-asset bet.

---

## Study SSS — Rolling time-varying BTC beta attribution

### Why (research grounding)
The Session-12 quant deep-dive (memory `quant_deepdive_session12`) computed a
full-sample beta of ≈ 0 vs. BTC and Jensen alpha of 22.9%/yr. But **full-sample
beta can hide time-varying exposure**: during bull markets the strategy may be
predominantly long (high positive beta), and during bear markets predominantly
short (negative beta). If the mean is near zero but the variance of beta is high,
the strategy has significant *beta timing* — which may or may not be intentional.

A **rolling 30-day beta regression** `TSMOM_return_t ~ α + β_t × BTC_return_t`
using a rolling OLS window would:
1. Show whether beta is stable near zero or varies substantially.
2. If beta is predictably positive in bull markets, the "alpha" partially captures
   beta-timing skill, not pure momentum alpha — the Jensen alpha should be
   conditioned on the beta regime.
3. Provide a live monitoring signal: if the rolling beta starts exceeding 0.5,
   the strategy has become effectively long-only and the circuit breakers or
   vol-regime overlay should be reviewed.

This is distinct from the Session-12 full-sample analysis (static) — the
time-varying rolling regression is a dynamic diagnostic.

### Hypothesis
The rolling 30-day beta varies between −0.2 and +0.5, with mean near 0 (consistent
with the full-sample finding). The beta is *positively autocorrelated* (momentum
in the beta itself), which means the strategy occasionally spends multi-week
stretches with significant positive or negative BTC exposure. **Prior:** since
TSMOM is a trend follower on BTC/ETH/SOL, the BTC beta tracks the trend of BTC
itself — when BTC is trending up, all three signals may be simultaneously long
(high positive beta); when BTC reverses, all flip (negative beta). This is the
known "beta exposure" of momentum strategies.

### Mechanism
For each day `t`, using a 30-day rolling OLS window:
`β_t = cov(TSMOM_return[t-29:t], BTC_return[t-29:t]) / var(BTC_return[t-29:t])`.
Plot `β_t` over time. Also compute `α_t = mean(TSMOM_return[t-29:t]) − β_t × mean(BTC_return[t-29:t])`.

Report: mean β, std(β), autocorrelation of β, fraction of time |β| > 0.5,
and the rolling alpha `α_t` stability. Test whether high-β periods predict
worse subsequent strategy performance (momentum crash risk).

### Files (research only)
- `analysis/research/research_rolling_beta.py` — rolling OLS beta/alpha,
  stability metrics, high-β predictive test; writeup `analysis/research_rolling_beta.md`.

### Falsification / acceptance bar
- **Stability standard:** if std(β) < 0.15 and `fraction(|β| > 0.5) < 5%`, the
  beta is effectively stable at zero and this is a **positive finding** — the
  strategy provides genuine market-neutral alpha with negligible beta exposure.
- **Predictive test:** regress `next_30d_return` on `β_t`; if the slope is
  significantly negative (p < 0.10), high-β periods precede under-performance —
  a warning sign that should inform the circuit-breaker calibration.
- **Live monitoring integration:** if |β| > 0.5 in the rolling window is confirmed
  as a risk indicator, recommend adding `rolling_beta` to the live metrics dashboard
  (Study P's infrastructure) as an additional regime flag alongside vol and corr.

## Sources (this round)
- Herfindahl-Hirschman Index / US DoJ guidelines: practitioner reference
- Time-varying beta / Ferson & Harvey (1993): <https://www.jstor.org/stable/1831440>
- Conditional alpha and beta in momentum / Asness, Moskowitz & Pedersen (2013, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12021>

---

## Study TTT — Ledoit-Wolf covariance shrinkage for portfolio allocation

### Why (research grounding)
The HRP allocator (Study J), max-div allocator (Study Z), min-variance optimizer,
and MVO+turnover all use the **sample covariance matrix** estimated from a rolling
window of returns. For a 3-asset portfolio, the sample covariance matrix has 6
unique elements estimated from N observations; with N=720 bars and 3 assets, the
ratio N/p² is large enough that the sample estimator is consistent. However, the
estimate still has *statistical noise*, particularly for off-diagonal elements
(correlations) near the extremes (±0.8) where the sample estimator is biased
toward the boundary.

Ledoit & Wolf (2004) derived the **Oracle Approximating Shrinkage (OAS)** estimator:
`Σ_shrunk = (1−α) × Σ_sample + α × μ_avg × I` where `α` is the optimal shrinkage
coefficient (minimizes expected Frobenius-norm error) and `μ_avg × I` is the
structured target (identity scaled to the average eigenvalue). For 3 assets, the
OAS formula is analytic — no cross-validation needed. The result is a covariance
matrix that is:
1. Better-conditioned (no near-singular matrices from collinear short windows).
2. Less biased at the extremes (very high or very low correlation).

This improvement flows directly into Studies J (HRP), Z (max-div), and GGG
(adaptive switching) — they all use the covariance matrix and would benefit from
a more accurate estimator.

### Hypothesis
The Ledoit-Wolf shrunk covariance matrix reduces the out-of-sample realized
portfolio variance (vs. target) by 5–15% compared to the sample covariance matrix,
by reducing estimation error in the off-diagonal terms. The net Sharpe improvement
from using the shrunk covariance in HRP or max-div allocation should be 0.01–0.05.
**Prior:** for a 3-asset book, the OAS shrinkage coefficient α is expected to be
small (well-conditioned problem) but non-zero; the improvement in realized portfolio
vol tracking is expected to be measurable but not large.

### Mechanism
Implement `ledoit_wolf_shrinkage(returns_window)` using the OAS analytic formula
from Ledoit & Wolf (2004). Replace the sample covariance matrix in the HRP and
max-div allocators with the shrunk estimator. Run `run_portfolio_backtest` with
both estimators and compare:
- Mean and variance of the realised portfolio vol (vs. target 20%).
- Net Sharpe under each estimator.
- The shrinkage coefficient α over time (is it stable?).

### Files (research only)
- Add `ledoit_wolf_shrinkage(window)` to `analysis/portfolio_opt.py`; research
  script `analysis/research/research_lw_shrinkage.py`; writeup
  `analysis/research_lw_shrinkage.md`.

### Falsification / acceptance bar
- **Vol tracking improvement required:** realized portfolio vol standard deviation
  (vs. 20% target) must decrease with the shrunk estimator. If not, the sample
  estimator is already well-behaved for this 3-asset problem — refute as
  **unnecessary for this universe size**.
- **Net Sharpe at least neutral:** the shrunk estimator must not reduce net Sharpe
  vs. sample estimator; if it does, the structured target (identity) is a worse
  approximation than the sample.
- **Adopt** as a drop-in replacement for the sample covariance if vol tracking
  improves and net Sharpe is neutral or better.

---

## Study UUU — Signal cointegration during flash-crash periods (Study PP in stress)

### Why (research grounding)
Study PP (signal independence/cointegration) tested whether the three TSMOM
signals are driven by a common factor *across the full sample*. The full-sample
result may mask a *conditional* structure: signals that are independent in normal
periods may become cointegrated (effectively identical) during flash-crash periods,
when the common "risk-off" factor dominates all three assets simultaneously.

This is the **"diversification disappears in a crash"** hypothesis applied to
TSMOM *signals* specifically (not returns, not correlations — the signals). If the
BTC, ETH, and SOL 720h signals are all simultaneously pointing the same direction
during flash crashes, the portfolio has no cross-asset hedge at exactly the moment
when it is most needed. The effective N_eff (Study RRR) would drop to 1 during
these windows.

The analysis directly informs whether the composite regime health score (Study BBB)
should include a "signal cointegration" flag — i.e., when all three signals are
simultaneously long or short, the portfolio is most vulnerable.

### Hypothesis
During the flash-crash windows identified in Study AA (COVID, LUNA, FTX, Yen
carry unwind), the pairwise signal correlations are significantly higher than
their full-sample values (e.g., ρ > 0.8 during stress vs. ρ ≈ 0.6 full-sample).
Equivalently, `PC1_variance_explained` in Study PP's PCA analysis exceeds 90%
during crash windows vs. ~70% in the full sample. **Prior:** during crypto-wide
crashes, all assets trend together; the TSMOM signals (30-day trailing) reflect
this common trend, so cointegration during crashes is expected.

### Mechanism
Use the crash windows from Study AA (±5 days around each event). For each window:
1. Compute pairwise signal correlations: `corr(signal_BTC, signal_ETH)`,
   `corr(signal_BTC, signal_SOL)`, `corr(signal_ETH, signal_SOL)` during the window.
2. Compute the PCA: fraction of variance explained by PC1 during the window.
3. Compare to the full-sample Study PP results.

Secondary: compute the 30-day rolling pairwise signal correlation and plot it
over time; mark the crash event dates. This provides a visual "signal cointegration
timeline" for the deployment risk report.

### Files (research only)
- `analysis/research/research_stress_cointegration.py` — conditional correlation
  during crash windows, PCA variance breakdown, rolling correlation timeline;
  writeup `analysis/research_stress_cointegration.md`.

### Falsification / acceptance bar
- **Dependency on Study AA:** the crash window dates must come from Study AA.
  If Study AA is not run, use the specific dates listed in the Study AA spec.
- **Significance test:** for each crash window, report whether the window's mean
  signal correlation is significantly higher than the full-sample mean correlation
  (one-sample t-test against the full-sample mean). Bonferroni correction for
  4 events.
- **Actionable flag:** if stress-period PC1 > 90% in ≥ 3 of the 4 crash events,
  recommend adding `all_signals_same_sign` as a binary flag in the composite
  regime health score (Study BBB) — when all three signals agree on direction,
  effective N_eff = 1 and the portfolio is most vulnerable.

## Sources (this round)
- Ledoit-Wolf OAS shrinkage / Ledoit & Wolf (2004): <https://www.sciencedirect.com/science/article/pii/S0047259X03000964>
- Diversification in crisis / Longin & Solnik (2001, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00326>
- Signal cointegration in crisis (practitioner): AQR "Crashes and Collateral" (2012)

---

## Study VVV — Rolling tail-thickness ratio (CVaR / VaR) as a live risk monitor

### Why (research grounding)
The Value-at-Risk at 5% (`VaR(5%)`) and the Conditional VaR / Expected Tail Loss
at 5% (`CVaR(5%) = E[loss | loss > VaR(5%)]`) both estimate the portfolio's
tail risk. The **ratio** `τ = CVaR / VaR` measures *tail thickness beyond the
VaR threshold*: for a Gaussian distribution `τ ≈ 1.25`; for a fat-tailed
distribution (kurtosis > 3), `τ > 1.25`. The session-12 finding of kurtosis=25
implies `τ` should be substantially above 1.5.

Rolling this ratio over a 30-day window provides a **real-time tail-thickness
monitor**: when `τ` spikes (fat tails are thickening), the next drawdown is likely
to be worse than VaR alone would predict. This is the conditional tail beyond the
90th percentile — exactly what kills strategies that only monitor VaR.

The ratio complements the composite regime health score (Study BBB) by adding a
*distributional shape* flag alongside the level-based flags (vol, skewness, IC).

### Mechanism
For each rolling 30-day window of daily portfolio returns:
1. Estimate `VaR(5%)` = 5th percentile of returns (positive = loss).
2. Estimate `CVaR(5%)` = mean of returns below the 5th percentile.
3. Compute `τ = CVaR / VaR`.
4. Flag `tail_thick_flag[t] = 1` if `τ[t] > 1.5 × median(τ_rolling)` — i.e., the
   current period is unusually fat-tailed relative to the historical rolling distribution.

Report: time series of `τ`, the historical distribution of `τ`, and whether
elevated `τ` predicts worse next-30d returns (Newey-West regression).

### Files (research only)
- `analysis/research/research_tail_ratio.py` — rolling CVaR/VaR ratio, flag
  trigger, predictive regression; writeup `analysis/research_tail_ratio.md`.

### Falsification / acceptance bar
- **Full-sample τ > 1.25 required:** the full-sample `τ` must exceed the Gaussian
  benchmark of 1.25 to confirm fat-tailed behaviour. If `τ ≈ 1.25`, the returns
  are approximately Gaussian and kurtosis=25 is a single-event artefact — refute
  the fat-tail narrative.
- **Predictive regression:** if rolling `τ` predicts worse next-30d returns at
  p < 0.10 (Newey-West), flag `τ > 1.5×median` as an additional composite regime
  health score component (Study BBB).
- **Adopt as live metric:** if predictive power is confirmed, add rolling `CVaR/VaR`
  to the live metrics dashboard (Study P's infrastructure) with a notification
  threshold at `τ > 2.0`.

---

## Study WWW — Component VaR (marginal contribution to portfolio tail risk per asset)

### Why (research grounding)
The portfolio VaR overlay (risk/manager.py) monitors the *portfolio-level* VaR.
But it does not decompose how much each asset contributes to the portfolio's tail
risk. **Component VaR** (Garman 1997; Jorion 2007): the marginal contribution of
asset `i` to portfolio CVaR is `CVaR_i = w_i × ∂CVaR / ∂w_i` where the
derivative is the expected asset return conditional on the portfolio being in
its tail event. The sum `∑ CVaR_i = portfolio_CVaR` exactly.

For the TSMOM book, the component VaR decomposition answers:
- "Is SOL contributing 70% of the portfolio's tail risk despite being only 33%
  of the allocation?" → if yes, the equal-weight allocation concentrates tail risk.
- "During the 2026-YTD drawdown, which asset was driving the CVaR?" → diagnostic
  for the ongoing underperformance.

This is distinct from Study D (CVaR *sizing*, which adjusts overall portfolio
size) and Study RRR (P&L HHI, which measures total P&L concentration). Component
VaR is specifically about *tail risk* contribution, not mean P&L contribution.

### Mechanism
Using the daily return matrix `R ∈ R^{T×3}`:
1. Compute portfolio returns `r_p = w' R` (equal weights).
2. Identify tail event days: `T_tail = {t : r_p[t] < VaR(5%)}`.
3. Component CVaR: `CVaR_i = mean(R_i[T_tail]) × w_i` (the expected contribution
   of asset i on the worst 5% of portfolio days).
4. Normalise: `pct_CVaR_i = CVaR_i / portfolio_CVaR`.

Report the component CVaR percentages for: (a) full sample, (b) bull vs. bear
sub-periods, (c) the 2026-YTD window. Compare to the equal-weight allocation
(33% / 33% / 33%) to show whether tail risk is proportional to allocation.

Also compute the rolling 90-day component CVaR to show whether the allocation's
tail risk contribution is stable or shifts over time.

### Files (research only)
- `analysis/research/research_component_var.py` — component CVaR decomposition,
  per-period and rolling; writeup `analysis/research_component_var.md`.

### Falsification / acceptance bar
- **Sum check:** `∑ CVaR_i = portfolio_CVaR` must hold exactly. Assert.
- **Concentration finding:** if any single asset contributes > 50% of portfolio
  CVaR persistently (rolling 90d), the equal-weight allocation is concentrating
  tail risk — recommend using risk parity weights calibrated on CVaR contribution
  rather than vol contribution (extending Study J's HRP concept to CVaR).
- **2026-YTD attribution:** if the 2026-YTD drawdown is dominated by one asset
  (e.g., SOL > 60% of CVaR in 2026), this confirms the drawdown is
  asset-specific (not strategy-level) — flag for the deployment risk report.

## Sources (this round)
- Tail-thickness and CVaR/VaR ratio / Rockafellar & Uryasev (2002): <https://www.jstor.org/stable/2661686>
- Component VaR / Garman (1997): practitioner reference; Jorion (2007) Value at Risk
- CVaR decomposition / Tasche (2000): <https://www.risk.net/risk-magazine/technical-paper/1511348/conditional-expectation-as-quantile-derivative>

---

## Study XXX — Adjusted Sharpe Ratio (Pézier-White skewness/kurtosis correction)

### Why (research grounding)
The standard Sharpe ratio (`SR = μ / σ`) assumes normally distributed returns —
it penalises return variance symmetrically regardless of whether the variance comes
from gains or losses, and it does not penalise for fat tails or negative skewness.
For a fat-tailed distribution (kurtosis=25, skewness ≈ −0.5 from Session 12), the
Sharpe ratio *overstates* risk-adjusted performance relative to a comparable
normal-distribution strategy.

Pézier & White (2006) derived the **Adjusted Sharpe Ratio (ASR)**:
`ASR = SR × [1 + (S/6) × SR − ((K − 3)/24) × SR²]`
where `S` = skewness and `K` = excess kurtosis. The correction:
- Penalises negative skewness (ASR < SR if S < 0).
- Penalises excess kurtosis above 3 (ASR < SR if K > 3).

For TSMOM with SR=1.35, S ≈ −0.5, K=25: `ASR ≈ 1.35 × [1 + (−0.5/6) × 1.35 − (22/24) × 1.35²] ≈ 1.35 × [1 − 0.11 − 1.67] ≈ 1.35 × (−0.78) ≈ −1.05`. This would be a dramatic downward correction — suggesting the standard Sharpe dramatically overstates performance for a strategy with kurtosis=25 and negative skewness.

The ASR is reported as a standard metric in alternative asset manager reporting.
Not computing it is an oversight in the project's reporting suite.

### Hypothesis
The Adjusted Sharpe Ratio for TSMOM is substantially below the standard Sharpe (1.35),
potentially negative for extreme kurtosis values. This does **not** mean the strategy
is bad — it means the standard Sharpe is an inappropriate performance measure for
this return distribution, and the Omega/Sortino metrics (Study III) are more
appropriate. The ASR calculation will confirm whether reporting the Sharpe without
the kurtosis correction is misleading.

### Mechanism
Compute the ASR for the TSMOM backtest and all three passive benchmarks (from
Study WW). Use the full-sample skewness and excess kurtosis from the daily return
series. Also compute the ASR using the bootstrap distribution of skewness and
kurtosis (from Study BB's infrastructure) to get a CI on the ASR.

Report alongside the standard Sharpe in the five-way comparison table (Study III).

### Files (research only)
- Add `adjusted_sharpe_ratio(returns)` to `analysis/significance.py`; research
  script `analysis/research/research_adjusted_sr.py` confirming the formula and
  reporting the full backlog table; writeup `analysis/research_adjusted_sr.md`.

### Falsification / acceptance bar
- **Negative ASR flag:** if the ASR is negative (while SR > 0), report this
  explicitly and explain that it reflects the extreme kurtosis penalty, not a
  strategy failure. Recommend that the Omega ratio (Study III) be used as the
  primary performance metric instead.
- **Benchmark comparison:** the ASR must be computed for all four series (TSMOM
  + 3 benchmarks); if TSMOM's ASR rank vs. benchmarks differs from the SR rank,
  that is the key finding (different conclusions depending on which metric you use).
- **Add to significance.py:** the ASR function should be added as a utility to
  `analysis/significance.py` and documented; it should be reported alongside the
  standard Sharpe in all future backtest reports.

---

## Study YYY — HRP-to-equal-weight convex blend parameter optimisation

### Why (research grounding)
Study J (HRP allocator) found that HRP is competitive with equal-weight. Study Z
(max-div) found max-div may marginally improve on equal-weight in high-corr
regimes. None of these studies tested the intermediate case: a parametric blend
`w_blend(ρ) = ρ × w_HRP + (1−ρ) × w_equal` for `ρ ∈ [0,1]`.

In portfolio theory, blending toward equal-weight is analogous to **shrinkage
toward the grand mean** (the James-Stein estimator applied to portfolio weights).
The optimal blend minimises the out-of-sample portfolio variance. For a 3-asset
portfolio:
- ρ=0: pure equal-weight (hard to beat).
- ρ=1: pure HRP (Study J found slightly lower Sharpe).
- ρ ∈ (0, 0.5): "soft" HRP — reduces the idiosyncratic risk of HRP's weight
  estimates while keeping some diversification tilts.

The optimal blend ρ* should be determined by the correlation level: in low-corr
regimes (where HRP's tilts are most informative), higher ρ is appropriate; in
high-corr regimes (where HRP converges to equal-weight anyway), ρ* → 0.

### Hypothesis
The optimal static blend is ρ* ≈ 0.2–0.4 (tilted toward equal-weight), achieving
marginally higher net Sharpe than either extreme by combining the diversification
intuition of HRP with the stability of equal-weight. **Prior:** since HRP was found
to not significantly beat equal-weight in Study J, any blend improvement would be
small (< 0.05 Sharpe); the study is expected to confirm that ρ* ≈ 0 (equal-weight
is already near-optimal).

### Mechanism
Sweep `ρ ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0}`. For each `ρ`,
run `run_portfolio_backtest` with the blended weights at each rebalance. Report
gross Sharpe, net Sharpe, max-DD, and annualised turnover. Apply the bootstrap
CI on Sharpe (Study BB's framework) to test whether any ρ achieves significantly
higher Sharpe than ρ=0.

Bonus: test whether the optimal ρ varies with the correlation regime (high-corr
→ lower ρ, low-corr → higher ρ), as predicted by the shrinkage intuition.

### Files (research only)
- `analysis/research/research_hrp_blend.py` — blend sweep, bootstrap CI comparison,
  correlation-regime conditioned optimal ρ; writeup `analysis/research_hrp_blend.md`.

### Falsification / acceptance bar
- **If ρ*=0 is optimal:** confirm equal-weight is optimal and report this as a
  *positive finding* — the simplest possible allocation is hard to beat even
  with HRP-based tilts.
- **No significant improvement:** if no blend achieves net Sharpe ≥ equal-weight + 0.02
  (Study J's threshold), refute as **equal-weight is already near-optimal; HRP
  blend adds no value in this universe.**
- **Adopt** only if ρ* ≠ 0 significantly (p < 0.10 bootstrap test) and the blend
  consistently outperforms both extremes across sub-periods.

## Sources (this round)
- Adjusted Sharpe Ratio / Pézier & White (2006): <https://link.springer.com/article/10.1057/palgrave.jam.2240217>
- Shrinkage toward equal-weight / Jagannathan & Ma (2003): <https://onlinelibrary.wiley.com/doi/abs/10.1111/1540-6261.00580>
- HRP allocator / López de Prado (2016): <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2708678>

---

## Study AAAA — Rolling lookback parameter stability (is 720h still optimal recently?)

### Why (research grounding)
The lookback=720h was validated via DSR+PBO on the full backtest sample (memory
`overfitting_audit`, PR #162). Study U (BMA) proposed a Bayesian posterior-weighted
blend of lookbacks to handle the case where the optimal lookback drifts over time.
But before implementing BMA (which adds complexity), a simpler diagnostic is needed:
**Is the 720h lookback still optimal when evaluated on only the most recent 12 months
of data?**

The `analysis/reopt.py` walk-forward reoptimizer picks the best lookback in each
walk-forward window. Running this specifically on rolling 12-month trailing windows
would reveal whether the optimal lookback is stable (consistently 720h across all
windows) or drifting (sometimes 504h, sometimes 1008h). This is the empirical
basis for Study U's BMA: if the optimal lookback is stable, BMA reduces to fixed-
720h (no value); if it drifts, BMA provides genuine protection.

### Hypothesis
The rolling optimal lookback is 720h in ≥ 70% of trailing 12-month windows,
confirming that BMA would degenerate to fixed-720h in most periods. The 2026-YTD
period may be an exception (the current drawdown could be better explained by
a different lookback). **Prior:** the 720h lookback was validated with PBO=0.004
(very low overfitting probability); high stability is expected.

### Mechanism
For each trailing 12-month window ending at date `t`, evaluate all lookbacks in
`{168, 336, 504, 720, 1008}` on the window and pick the best by OOS Sharpe
(using an 80/20 split within the window). Record `lb*(t)`. Plot `lb*(t)` over
time. Compute the fraction of windows where `lb*(t) = 720`. Report the correlation
between `lb*(t)` and the current TSMOM Sharpe (does the optimal lookback change
when the strategy is in a drawdown?).

### Files (research only)
- `analysis/research/research_rolling_lb.py` — rolling walk-forward optimal
  lookback, stability fraction, drawdown correlation; writeup
  `analysis/research_rolling_lb.md`.

### Falsification / acceptance bar
- **Stability fraction ≥ 70% validates fixed-720h:** if `lb*(t) = 720h` in
  ≥ 70% of windows, the BMA approach (Study U) is unlikely to add value and
  the fixed-720h configuration is validated.
- **If stability fraction < 50%:** the lookback is unstable and Study U's BMA
  is strongly justified — escalate to high priority.
- **Dependency note:** the `analysis/reopt.py` walk-forward infrastructure should
  be reused directly; do not re-implement.

---

## Study BBBB — Optimal threshold calibration for the composite regime health score

### Why (research grounding)
Study BBB specified the composite regime health score (`{0,1,2,3,4}` flags) and
used a fixed threshold of `≥ 2 flags → reduce exposure`. This threshold was chosen
heuristically. The optimal threshold should minimise a loss function that weights
false alarms (reducing exposure when the market is fine = forfeited alpha) against
missed alarms (not reducing exposure before a drawdown = realised loss).

The Neyman-Pearson lemma provides the optimal binary threshold: maximise true
positive rate (detecting real drawdowns) subject to a false positive rate constraint
(e.g., ≤ 20% of bars are flagged as "warning"). For the composite health score,
this translates to finding the threshold `k*` that maximises the fraction of
drawdown depth covered by the gate while limiting the fraction of non-drawdown
bars affected.

This is the precision-recall tradeoff applied to the composite health score. It
requires Study BBB's implementation to be completed first.

### Hypothesis
The optimal threshold is `k* = 2` (consistent with the Study BBB heuristic),
yielding a precision-recall tradeoff that is approximately optimal under a 20%
false-positive constraint. **Prior:** a threshold of 1 would fire too often (near
the false-positive constraint); a threshold of 3 would miss too many genuine risk
events. 2 is the natural midpoint.

### Mechanism
**Depends on Study BBB's output.** Using the four-flag composite score time series
from Study BBB:
1. Define "true events" as drawdown periods where portfolio drawdown > 5% (from
   Study UU's event definition).
2. For each threshold `k ∈ {1, 2, 3, 4}`:
   - Compute precision = fraction of flagged periods that are true events.
   - Compute recall = fraction of true-event bars captured by the flag.
   - Compute the F1 score (`2 × precision × recall / (precision + recall)`).
3. Find `k*` = threshold with maximum F1 score.
4. Also compute the net Sharpe with the gate at each threshold (cost of false
   alarms must be factored in).

### Files (research only)
- **Depends on Study BBB.** `analysis/research/research_health_threshold.py` —
  precision/recall/F1 table, net Sharpe at each threshold; writeup
  `analysis/research_health_threshold.md`.

### Falsification / acceptance bar
- **F1 improvement vs. no gate:** the composite gate at `k*` must have F1 > the
  F1 of any individual flag component (Study BBB requirement reiterated). If not,
  the composite adds no value — refute as redundant with the best single indicator.
- **Net Sharpe at k* ≥ no-gate baseline:** even at the optimal threshold, the gate
  must not reduce net Sharpe by > 0.05. If it does, the false-alarm cost exceeds
  the drawdown-prevention benefit — refute.
- **Adopt:** if k* = 2 (the Study BBB heuristic), confirm the heuristic was correct
  and enable the composite gate with threshold 2 by default. If k* ≠ 2, update
  the Study BBB recommendation to the empirically optimal threshold.

## Sources (this round)
- Neyman-Pearson lemma / hypothesis testing: <https://en.wikipedia.org/wiki/Neyman%E2%80%93Pearson_lemma>
- Walk-forward reoptimisation (this project) / `analysis/reopt.py`: internal reference
- Precision-recall tradeoff for regime detection: practitioner reference

---

## Study CCCC — Circuit breaker false-alarm rate calibration

### Why (research grounding)
The live daemon has hardcoded circuit breakers: a daily-loss threshold that halts
trading (`live/tsmom_daemon.py`). Every time the circuit breaker fires when the
strategy is still viable (a bad day, not a structural failure), it requires manual
operator restart — a false alarm with operational cost. Too tight a threshold
(e.g., -2% daily loss) means many false alarms; too loose (e.g., -20%) means
the breaker fails to protect against genuine edge loss.

Using the daily return distribution from Study FF's fitted Student-t, the **expected
number of false alarms per year** for a given threshold is:
`false_alarm_rate = P(daily_loss > threshold) × 365`

For a well-calibrated circuit breaker, the false alarm rate should be < 1 per year
(i.e., the threshold fires only in genuine emergency conditions, not ordinary bad
days). The current threshold is set without reference to the return distribution.

### Mechanism
Using the fitted Student-t daily return distribution (Study FF) and the empirical
backtest daily return distribution:
1. For each threshold `d ∈ {1%, 2%, 3%, 4%, 5%, 7%, 10%}` (daily loss triggers):
   - False alarm rate = `P(daily_loss > d) × 365` under the distribution.
   - Also compute `P(max daily drawdown in 5 days > d)` to account for multi-day
     clustering (circuit breaker hits on day 1 but would have hit on day 2 anyway).
2. Recommend the threshold where `false_alarm_rate < 1/year` AND the circuit
   breaker still catches all four flash-crash events from Study AA within 2 days.

### Files (research only)
- `analysis/research/research_circuit_breaker.py` — false-alarm rate table,
  flash-crash catch test, recommended threshold; writeup
  `analysis/research_circuit_breaker.md`.

### Falsification / acceptance bar
- **Not falsifiable** — calibration study. Acceptance bar: produce a false-alarm
  rate table and a specific threshold recommendation that achieves < 1 false alarm
  per year while catching ≥ 3 of the 4 flash-crash events.
- **Deliverable:** "The current threshold of X% daily loss implies Y false alarms/year.
  Recommended threshold: Z% to achieve < 1 false alarm/year while maintaining catch
  rate of ≥ 75% of historical crisis events."

---

## Study DDDD — Perpetual-spot basis convergence rate as an alpha-decay indicator

### Why (research grounding)
Perpetual futures prices periodically deviate from spot prices — the "basis" or
"perp premium". Funding payments are designed to drive the perp back toward spot
every 8h. But during strong trends, the basis can remain elevated for extended
periods (positive basis in bull markets, negative in bear), reflecting persistent
directional crowding.

The **rate of basis convergence** (how quickly the perp-spot basis reverts to zero
after a spike) is a real-time indicator of market-structure health:
- **Fast convergence (basis reverts in < 24h):** the funding mechanism works;
  the market is well-arbitraged; momentum signals operate in a clean environment.
- **Slow convergence (basis persists for > 72h):** the market is crowded in one
  direction; arbitrageurs are capacity-constrained; the trend is close to exhaustion.

This is the *microstructure-level* complement to Study V (cross-exchange funding
divergence) and Study F (funding extreme gate). It adds the temporal dynamics of
the basis to the picture, not just its level.

### Hypothesis
Slow basis convergence (half-life > 48h) predicts worse strategy performance over
the next 24–72h, because persistent crowding is associated with the momentum crash
pattern (Daniel & Moskowitz 2016). **Prior:** basis convergence in crypto is fast
on average (< 8h half-life, driven by funding payments) but can be slow during
sustained trends. Slow convergence may be a genuine leading indicator.

### Mechanism
Require spot price data (BTC/ETH/SOL) from Binance Vision (1h resolution; already
available via the existing Binance downloader). For each bar `t`:
- `basis[t] = log(perp_close[t] / spot_close[t])` (in bps for display).
- Fit an AR(1) model per rolling 30-day window: `basis[t+1] = ρ × basis[t] + ε`.
- `convergence_rate[t] = 1 − ρ` (higher = faster convergence; 0 = random walk,
  1 = instant convergence).
- Half-life = `log(0.5) / log(ρ)` in hours.

Regress `next_24h_return` on `convergence_rate` and on `|basis|`. Report the
HAC slope significance. Check whether slow convergence correlates with the
crowding proxy from Study MMM (they may be measuring the same phenomenon).

### Files (research only)
- `analysis/research/research_basis_conv.py` — perp-spot basis, AR(1) half-life,
  predictive regression; writeup `analysis/research_basis_conv.md`.

### Falsification / acceptance bar
- **Data requirement:** if Binance spot 1h OHLCV is unavailable for SOL, run
  BTC/ETH only and flag.
- **Independence from Study V:** partial correlation of `convergence_rate` with
  the Study V funding divergence signal must be < 0.6.
- **Predictive regression significance:** HAC p < 0.10 for the slope of
  `convergence_rate` on `next_24h_return`. If not significant, the convergence
  rate adds no incremental information beyond what the funding level already captures.

## Sources (this round)
- Circuit breaker calibration (practitioner): Basel Committee stress testing guidelines
- Perpetual futures basis mechanics / Deribit / FTX Academy: practitioner reference
- Basis persistence and momentum crowding / Makarov & Schoar (2020, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X20301064>

---

## Study EEEE — Universe subset test: is the 3-asset book optimal?

### Why (research grounding)
The deployed strategy uses three assets: BTC, ETH, SOL. The universe-widening
study was refuted for a *broader* set of assets. But there is a separate question:
within the current 3-asset book, is each asset genuinely contributing to performance,
or is one of them a drag that would improve the book if removed?

The effective number of bets (Study RRR) and component VaR (Study WWW) provide
asset-level diagnostic metrics. But they do not directly answer: "Does the 3-asset
combination outperform every 2-asset subset?" This universe-*narrowing* test is
the inverse of universe widening and has not been done.

The natural subsets to test are:
- **BTC + ETH only** (highest market-cap assets, most liquid): removes SOL's
  higher vol and potential concentration risk.
- **BTC + SOL only** (highest vol divergence): tests whether the high-vol/low-corr
  SOL contributes diversification.
- **ETH + SOL only** (non-BTC book): tests if BTC's lower momentum alpha is
  dragging down the book.

### Hypothesis
The 3-asset combination has the highest Sharpe among all 2- and 3-asset subsets,
because each asset provides genuine diversification (consistent with Study PP's
signal independence finding and Study RRR's N_eff ≈ 2.5). **Prior:** the FLAM
(Study NN) predicts `Sharpe ∝ √N`, so 3 assets should beat any 2-asset subset
by a factor of `√3/√2 ≈ 1.22`. The question is whether any specific 2-asset
combination beats the 3-asset book due to better pairwise correlation structure.

### Mechanism
Run `run_portfolio_backtest` for each subset: {BTC,ETH,SOL}, {BTC,ETH},
{BTC,SOL}, {ETH,SOL}. For each, use equal-weight within the subset. Compare
Sharpe, max-DD, and net Sharpe (accounting for the different number of positions
and therefore different total transaction costs).

Also compute the bootstrap CI (Study BB) on the Sharpe difference between the
3-asset book and the best-performing 2-asset subset to test whether the difference
is statistically significant.

### Files (research only)
- `analysis/research/research_universe_subset.py` — four-way backtest comparison,
  bootstrap CI on Sharpe difference; writeup `analysis/research_universe_subset.md`.

### Falsification / acceptance bar
- **If any 2-asset subset beats 3-asset by ≥ 0.10 Sharpe at 68% CI:** the third
  asset is a drag; escalate as a universe revision finding and specify which asset
  to drop.
- **If 3-asset book dominates (expected):** report this as a positive finding —
  all three assets contribute and the universe selection is validated.
- **Adopt:** no change if the 3-asset book is optimal; if a 2-asset subset beats
  it, the study would initiate a universe revision proposal (separate from the
  refuted universe-widening studies).

---

## Study FFFF — Hourly vs. daily OHLCV resolution: are hourly bars necessary?

### Why (research grounding)
The backtest engine and data pipeline use **1-hour OHLCV** bars. This requires
24× more data than daily bars, 24× more storage, and 24× more computation per
backtest run. For the deployed signal (720h = 30 daily bars):

- **Signal computation:** `sign(sum_h log_return_h)` over 720 hours ≡ `sign(sum_d log_return_d)` over 30 daily bars (for a pure close-to-close signal). *Identical.*
- **Vol estimation:** `std(log_return_h) × √24` vs. `std(log_return_d)`. Different — the 24-hour aggregation loses intraday vol information (vol is not constant within a day). The Rogers-Satchell estimator (Study ZZ) uses high/low/open/close within each bar, but if bars are 24h, intraday extremes are captured in the daily high and low.
- **Rebalance simulation:** if rebalancing is done daily (once per 24 bars at hourly resolution), switching to daily bars only changes when the cost is applied — the same cost.

The hypothesis is that daily OHLCV bars with OHLC vol estimation (Rogers-Satchell)
are a sufficient resolution for the backtest, and the hourly resolution is
unnecessary overhead. If true, the backtest could run 24× faster.

### Hypothesis
The daily-bar backtest (with OHLC vol from Rogers-Satchell) produces a Sharpe
within 0.05 of the hourly-bar backtest, confirming that hourly resolution is not
necessary for this strategy's signal and risk estimation. **Prior:** the 720h
signal is a 30-day trailing return signal; at 24h resolution, the marginal
information from each hour is 1/720 of the total — small. The vol estimation
difference is more significant (daily bars miss intraday spikes) but the OHLC
estimator partially compensates.

### Mechanism
Run the full portfolio backtest using daily OHLCV bars (aggregated from the hourly
cache: daily high = max(hourly high), daily low = min(hourly low), daily close =
last hourly close, daily volume = sum). Use the Rogers-Satchell vol estimator
on daily bars (from Study ZZ). Compare: gross Sharpe, net Sharpe, max-DD,
lookback (30 daily bars = 720h), and the per-run compute time.

### Files (research only)
- `analysis/research/research_daily_vs_hourly.py` — daily aggregation from hourly
  cache, parallel backtest runs, comparison table; writeup
  `analysis/research_daily_vs_hourly.md`.

### Falsification / acceptance bar
- **Sharpe within 0.05:** if the daily-bar Sharpe is within 0.05 of the hourly-bar
  Sharpe, conclude that hourly resolution is unnecessary for this strategy and
  recommend switching the backtest to daily OHLCV for research efficiency.
- **Max-DD within 2 percentage points:** the drawdown profile must also match; if
  daily bars significantly under/over-estimate drawdowns, the vol estimator is
  inadequate at daily resolution.
- **Adopt (backtest efficiency):** if the resolution is equivalent, downgrade the
  backtest to daily resolution for all future research studies (the live daemon
  continues using hourly for execution precision). This does not change the
  production system.

## Sources (this round)
- Universe selection and narrowing / Grinold & Kahn (Active Portfolio Management): practitioner reference
- Temporal aggregation and volatility estimation / Barndorff-Nielsen & Shephard (2002): <https://www.jstor.org/stable/3088799>
- Rogers-Satchell (1991) daily OHLC vol estimator: cited in Study ZZ

---

## Study GGGG — TSMOM correlation with traditional asset classes

### Why (research grounding)
All comparisons in this project are within crypto: TSMOM vs. passive crypto
benchmarks (Study WW), TSMOM vs. individual sleeves. But for an operator who holds
a diversified portfolio, the more important question is: **does TSMOM provide
diversification benefit in a traditional portfolio of equities, bonds, and gold?**

If TSMOM returns are uncorrelated with S&P 500 (SPY), US bonds (TLT), and gold (GLD),
then TSMOM is a genuine diversifier for a traditional portfolio — it adds alpha
without adding correlated drawdown risk. If TSMOM is highly correlated with equity
markets (as crypto has been since 2021 due to institutional adoption), the
diversification benefit is overstated in any crypto-only analysis.

The Session-12 quant deep-dive showed TSMOM has ~0 BTC beta. But BTC itself has
a correlation with equity markets of approximately 0.3–0.5 since 2020. The
correlation of TSMOM returns with SPY/TLT/GLD has never been computed in this
project.

### Hypothesis
TSMOM returns have low correlation (ρ < 0.2) with SPY, TLT, and GLD in the
full sample, primarily because the strategy's short periods offset the long
periods' positive equity correlation. However, during the 2022–2023 crypto bear
market (when BTC correlated highly with equities), TSMOM may have had temporarily
higher SPY correlation. **Prior:** long/short momentum strategies tend to have
lower traditional-asset correlation than long-only crypto.

### Mechanism
Download daily returns for SPY, TLT, and GLD from a public data source (Yahoo
Finance API or FRED). Align with the TSMOM daily portfolio return series.
Compute: Pearson correlation, Spearman correlation, and conditional correlation
(in bull vs. bear equity markets: SPY positive/negative trailing 30d return).
Report as a 3×2 table (3 traditional assets × 2 equity regimes) with Newey-West
HAC-adjusted standard errors.

Bonus: compute the Sharpe-diversification ratio: if an equal-weight portfolio of
50% TSMOM + 50% SPY improves the Sharpe ratio vs. 100% SPY, TSMOM provides
genuine portfolio-level diversification.

### Files (research only)
- `analysis/research/research_traditional_corr.py` — SPY/TLT/GLD download and
  alignment, correlation table, diversification ratio; writeup
  `analysis/research_traditional_corr.md`.

### Falsification / acceptance bar
- **Not falsifiable** — reporting study. Acceptance bar: report all correlations
  with standard errors; state whether the diversification ratio is > 1.0 (benefit
  exists) or ≤ 1.0 (no diversification benefit vs. pure SPY).
- **Public data source required:** use only public, freely available price data
  (Yahoo Finance, FRED); do not require any new API keys or paid data services.
- **Conditional correlation required:** the full-sample correlation is less
  informative than the equity-bear-market conditional correlation (the period
  when diversification is most needed) — both must be reported.

---

## Study HHHH — Per-lookback Sharpe stability (coefficient of variation analysis)

### Why (research grounding)
The BMA approach (Study U) weights lookbacks by their *mean sequential P&L
likelihood* — essentially by their mean Sharpe. But two lookbacks with identical
mean Sharpe can have very different *Sharpe stability*: one may consistently
achieve Sharpe 0.8 every quarter, while the other alternates between +2.0 and
-0.5. For risk management, the consistent one is preferable — it deserves higher
BMA weight.

The **coefficient of variation (CoV)** of the rolling Sharpe across sub-periods
measures this instability: `CoV = std(Sharpe_sub) / mean(Sharpe_sub)`. A low CoV
indicates consistent performance; a high CoV indicates erratic performance.
Combining mean Sharpe and CoV into a weight criterion (e.g.,
`weight ∝ mean_Sharpe / CoV`) would produce a BMA that prefers stable lookbacks.

This extends Study U's BMA framework with a risk-adjusted weighting criterion
that has not been specified in the original Study U spec.

### Hypothesis
The 720h lookback has the lowest CoV among the five lookback candidates
({168, 336, 504, 720, 1008}), confirming it is not only the highest Sharpe but
also the most stable. The 168h lookback has the highest CoV (most erratic due
to very short-window momentum's sensitivity to noise). **Prior:** short-window
momentum in crypto is known to be noisy; the 720h lookback's PBO=0.004 suggests
it is stable.

### Mechanism
For each lookback `lb ∈ {168, 336, 504, 720, 1008}`:
1. Run the standalone backtest (`run_backtest`, single-asset SOL for comparability).
2. Compute rolling 90-day Sharpe: `SR_90d[t] = mean(returns_90d[t]) / std(returns_90d[t]) × √252`.
3. Compute `CoV_lb = std(SR_90d) / mean(SR_90d)` over the full backtest period.
4. Also compute Sharpe in each calendar year (2021–2025) as a cross-year CoV.

Report a table: `{lb, mean_SR, std_SR, CoV, best_year_SR, worst_year_SR}`. Identify
the optimal weight `w_lb ∝ mean_SR / CoV` and compare to Study U's likelihood-
based BMA weight.

### Files (research only)
- `analysis/research/research_lb_stability.py` — per-lookback rolling Sharpe,
  CoV, annual Sharpe, comparison to BMA weight; writeup
  `analysis/research_lb_stability.md`.

### Falsification / acceptance bar
- **720h must have lowest CoV:** if any other lookback has lower CoV AND higher
  mean Sharpe than 720h, it should be the primary lookback — escalate as a
  lookback selection finding.
- **CoV-weighted BMA comparison:** report the OOS performance of the CoV-weighted
  BMA vs. the likelihood-weighted BMA (Study U). If CoV weighting doesn't improve
  OOS performance, the mean-only BMA from Study U is sufficient.
- **Adopt as Study U extension:** if CoV-weighted BMA outperforms likelihood-only
  BMA by ≥ 0.03 Sharpe, recommend updating Study U's BMA weight formula to
  include the CoV penalty.

## Sources (this round)
- Crypto correlation with equities / Corbet, Meegan & Larkin (2018): <https://www.sciencedirect.com/science/article/pii/S1544612317303549>
- Sharpe ratio stability / Opdyke (2007): <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=985264>
- Coefficient of variation as a risk measure: practitioner reference (Sharpe stability)

---

## Study IIII — Position-level stop-loss calibration

### Why (research grounding)
The live daemon's risk management uses portfolio-level circuit breakers that halt
all trading when the *portfolio* exceeds a loss threshold. Study CCCC calibrated
these thresholds at the portfolio level. But a **position-level stop-loss** — one
that closes a *single position* when it exceeds a loss threshold since entry —
provides finer-grained risk control:

- Stops a single losing trade without halting the entire strategy.
- Allows the other positions (BTC, ETH, SOL) to continue operating.
- Prevents large single-asset losses (e.g., SOL cascading independently).

The tradeoff: position stops fire more often (per-position false alarm rate is
higher than per-portfolio) and "sell low" before the signal has time to recover.
Study A (ATR trailing stop) addressed one form of stop-loss. This study specifically
targets **fixed-percentage entry-to-exit stops** (e.g., close if position is −5%
since entry), which are simpler to implement and calibrate.

### Hypothesis
A position stop of −7% since entry reduces the per-position max loss while firing
< 15 times per year per asset (acceptable false-alarm rate). The net Sharpe with
stops enabled is ≥ no-stop baseline −0.05 (the alpha cost of false stops is bounded).
**Prior:** position stops are generally harmful for momentum strategies (they
force selling at the beginning of continuation moves); the study is expected to
show that stops degrade Sharpe, confirming that the portfolio-level circuit breakers
(Study CCCC) are the appropriate risk management tool.

### Mechanism
Add a `position_stop_pct` parameter to the backtest engine. At each bar, if
any position's unrealised P&L since entry < `−stop_pct`, close the position
and set `in_position[asset] = False` until the next rebalance trigger. Sweep
`stop_pct ∈ {3%, 5%, 7%, 10%, 15%, 20%}`. Compare gross Sharpe, net Sharpe,
max-DD, and stop-trigger frequency (false alarms per asset per year) for each
stop level.

Also compute the stop-trigger rate conditioned on whether the position eventually
recovers (was the stop a true save or a premature exit?).

### Files (research only)
- `analysis/research/research_pos_stop.py` — stop-loss sweep in backtest,
  false-alarm rate, recovery-after-stop analysis; writeup
  `analysis/research_pos_stop.md`.

### Falsification / acceptance bar
- **Expected outcome:** stops at any level are expected to reduce net Sharpe
  vs. no-stop. If this is confirmed, report as **stops harm momentum strategies
  — portfolio circuit breakers are preferred**. Document the specific Sharpe cost
  as a function of stop level for the deployment risk report.
- **Exception:** if stops at any level improve net Sharpe by ≥ 0.05, adopt at
  that level as a default-on feature.

---

## Study JJJJ — TSMOM + short-term mean-reversion blend (partial momentum-crash hedge)

### Why (research grounding)
The momentum crash literature (Daniel & Moskowitz 2016) documents that momentum
strategies suffer severe losses when strongly-trending assets reverse abruptly.
The crash is caused by "crowded momentum" — too many investors are long the winners
simultaneously. A **partial mean-reversion hedge** — blending a small weight of a
short-term mean-reversion signal into the TSMOM position — would offset some
crash exposure at the cost of small ongoing momentum dilution.

The proposed mean-reversion component: `signal_mr = −sign(return_24h_t)`
(fade the 24-hour return — if the asset is up today, lean slightly short
for tomorrow). This is the opposite of the TSMOM signal at the 24h horizon.
Blend: `signal_combo = (1−α) × signal_tsmom + α × signal_mr` for `α ∈ {0.05, 0.10, 0.15, 0.20}`.

This is distinct from all prior studies:
- Study H (Donchian): uses a confirming trend signal, not a contrarian.
- Study G (meta-labeling): uses ML to size, not a signal blend.
- The long-short study (refuted): was a full momentum strategy with cross-sectional
  allocation, not a partial hedge.

### Hypothesis
A 10% mean-reversion blend (`α = 0.10`) reduces max drawdown during momentum
crashes by ≥ 5 percentage points while reducing gross Sharpe by < 0.1, yielding
a net Sharpe improvement if crash mitigation is valued. **Prior:** short-term
mean-reversion is a documented effect in crypto (skip-momentum finding from
session-8, memory: `tsmom_signal_enhancements`, R5 showed skip-momentum was
*harmful* — meaning crypto IS continuation, not mean-reverting at the 1h skip).
The 24h mean-reversion blend may also be harmful if crypto is continuation at
24h. Refutation is the expected outcome; this is a targeted confirmation that
the mean-reversion hedge doesn't work at any α.

### Mechanism
For each `α ∈ {0.0, 0.05, 0.10, 0.15, 0.20}`: compute `signal_combo[t]` as the
weighted blend of the 720h TSMOM signal and the negative of the 24h return sign.
Run the full portfolio backtest. Report gross Sharpe, net Sharpe, max-DD, and the
correlation between `signal_combo` and `signal_tsmom` (to verify the blend is
actually different, not perfectly correlated).

### Files (research only)
- `analysis/research/research_mr_hedge.py` — blend parameter sweep, crash-period
  performance, signal correlation; writeup `analysis/research_mr_hedge.md`.

### Falsification / acceptance bar
- **Continuity check:** if `corr(signal_combo(α=0.1), signal_tsmom) > 0.97`,
  the 24h mean-reversion is so uncorrelated with the 720h signal that blending
  adds effectively no alpha or hedge — refute.
- **Crash mitigation required for adoption:** the blend is only worth adopting if
  max-DD in the flash-crash periods (Study AA) is reduced by ≥ 5 pp for at least
  2 of the 4 events, AND net Sharpe is not reduced by > 0.05.
- **Prior study cross-reference:** explicitly state how this differs from the
  refuted skip-momentum study (R5 used 1h/24h skip; this uses a blend, not a skip)
  and from the no-trade band (R14).

## Sources (this round)
- Position stop-losses in momentum / Chan (2009) Quantitative Trading: practitioner reference
- Mean-reversion vs. momentum blending / Jegadeesh & Titman (1993, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1993.tb04702.x>
- Momentum crash hedging / Daniel & Moskowitz (2016, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X16300824>

---

## Study KKKK — Continuous carry-adjusted position sizing

### Why (research grounding)
Study F (sustained-funding-extreme gate) and Study V (cross-exchange funding
divergence) both treat funding as a *binary* gate trigger. Study MM decomposes
carry into its P&L contribution. But none of these treats carry as a *continuous
cost* to be optimised against the momentum edge.

The per-position expected net return is: `E[r_net] = E[r_mom] − carry_cost` where
`carry_cost = funding_rate_8h × 3 × position_size` (three 8-hour payments per day)
and `E[r_mom] = signal_strength × vol / √252` (Grinold's FLAM-based edge estimate).

When `carry_cost > E[r_mom]`, the position is expected to be net-negative and
should be reduced (not necessarily zeroed — the position still has option value
if the trend accelerates). The **carry-adjusted sizing rule**: `position_size =
max(0, w_vol_target × (1 − λ × carry_cost / E[r_mom]))` where `λ` calibrates
the aggressiveness of the carry penalty (0 = no adjustment, 1 = full carry
neutralization).

### Hypothesis
A moderate carry penalty (`λ = 0.5`) improves net Sharpe by 0.03–0.08 during
periods of sustained positive funding (when the strategy is long and paying
funding), without meaningfully reducing gross Sharpe. **Prior:** the funding carry
study (refuted as standalone) showed funding alone is not predictive; but as a
*sizing modifier* for an existing momentum signal, the carry penalty may reduce
unnecessary risk-taking when both edge and carry are working against the position.

### Mechanism
For each bar, compute `carry_cost_annualized` = funding_rate × 3 × 365 (annualized).
Compute `edge_annualized` = `Sharpe_720h × realized_vol_720h` (trailing estimate
using the formula above). Compute the carry-adjusted scaling factor:
`scale = max(0.1, 1 − λ × carry_cost / edge)`. Apply to the vol-targeted weight.
Sweep `λ ∈ {0.0, 0.25, 0.5, 1.0, 2.0}`. Report net Sharpe for each λ.

### Files (research only)
- `analysis/research/research_carry_adjusted_sizing.py` — carry-cost computation,
  carry-adjusted weight, λ sweep, net Sharpe comparison; writeup
  `analysis/research_carry_adjusted_sizing.md`.

### Falsification / acceptance bar
- **Edge estimate quality:** the edge estimate `Sharpe × vol` must be computed
  from *in-sample* trailing data (not look-ahead). Verify by reversing the time
  series and checking the estimate changes.
- **Net Sharpe improvement required:** at least one `λ > 0` must achieve net
  Sharpe ≥ baseline (λ=0) + 0.03 under purged OOS. If not, carry-adjusted sizing
  adds no value over the binary gates — refute.
- **Avoid over-penalising:** the minimum scaling factor must be bounded above zero
  (0.1 is the floor in the mechanism above) to prevent the adjustment from fully
  zeroing positions that the momentum signal still supports.

---

## Study LLLL — Kelly fraction efficiency: deployed sizing vs. theoretical optimal

### Why (research grounding)
The Kelly criterion states that the optimal fraction of capital to risk is
`f* = (μ − r_f) / σ²` for a log-normal return process (Gaussian Kelly). For the
TSMOM strategy with `μ = Sharpe × σ = 1.35 × 0.20 = 0.27`/year and `σ = 0.20`:
`f* = 0.27 / (0.20)² = 6.75×` — the Kelly-optimal leverage is 6.75× the capital.

This is wildly aggressive. Half-Kelly is 3.4× — still aggressive. The portfolio
construction study (PR #30) found half-Kelly over-levers. The deployed vol-targeting
at 20% with a typical market vol of 60–80% implies:
`gross_leverage = 20% / 60% ≈ 0.33×` — only 5% of Kelly!

So the deployed strategy is running at approximately **5% of the theoretical Kelly
fraction**. Is this the right amount of de-risking? The Kelly efficiency ratio
`f_deployed / f_Kelly` measures how aggressively the strategy is positioned
relative to theory. A ratio of 5% (as estimated above) implies the operator is
far more risk-averse than Kelly-optimal — which is rational given fat tails, but
the *calibration* of this conservatism has never been explicitly discussed.

### Hypothesis
The deployed vol-targeting at 20% corresponds to approximately 5–10% of the
theoretical Kelly fraction. This degree of conservatism is rational given the
kurtosis=25 distribution (fat tails increase the optimal discount from full Kelly
significantly). The "correct" Kelly for fat-tailed distributions (the "Kelly
with drawdown constraint") is much more conservative than Gaussian Kelly. **Prior:**
for kurtosis=25, the Kelly discount factor should be approximately `1 / (1 + κ/4) ≈ 1/7.25`
— so full Gaussian Kelly × 0.14 ≈ 0.14 × 6.75 = 0.94× leverage. The deployed
0.33× leverage is within the range of rational conservatism.

### Mechanism
1. Compute Gaussian Kelly fraction `f_gauss = Sharpe / σ` from the backtest.
2. Compute fat-tail-adjusted Kelly fraction `f_adj = f_gauss × 1 / (1 + (κ−3)/4)`
   (a first-order correction for excess kurtosis).
3. Compute the implied deployed leverage from the vol-target: `f_deployed = target_vol / mean_asset_vol`.
4. Compute the Kelly efficiency ratio: `KER = f_deployed / f_adj`.
5. Report all three quantities and the implied "optimal target_vol" under the fat-
   tail-adjusted Kelly: `target_vol_kelly = f_adj × mean_asset_vol`.

### Files (research only)
- `analysis/research/research_kelly_efficiency.py` — Kelly fraction calculation,
  fat-tail correction, KER; writeup `analysis/research_kelly_efficiency.md`.

### Falsification / acceptance bar
- **Not falsifiable** — calibration and diagnostic study. The acceptance bar:
  report the KER and compare the implied `target_vol_kelly` to the deployed 20%.
  If `target_vol_kelly > 30%`, the strategy is significantly under-leveraged and
  there is a case for Study HH's vol-target sweep at higher levels. If
  `target_vol_kelly < 15%`, the deployed 20% is already above the conservative
  fat-tail Kelly and the strategy may be slightly over-leveraged.
- **Deliverable:** a single paragraph in the deployment risk report: "The strategy
  is deployed at X% of the fat-tail-adjusted Kelly optimal leverage. This implies
  a `target_vol_kelly` of Y%, vs. the deployed 20%."

## Sources (this round)
- Kelly criterion / Kelly (1956, Bell System Technical Journal): <https://www.science.org/doi/10.1126/science.7.5.3391>
- Fat-tail Kelly adjustment / MacLean, Thorp & Ziemba (2011) The Kelly Capital Growth Investment Criterion: practitioner reference
- Carry-adjusted momentum sizing / Koijen et al. (2018, JFE): <https://www.sciencedirect.com/science/article/pii/S0304405X18300807>

---

## Study MMMM — Exchange fee tier optimization (VIP tier impact on net Sharpe)

### Why (research grounding)
Bybit uses a volume-tiered fee schedule: higher 30-day trading volume → lower
maker and taker fees. The study KKK (cost decomposition) found exchange fees are
likely the largest cost component. If the strategy could achieve VIP1 or VIP2 tier
by trading sufficient volume, the fee reduction would directly improve the net Sharpe.

**Bybit fee tiers (approximate, 2024):**
| Tier | Maker Fee | Taker Fee | 30d volume threshold |
|---|---|---|---|
| Standard | 0.020% | 0.055% | — |
| VIP1 | 0.016% | 0.040% | $1M |
| VIP2 | 0.012% | 0.035% | $5M |
| VIP3 | 0.008% | 0.030% | $10M |

At the current AUM ($100k), the monthly trading volume is approximately:
`AUM × 365/12 × 2 × 3 assets ≈ $100k × 60 rebalances/year × 2 (round-trip) / 12 ≈ $1M/month`.
This puts the strategy at approximately VIP1 tier — but only if the AUM is $100k.
At $50k AUM, the volume may not reach VIP1.

This study computes: what AUM is needed to reach each VIP tier, and what is the
net Sharpe improvement at each tier?

### Mechanism
1. Compute monthly trading volume as a function of AUM: `vol_monthly = AUM × turnover_monthly`.
   Turnover rate from the backtest: `annualised_turnover / 12 / 3_assets × 2 (round-trip)`.
2. Find the AUM threshold for each VIP tier: `AUM_vip1 = $1M / turnover_monthly`.
3. Run Study TT's cost sensitivity for each fee schedule.
4. Report: the AUM threshold for each tier, the net Sharpe at each tier, and
   the Sharpe improvement from Standard to VIP3.

### Files (research only)
- `analysis/research/research_fee_tiers.py` — volume computation, tier thresholds,
  net Sharpe by tier; writeup `analysis/research_fee_tiers.md`.

### Falsification / acceptance bar
- **Not falsifiable** — computation study. Acceptance bar: produce a table of
  `{VIP_tier, AUM_threshold, net_Sharpe, Sharpe_improvement_vs_standard}` with
  an explicit recommendation: "Recommend targeting [tier] once AUM exceeds $X."
- **Fee schedule verification:** the exact fee schedule must be verified against
  the current Bybit fee documentation at the time of the study; the study must
  note that fee schedules change over time.
- **Deliverable:** "Achieving VIP[N] status requires $X AUM. The net Sharpe
  improvement from Standard to VIP[N] is +Y Sharpe points."

---

## Study NNNN — Synthetic return perturbation stress test

### Why (research grounding)
The Monte Carlo simulation (Study FF) generates *new* return paths from the fitted
distribution. A complementary test is to **perturb the existing backtest returns**
by small amounts and observe how the Sharpe changes. This answers: "How sensitive
is the reported Sharpe to the exact observed returns?"

Specifically, adding i.i.d. Gaussian noise `ε ~ N(0, σ_noise)` to each daily return
and recomputing the Sharpe tells us whether the backtest result is robust to small
data perturbations. If the Sharpe drops by 0.3 when σ_noise = 0.5% (half the daily
vol), the result is fragile; if it remains stable, the result is robust.

This is the "Sharpe robustness to observation noise" test — relevant because:
1. The observed returns contain microstructure noise (the actual returns would be
   slightly different on any given day due to bid-ask bounce).
2. It provides a simple, fast alternative to the full bootstrap (Study BB) for
   quick robustness checks.

### Mechanism
For N ∈ {100, 500, 1000} noise-injection iterations: add i.i.d. `N(0, σ_noise)`
noise to each daily return, recompute the portfolio Sharpe. Sweep
`σ_noise ∈ {0.1%, 0.2%, 0.5%, 1.0%, 2.0%}` (expressed as daily vol). Report the
distribution of perturbed Sharpe values for each σ_noise level. Compute the
"robustness" = fraction of noise trials where the perturbed Sharpe remains > 1.0.

Also compute the "sensitivity coefficient" `dSR/dσ_noise` at σ_noise = 0, which
quantifies the marginal sensitivity of the reported Sharpe to observation noise.

### Files (research only)
- `analysis/research/research_return_perturbation.py` — noise injection loop,
  robustness fraction, sensitivity coefficient; writeup
  `analysis/research_return_perturbation.md`.

### Falsification / acceptance bar
- **Robustness threshold:** at σ_noise = 0.5% (which is ≈ 2.5% of the daily vol),
  the fraction of trials with Sharpe > 1.0 must be ≥ 80% to claim the result is
  robust to observation noise. If < 80%, the Sharpe is noise-sensitive and the
  true Sharpe may be materially lower than 1.35.
- **Not an independent test:** the perturbation test is a complement to Study BB
  (bootstrap CI), not a replacement. If the bootstrap CI already shows the lower
  bound is > 0.5, the perturbation test is expected to confirm robustness.
- **Deliverable:** "At σ_noise = 0.5%, X% of trials maintain Sharpe > 1.0. The
  Sharpe is [robust/sensitive] to observation noise at this level."

## Sources (this round)
- Bybit fee schedule: practitioner reference (Bybit.com/en/fee)
- Return perturbation robustness / practitioner: systematic trading robustness testing
- Sensitivity analysis for backtests / Sullivan, Timmermann & White (1999, JF): <https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00228>

---

## Study OOOO — Cross-split OOS Sharpe robustness (validation methodology sensitivity)

### Why (research grounding)
All prior OOS validation in this project uses a single split methodology
(CPCV / purged cross-validation, Study O). But the *specific choice of validation
split* affects the OOS Sharpe estimate. Different equally-reasonable splits — by
calendar year, by bull/bear cycle, by odd/even year, or by random 80/20 blocks —
would each produce a different OOS Sharpe. The distribution of OOS Sharpe across
N different splits measures the **robustness of the OOS result to the validation
methodology**.

If all 10 different reasonable splits produce OOS Sharpe > 0.8, the result is
robust; if some splits produce Sharpe < 0 and others > 1.5, the OOS result is
validation-methodology-dependent and less trustworthy.

This is a meta-validation study: it doesn't test the strategy's alpha but the
*reliability* of the validation methodology. Bailey & López de Prado (2017)
note that the choice of validation split is itself a form of model selection bias
if only the best split is reported.

### Mechanism
Define 10 validation splits:
1. 80/20 (first 80% train, last 20% test) — the standard.
2. 70/30 (first 70% train, last 30% test).
3. 2020–2022 train / 2023–2025 test.
4. 2021–2023 train / 2024–2025 test.
5. Odd years (2021, 2023, 2025) test / even years train.
6. Bull phases test (periods with BTC > 200d MA) / rest train.
7. Bear phases test (periods with BTC < 200d MA) / rest train.
8. Random 80/20 (random block assignment, fixed seed 42).
9. 5-fold purged CV (Study O's CPCV) — the reference.
10. Walk-forward with 6-month OOS windows.

For each split: compute the OOS Sharpe on the test set. Report the distribution
of OOS Sharpe values across all 10 splits.

### Files (research only)
- `analysis/research/research_split_robustness.py` — 10-split OOS computation,
  Sharpe distribution; writeup `analysis/research_split_robustness.md`.

### Falsification / acceptance bar
- **Robustness standard:** if ≥ 8 of 10 splits produce OOS Sharpe > 0.5, the
  result is robust to validation methodology. If < 6 splits produce Sharpe > 0.5,
  the OOS result is methodology-sensitive — escalate as a finding.
- **Bull/bear split comparison:** the most important sub-test is whether the
  bull-phase OOS and bear-phase OOS Sharpe are both significantly positive. If
  only bull-phase is positive, the strategy is a bull-market alpha that doesn't
  hold in bears — a critical finding.
- **Deliverable:** "The strategy achieves OOS Sharpe > 0.5 in X of 10 reasonable
  validation splits. The most pessimistic split (bear-phase test) gives Sharpe Y."

---

## Study PPPP — Position netting across rebalance legs (execution cost reduction)

### Why (research grounding)
At each daily rebalance, the daemon executes three to six order legs (buy/sell per
asset). If the strategy wants to increase BTC (+$500) and decrease SOL (−$500),
the cash flows net to zero — but the current implementation may execute both legs
independently (two market/maker orders instead of one). On a gross-exposure-
neutral rebalance (total long $ roughly unchanged), netting legs would:

1. Reduce the number of orders from N to N − k (where k is the number of
   offsetting pairs).
2. Reduce total trading volume and therefore fees: if a $500 SOL sell funds a
   $500 BTC buy, only $500 of volume is generated (not $1,000).
3. Reduce the risk of partial execution (fewer orders to track and fill).

The Project already has a maker-first execution path (PR #120) and urgency-based
switching (Study CC). Position netting is a *pre-execution* optimization that
reduces the number of orders before routing to the exchange.

### Hypothesis
On ≈ 40–60% of daily rebalances, at least one leg pair can be netted (the total
rebalance includes both buys and sells), reducing the total trading volume by
15–30% and improving net Sharpe by 0.02–0.06 (at the cost of potentially
slightly worse fill prices if the netted orders compete for liquidity in a
different order than independent execution). **Prior:** on pure signal-flip days
(all three positions flip direction), there is no netting opportunity (all three
are either all buys or all sells). On vol-targeting rebalances (proportional
adjustments), some legs will be buys and some sells.

### Mechanism
For each backtest rebalance bar, compute the order sizes per asset: `delta_i = target_i − current_i`.
If `delta_BTC > 0` and `delta_SOL < 0`, the BTC purchase can be funded by the SOL
sale — one order per pair nets to `max(|delta_BTC|, |delta_SOL|)` with the
remainder as a residual order for the larger leg.

Apply the netting logic in the backtest cost model: count the netted legs as
fewer orders, reducing total fee cost by `min(|delta_i|, |delta_j|) × fee_bps`
per netted pair.

Report: fraction of rebalances with nettable pairs, average volume reduction (%),
net Sharpe improvement.

### Files (research only)
- `analysis/research/research_order_netting.py` — netting logic, volume reduction
  computation, net Sharpe comparison; writeup `analysis/research_order_netting.md`.

### Falsification / acceptance bar
- **No-benefit case:** if the fraction of rebalances with nettable pairs is < 20%,
  the netting optimization fires too rarely to be worth the implementation complexity
  — refute.
- **Net Sharpe improvement ≥ 0.01:** if the fee saving from netting improves net
  Sharpe by ≥ 0.01 under purged OOS, the optimization is worth implementing.
  If < 0.01, the saving is negligible at current AUM — defer.
- **Adopt:** if net Sharpe improvement ≥ 0.01 and netting fires on ≥ 30% of
  rebalances, implement in `live/tsmom_trader.py` as a pre-execution netting step.

## Sources (this round)
- Cross-validation methodology sensitivity / Bailey & López de Prado (2017): <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2986193>
- Position netting in execution management / practitioner: FIX Protocol order netting
- Order netting in multi-leg strategies: AFML ch. 19 (execution)

---

## Study QQQQ — Signal warm-up period analysis

### Why (research grounding)
The TSMOM signal requires 720 hours (30 days) of price history before the signal
is "fully warmed up." For the first 720 bars of live deployment, the signal is
based on an incomplete lookback window:
- At bar 1 (one hour of history): the 720h trailing return is based on 1 bar — noise.
- At bar 360 (15 days of history): the signal uses 50% of the intended lookback.
- At bar 720 (30 days): the signal is fully initialised.

During this warm-up period, the signal has lower IC (there is less history to
base the trend assessment on) and the vol estimate is also imprecise (it uses
fewer samples). Knowing how degraded the performance is during warm-up informs:
1. **Position sizing during warm-up:** should the operator use smaller positions
   during the first 30 days of live trading?
2. **Deployment expectations:** the operator should not judge the strategy's
   live performance until the warm-up period is complete.

### Hypothesis
The Sharpe during the warm-up period (first 30 days) is approximately 50–70% of
the fully-warmed-up Sharpe, because the signal has half the intended lookback
history and the vol estimate is less precise. By day 60 (two lookback periods),
performance should converge to the steady-state Sharpe. **Prior:** momentum
signal IC increases with more history (up to the optimal lookback length); the
degradation should be monotone decreasing.

### Mechanism
Using the backtest, identify the first 720 bars as the "warm-up period." Compute
the per-bar Sharpe for bars 1–720 (warm-up) and compare to the post-720 Sharpe.
Also compute the rolling 30-day Sharpe over the first 90 days of the backtest
to show the convergence curve.

Separately, compute the warm-up IC profile from Study DD's IC analysis: at what
bar does the IC stabilise near its steady-state value?

### Files (research only)
- `analysis/research/research_warmup.py` — warm-up Sharpe vs. steady-state
  Sharpe, convergence curve, IC profile during warm-up; writeup
  `analysis/research_warmup.md`.

### Falsification / acceptance bar
- **Convergence check:** the rolling Sharpe must converge to within 20% of the
  steady-state Sharpe within 60 days (two lookback periods). If convergence takes
  longer, the warm-up period is underestimated in the spec.
- **Deliverable:** "During the first 30 days of live deployment, the signal's
  Sharpe is approximately X% of steady-state. The operator should apply a
  [fraction] position scaling during this period. Full performance is expected
  after [N] days."

---

## Study RRRR — Simultaneous position liquidation P&L (forced exit at bid prices)

### Why (research grounding)
All backtest scenarios use **close prices** as the execution price, even for the
flash-crash analysis (Study AA). In a true forced liquidation (exchange circuit
breaker, margin call, or system failure), positions are closed at **bid prices**
(for long positions) during a period of maximum spread widening — the worst
possible execution price.

The gap between the close price (used in the backtest) and the bid price during
a crash is material: during the FTX collapse (Study AA, 2022-11-08), spreads
widened to 50–100 bps and bids were below ask by 2–5% for SOL. A forced
liquidation at these prices would produce significantly worse P&L than the
backtest close-price estimate.

This study estimates the **liquidation slippage** during each flash-crash event:
`liquidation_loss = sum(position_size × (close_price − bid_price) / close_price × 100)`.

### Hypothesis
During the FTX crash window, the forced-liquidation P&L would be 3–8% worse than
the close-price backtest estimate (due to 50–100 bps additional spread + market
impact of forced selling). During the COVID crash (2020), the additional slippage
would be smaller (spreads widen less on crypto-native events). **Prior:** the
spread data from Study S shows median spread is ~5 bps; during extreme events,
it can reach 100 bps+.

### Mechanism
For each flash-crash window from Study AA, use the available spread data
(from the Bybit best-quote history, if available; otherwise the high-low range
as a spread proxy per Study S's approach). Compute: `bid_price[t] = close[t] × (1 − spread[t]/2)`.
Compute the liquidation P&L for each position as `position_size × (close − bid)`.
Sum across positions and compare to the backtest close-price P&L estimate.

If live spread history is unavailable, use Study S's OHLC-based spread proxy
(high−low)/open as a conservative spread estimate.

### Files (research only)
- `analysis/research/research_liquidation_cost.py` — bid-price reconstruction,
  liquidation P&L per event, comparison to close-price baseline; writeup
  `analysis/research_liquidation_cost.md`.

### Falsification / acceptance bar
- **Spread data quality:** if the spread proxy (high−low)/open > 10% during
  the flash-crash window, the proxy is unreliable (price gaps, not spreads) —
  flag and substitute with a conservative 1% spread assumption.
- **Deliverable:** "In the worst-case forced liquidation during the FTX crash,
  the additional slippage vs. close-price execution would be approximately X%.
  This represents a worst-case one-event cost of $Y at $100k AUM."
- **Circuit breaker recommendation:** if the liquidation slippage during any
  flash-crash event exceeds 2% (in addition to the price move), recommend
  reducing the gross exposure cap to limit the liquidation loss.

## Sources (this round)
- Signal warm-up in systematic trading: practitioner reference (Winton Group / MAN AHL)
- Forced liquidation costs in crypto / Kaiko data: <https://research.kaiko.com/insights/crypto-liquidations-during-market-stress>
- Spread widening during market stress / practitioner: Bybit market data

---

## Study SSSS — Rolling IC instability coefficient

### Why (research grounding)
Study DD (IC decay profile) computes the *average* IC at each prediction horizon.
Study HHHH (per-lookback Sharpe CoV) measures per-lookback Sharpe stability.
Neither measures the **temporal instability of IC at the deployed lookback** —
how much the IC at 24h varies from week to week.

The IC instability coefficient `ICC = std(IC_rolling) / mean(IC_rolling)` measures
whether the signal's predictive power is stable (low ICC) or episodic (high ICC).
For a strategy generating consistent daily positions, the operator needs to know:
- Is the 1.35 Sharpe driven by consistent 0.04 IC, or by occasional 0.30 IC weeks
  interspersed with many near-zero IC weeks?
- If the latter, the strategy is effectively "lottery-like" in its predictiveness —
  it needs to be held for a very long time to realize the mean IC.

This is the temporal complement to the P&L concentration studies (JJ, RRR) — those
measure concentration by day and by asset; this measures concentration in IC quality.

### Mechanism
Using Study DD's per-bar IC series (signal[t] × forward_return_24h[t]):
1. Compute 30-day rolling mean IC: `IC_30d[t] = mean(signal × return for t-29:t)`.
2. Compute the overall ICC: `ICC = std(IC_30d) / mean(IC_30d)`.
3. Plot the rolling 30-day IC series over time to visualise stability.
4. Test: is ICC significantly different from what would be expected if IC were i.i.d.?
   Under i.i.d. IC, `std(IC_30d) ≈ std(signal × return) / √30`; any excess variance
   above this baseline indicates time-clustering of IC.

### Files (research only)
- **Depends on Study DD.** `analysis/research/research_ic_stability.py` — rolling
  IC computation, ICC, clustering test; writeup `analysis/research_ic_stability.md`.

### Falsification / acceptance bar
- **Stable IC preferred:** ICC < 0.5 (low relative variability) indicates the signal
  is consistently predictive — a positive finding. ICC > 1.0 indicates the IC is
  highly episodic — report as a risk factor for live deployment.
- **Cross-reference with regime studies:** if high-ICC periods cluster with high-vol
  or high-corr regimes (Studies GG, BBB), the instability is regime-driven and the
  composite health score partially handles it.
- **Deliverable:** "The IC instability coefficient is X. High-IC periods account for
  Y% of the total IC; low-IC periods account for Z%. The signal is [stable/episodic]."

---

## Study TTTT — Quantile-normalized signal (rank-based continuous signal)

### Why (research grounding)
The TSMOM signal is `sign(return_720h)` — a binary {-1, +1} that discards all
magnitude information. Study R7 (conviction sizing, refuted) tried to use the raw
return magnitude as a position scaler — it was refuted because the raw magnitude
is correlated with vol, causing over-sizing in high-vol periods.

The **quantile-normalized signal** avoids this problem: compute the current 720h
trailing return's *rank* among all historical 720h returns, then normalise to
[-1, +1] via the inverse normal CDF:
`signal_q[t] = 2 × Φ(rank(return_720h[t]) / T) − 1`
where `Φ` is the standard normal CDF. The result is:
- A continuous signal in [-1, +1] that is automatically adjusted for the current vol level.
- Near ±1 for extreme returns (strong trend signals).
- Near 0 for near-zero returns (weak signals).
- Not biased by vol level (high-vol periods don't get larger magnitude signals just because
  the raw return is larger — the rank normalises this).

This is categorically different from R7 (raw magnitude) because the rank normalisation
explicitly removes the vol level effect. The conviction sizing study was refuted
because it "re-introduced vol-scaled sizing through the back door" — the quantile
normalization prevents this.

### Hypothesis
The quantile-normalized signal has higher IC than the binary sign signal in moderate-
return environments (where the magnitude carries genuine trend information) while
not degrading IC in extreme-return environments (where the saturation of the inverse
CDF limits over-sizing). **Prior:** since the existing multi-scale sign blend already
uses multiple lookbacks, the quantile normalization may add little for the aggregate
signal. At the single-lookback level, the quantile signal should have IC ≥ sign-based
IC. Refutation is plausible if the sign captures most of the predictive information.

### Mechanism
Compute `signal_q[t]` as the quantile-normalized 720h trailing return (using
expanding window for the rank, not rolling — this avoids recomputation at each bar).
Compare IC of `signal_q` vs. `sign(return_720h)` under purged OOS. Sweep `lb_q ∈
{168, 336, 504, 720, 1008}` for the quantile signal. Also compare the net Sharpe
in the full portfolio backtest using `signal_q` vs. the binary signal.

### Files (research only)
- `analysis/research/research_quantile_signal.py` — quantile normalization,
  IC comparison, Sharpe comparison; writeup `analysis/research_quantile_signal.md`.

### Falsification / acceptance bar
- **R7 independence check:** explicitly compute the correlation between `signal_q`
  and `signal_q / realized_vol` (which is R7's conviction sizing). If correlation
  > 0.9, the quantile signal is effectively R7 in disguise — refute as redundant.
- **IC improvement required:** `IC(signal_q) > IC(sign signal)` at p < 0.10 (Newey-West)
  for at least one lookback. If not, the sign captures all predictive information
  and the quantile normalization adds no value.
- **Adopt** only if net Sharpe with `signal_q` exceeds the binary sign's net Sharpe
  by ≥ 0.05 under purged OOS, confirmed across all three assets.

## Sources (this round)
- Information coefficient instability / Grinold (1989) and extensions: practitioner reference
- Quantile-normalized momentum signals / López de Prado (AFML ch. 3): internal reference
- Rank-based signal construction (practitioner): AHL / Man Group trend following

---

## Study UUUU — Bayesian sequential update of strategy viability probability

### Why (research grounding)
Study P (alpha-decay monitor) uses a rolling-window Sharpe comparison (frequentist).
Study FFF (power analysis) provides the minimum live data for a frequentist
significance test. A complementary approach: **Bayesian sequential inference**
maintains a posterior probability `P(Sharpe > 0 | data_1, ..., data_t)` that is
updated each day as live returns arrive. The operator has a single, interpretable
number: "Given N days of live trading, the probability that the strategy has
positive expected returns is X%."

The Bayesian framework has two advantages over the frequentist:
1. No need to pre-specify a sample size (unlike Study FFF).
2. The posterior incorporates the prior knowledge from the backtest (the pre-live
   evidence that Sharpe ≈ 1.35 is a strong prior that requires substantial negative
   live evidence to overcome).

The prior: `Sharpe ~ N(μ_prior, σ_prior)` where `μ_prior = 1.35` (backtest Sharpe)
and `σ_prior = 0.35` (the width of the bootstrap CI from Study BB). Each new live
daily return updates the posterior via Bayes' rule.

### Mechanism
Using the conjugate Gaussian model: prior `Sharpe ~ N(1.35, 0.35²)`, likelihood
`return_t ~ N(Sharpe × σ_daily, σ_daily²)` where `σ_daily = 0.20/√252`. Each day,
update the posterior mean and variance via Kalman-filter recursion (the conjugate
update for a normal-normal model):
`μ_post[t] = (μ_prior × σ_data² + x̄_t × N × σ_prior²) / (σ_data² + N × σ_prior²)`.
Compute `P(Sharpe > 0 | data_t)` = `Φ(μ_post[t] / σ_post[t])`.

Plot `P(Sharpe > 0)` over the first 180 days of simulated "live" data (using the
backtest as a proxy). Set an alert threshold: if `P(Sharpe > 0) < 0.85`, alert
the operator.

### Files (research only)
- `analysis/research/research_bayesian_viability.py` — Bayesian posterior update,
  viability probability curve, alert threshold calibration; writeup
  `analysis/research_bayesian_viability.md`.

### Falsification / acceptance bar
- **Consistency check:** with 720 "live" days of backtest returns, the posterior
  probability should converge to ≈ 1.0 (near-certainty of positive Sharpe). If
  not, the prior or likelihood specification is wrong.
- **Alert threshold calibration:** set the alert threshold at the posterior
  probability level where `P(false alert | true Sharpe = 1.35)` = 5%. Report
  the threshold and the expected time to alert if the true Sharpe drops to 0.
- **Production use:** add this Bayesian viability probability as a secondary
  monitoring metric in the live dashboard (Study P's infrastructure) alongside
  the frequentist rolling-window Sharpe.

---

## Study VVVV — Early stopping rule for the signal warm-up period

### Why (research grounding)
Study QQQQ characterised the warm-up period: performance is degraded during
the first 720 hours (30 days) as the signal's lookback window fills. But QQQQ
did not prescribe *when* to start using the signal at full size. Using the signal
at full size before the lookback is complete is risky (low IC early on); waiting
until bar 720 to use the signal at full size is conservative but may forfeit some
early edge.

An **early stopping rule** would prescribe full position activation as a
sequential decision: start at 20% of full size, increase to 50% after 168 hours,
to 80% after 336 hours, and to 100% after 504 hours (when the signal has 70% of
the intended lookback filled). The thresholds should be calibrated to the IC curve
from Study QQQQ: scale up when the IC reaches X% of its steady-state value.

This is the operational companion to Study QQQQ — it turns the descriptive
warm-up analysis into an actionable position-scaling rule.

### Hypothesis
A linear scale-up from 0% to 100% over the first 504 hours (70% of the lookback
window) achieves ≥ 90% of the expected edge during the warm-up period vs. simply
waiting for the full 720h before activating. This reduces the time the capital
sits uninvested (opportunity cost) while managing the signal-quality risk during
warm-up. **Prior:** since IC grows roughly linearly with lookback-filled fraction,
a linear position scale-up should be near-optimal.

### Mechanism
Implement a `warm_up_scaling_factor(bars_elapsed)` function:
- `f(t) = 0` for `t < 24` (1 day: no signal yet)
- `f(t) = min(1.0, t / lb × α)` for `t ≥ 24` (linear scale-up, with `α = 504/720 ≈ 0.7`)
- `f(t) = 1.0` for `t ≥ 504`

Multiply each position size by `f(t)` during the warm-up period. Run the backtest
with the warm-up scaling applied for the first 720 bars and compare:
(a) P&L during the warm-up period vs. zero-position (the current default, since
    the signal isn't trusted), and (b) P&L during warm-up vs. full-size immediately.

### Files (research only)
- `analysis/research/research_warmup_rule.py` — warm-up scaling factor, P&L
  during warm-up under three policies (zero, linear, full), IC vs. scale comparison;
  writeup `analysis/research_warmup_rule.md`.

### Falsification / acceptance bar
- **Depends on Study QQQQ:** the scaling thresholds should be calibrated to
  QQQQ's IC convergence curve. If Study QQQQ is not yet run, use the theoretical
  prediction (IC ∝ √(bars_filled / lb)).
- **Opportunity cost reduction required:** the linear scale-up must generate ≥ 50%
  of the full-size P&L that would have been earned during the warm-up period
  (under Study QQQQ's Sharpe estimate). If not, the degraded IC during early
  warm-up means the signal is too noisy to trade at any size — keep zero-position
  until bar 720.
- **Adopt:** if the warm-up scaling generates ≥ 50% of the full-size warm-up P&L
  and the IC curve from QQQQ confirms the linear model is accurate.

## Sources (this round)
- Bayesian updating for strategy evaluation / Zellner (1971): classical Bayesian inference reference
- Conjugate normal-normal model: standard Bayesian statistics textbook
- Warm-up and position scaling in systematic trading: practitioner reference (systematic fund onboarding)

---

## Study WWWW — Walk-forward vs. expanding window backtest methodology

### Why (research grounding)
The current backtest uses an **expanding window**: the full available history is
used from the start, and performance statistics are computed over the whole sample.
An alternative is a **rolling walk-forward window** (fixed-length, e.g., 12 months),
where each window gives one performance estimate and the distribution across windows
measures consistency.

The two methods give different answers to different questions:
- **Expanding window:** "What is the long-run average performance over the full
  available history?" — Includes early periods (potentially different market
  structure) but maximises statistical precision.
- **Walk-forward:** "How has the strategy performed in each recent 12-month
  period?" — More relevant to live deployment expectations but has higher variance
  (shorter samples per window).

Study AAAA (rolling optimal lookback) uses a rolling window to test parameter
stability. Study OOOO (cross-split robustness) tests different fixed splits. This
study specifically compares the *full-sample expanding estimate* (the current
primary metric) to the *walk-forward distribution* to understand if they tell
different stories about the strategy's edge.

### Mechanism
1. Run the full portfolio backtest on the expanding window (all data): report
   the full-sample Sharpe (the reference).
2. Run a walk-forward analysis with 12-month windows: collect the Sharpe for each
   window. Report: mean Sharpe, std, 5th-percentile Sharpe, and what fraction of
   12-month windows have Sharpe > 0 and Sharpe > 1.0.
3. Compare: expanding-window Sharpe vs. mean walk-forward Sharpe. If the expanding
   window Sharpe substantially exceeds the mean walk-forward Sharpe, the strategy
   is "front-loaded" (early data is exceptional) — flag this.
4. Also compare to Study OOOO's sub-period analysis.

### Files (research only)
- `analysis/research/research_wf_vs_expanding.py` — expanding vs. rolling walk-
  forward comparison, consistency table; writeup
  `analysis/research_wf_vs_expanding.md`.

### Falsification / acceptance bar
- **Mean walk-forward Sharpe ≥ 0.8:** if the mean of the walk-forward 12-month
  windows is ≥ 0.8, the strategy is consistently good across recent history. If
  < 0.5, the expanding-window Sharpe is dominated by early exceptional periods.
- **Fraction positive ≥ 60%:** at least 60% of 12-month windows must show positive
  net Sharpe. If < 50%, the strategy spends more time losing than winning on an
  annual basis — a red flag for live deployment.
- **Deliverable:** "The strategy achieves positive net Sharpe in X% of rolling
  12-month windows, with mean Sharpe Y and worst-window Sharpe Z."

---

## Study XXXX — USDT depegging risk quantification

### Why (research grounding)
The strategy is denominated in **Tether (USDT)** — Bybit's primary collateral
and settlement currency. All P&L, margin, and position values are in USDT. A
USDT depeg event (USDT trading below $1.00 USD) would:
1. Reduce the USD value of all collateral by the depeg amount.
2. Force the exchange to potentially adjust margin requirements.
3. Create a credit risk in the settlement process.

Precedent: **TerraUSD (UST)** depegged catastrophically in May 2022 (Study AA
scenario). USDT has had brief depeg episodes (to ~$0.985 in 2022-11 during the
FTX crisis). While USDT is fundamentally different from UST (reserve-backed),
the probability of a significant USDT depeg is non-zero.

This is an **operational/credit risk** study distinct from all market risk studies.
The project has no existing analysis of stablecoin risk.

### Mechanism
1. Download historical USDT/USD price data (from Coinbase, Kraken, or an
   aggregator that prices USDT against USD, not against BTC).
2. Compute the historical distribution of USDT/USD daily returns (expected:
   most days 0.0000, occasional deviations of 0.5–1.0%).
3. Identify historical depeg events: `USDT/USD < 0.99` (> 1% below peg).
4. Compute: frequency of depeg events, maximum depeg magnitude, average duration,
   and the P&L impact on the TSMOM strategy during each depeg event.
5. Estimate the annualized expected cost of USDT depegging on the strategy:
   `cost = P(depeg_depth > d) × d × AUM` (probability-weighted depeg loss).

### Files (research only)
- `analysis/research/research_usdt_depeg.py` — USDT price history download,
  depeg event detection, expected annual cost; writeup
  `analysis/research_usdt_depeg.md`.

### Falsification / acceptance bar
- **Data source required:** USDT/USD price data must come from an exchange that
  prices USDT vs. actual USD (not USDT vs. BTC). Kraken's USDT/USD or Binance's
  USDT/BUSD (when BUSD was active) are examples; flag if no reliable source is
  available.
- **Expected annual cost must be reported:** compute the expected annual USDT
  depeg cost as a fraction of AUM and as a fraction of the gross CAGR. If this
  exceeds 0.5% of AUM per year, recommend monitoring USDT peg stability as a
  live operational risk.
- **Deliver a risk statement:** "Based on historical data, USDT has depegged by
  > 1% on N occasions, with average duration D days. The expected annual cost of
  USDT depegging is approximately X bps of AUM."

## Sources (this round)
- Walk-forward analysis in algorithmic trading: practitioner reference
- USDT historical peg events (CoinGecko / Messari): practitioner reference
- Stablecoin systemic risk / Gorton & Zhang (2021): <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3966919>

---

## Study YYYY — Daily P&L autocorrelation as a live momentum-health indicator

### Why (research grounding)
Momentum strategies generate alpha because price trends are positively autocorrelated
(today's trend predicts tomorrow's). If the **strategy's own P&L** is positively
autocorrelated, it is in a "momentum regime" for its own returns — good days
cluster with good days. When P&L autocorrelation turns negative (alternating
good/bad days), the strategy may be in a choppy market where trend following
is not working.

This is distinct from:
- Study P (alpha-decay monitor): uses rolling Sharpe vs. historical Sharpe.
- Study KK (CUSUM): tests whether the mean return has shifted.
- Study SSSS (IC instability): measures predictive power variability.

P&L autocorrelation is a direct measure of the *regime* the strategy is in —
not whether the mean return has shifted, but whether the good-day/bad-day pattern
is coherent (momentum) or anti-coherent (mean-reverting). When the strategy's own
P&L mean-reverts, trend following is losing its edge in that specific market.

### Mechanism
Compute the rolling 30-day lag-1 autocorrelation of the daily portfolio P&L:
`AC1[t] = corr(PnL[t-29:t], PnL[t-30:t-1])`.
Plot `AC1[t]` over time. Test: is `AC1` significantly positive on average (Ljung-Box
at lag 1, Newey-West)?

Also compute `AC1` conditioned on vol regime (high vs. low vol) and cross-reference
with Study GG (regime-conditional IC). If `AC1 > 0` in low-vol regimes and `AC1 < 0`
in high-vol regimes, the composite health score (Study BBB) should include `AC1 < 0`
as an additional warning flag.

### Files (research only)
- `analysis/research/research_pnl_ac.py` — rolling lag-1 P&L autocorrelation,
  regime conditioning, Ljung-Box test; writeup `analysis/research_pnl_ac.md`.

### Falsification / acceptance bar
- **Full-sample AC1 > 0 required:** the full-sample mean of `AC1` must be
  significantly positive (p < 0.10, Ljung-Box). If `AC1 ≤ 0` on average, the
  strategy's P&L is not positively autocorrelated — which would challenge the
  "momentum regime" interpretation of how the strategy generates alpha.
- **Predictive test:** rolling `AC1[t]` must be significantly predictive of
  `AC1[t+30]` (persistence of autocorrelation regime). If not, the live
  monitoring value is limited.
- **Add to health score if confirmed:** if `AC1 < −0.1` for 5 consecutive days
  is confirmed as a drawdown precursor (p < 0.10), add it as a flag to the
  composite health score (Study BBB).

---

## Study ZZZZ — Funding rate 8h prediction for carry-optimal entry timing

### Why (research grounding)
The funding rate is reset every 8 hours (00:00, 08:00, 16:00 UTC). A long
position opened 1 hour before a funding payment pays the current rate (positive
funding for longs = cost). A long position opened 1 hour *after* the funding
payment avoids the next 8h of carry cost. For positive-funding assets, timing
the rebalance to occur *after* the funding payment is a pure cost reduction of
`funding_rate_bps × |position|` per 8h period.

The TSMOM daemon rebalances at a fixed UTC hour (Study I covers optimal rebalance
hour for signal quality). This study covers a different dimension: **carry-optimal
entry timing** relative to the funding reset. If the strategy plans to open a
new long position, it should wait until just after the 8h funding payment to
avoid paying carry for the current 8h window.

The implementation: at rebalance time, check `time_until_next_funding_reset`.
If `time_until_next_reset < 1h` and the position is new long (would pay positive
funding), delay the order until the funding reset occurs.

### Hypothesis
Timing entries to occur just after the funding payment reduces annual carry cost
by approximately `mean_funding_rate × position_size × (N_new_longs_per_year /
N_total_rebalances) × (time_saved / 8h)`. For a mean positive funding of 0.7 bps/8h
(memory `live_metrics`), one entry delay saves 0.7 bps × fraction_of_8h_avoided.
The annual saving is modest but deterministic. **Prior:** at 1 rebalance/day and
~0.7 bps/8h funding, the maximum saving is `0.7 bps × 3 payments/day × 365 ÷ 24 ≈ 32 bps/year` (if always perfectly timed) — realistically 5–10 bps/year.

### Mechanism
For each long entry in the backtest, compute `time_before_next_funding_reset[t]`
(hours). If this < 1h, apply a 1h execution delay (charge the IS cost of the delay
vs. the carry saving: `carry_saving = funding_rate[t] × time_remaining × position_size`).
Compare net Sharpe with vs. without the delay rule.

Also test a more aggressive version: always delay to the 1h mark post-funding-reset
(even if 6h remain), saving a full 8h of carry at the cost of 6h execution delay.
Compute the optimal delay threshold that maximises `carry_saving − delay_IC_decay`.

### Files (research only)
- `analysis/research/research_funding_timing.py` — delay rule implementation,
  carry saving vs. IS cost, net Sharpe comparison; writeup
  `analysis/research_funding_timing.md`.

### Falsification / acceptance bar
- **Net Sharpe improvement ≥ 0.01:** if the delay rule doesn't improve net Sharpe
  by ≥ 0.01, the carry saving is smaller than the IC decay cost of the delay —
  refute.
- **Interaction with Study I:** check if the optimal rebalance hour (Study I)
  already happens to fall near a post-funding-reset window by coincidence. If the
  Study I optimum coincides with the funding reset, this study is subsumed.
- **Adopt** (execution policy change): if net Sharpe ≥ +0.01, add `funding_timing_delay`
  as a configurable boolean in `live/tsmom_trader.py` (default off until confirmed
  in live data).

## Sources (this round)
- P&L autocorrelation and strategy health: practitioner reference (systematic fund monitoring)
- Funding rate timing in perpetual futures: <https://insights.deribit.com/market-research/funding-rates-explained/>
- Carry-optimal execution timing: related to Koijen et al. (2018) carry decomposition

---

## Study AAAAA — Margin call simulation (safe leverage envelope)

### Why (research grounding)
For leveraged perpetual futures, positions are force-liquidated when the margin
ratio drops below the maintenance margin. For Bybit, the maintenance margin rate
is approximately 0.5% for BTC, 0.5% for ETH, and 1.0% for SOL. The maximum
drawdown before a margin call is:
`max_safe_DD = (initial_margin_rate − maintenance_margin_rate) / gross_leverage`

For the vol-targeted strategy with gross leverage ≈ 0.33× (at 20% target vol and
60% asset vol), the margin call is very far from the current position — but this
margin of safety narrows as vol increases (higher vol → higher gross leverage via
vol-targeting). At 120% asset vol (e.g., during a flash crash), the gross leverage
might reach 0.60×, and the margin call distance is halved.

This study computes the margin call distance as a function of vol level and ensures
the strategy's vol-targeting never inadvertently approaches the margin call boundary.

### Mechanism
For each combination of `(vol_level, gross_leverage)`: compute `margin_ratio[t] =
(equity[t] − maintenance_margin × gross_notional) / gross_notional`. Simulate
this ratio over the worst historical drawdown periods (Study AA). Report the
minimum margin ratio observed and the distance to the maintenance margin level.

Also compute: "At what vol level does the gross leverage (from vol-targeting) reach
a point where the margin call distance < 5%?" — this is the vol threshold above
which the strategy should not be running at the current vol-target.

### Files (research only)
- `analysis/research/research_margin_safety.py` — margin ratio simulation,
  vol-level sensitivity, flash-crash margin distance; writeup
  `analysis/research_margin_safety.md`.

### Falsification / acceptance bar
- **Margin call never triggered:** in all historical flash-crash scenarios (Study AA),
  the simulated margin ratio must remain > maintenance margin. If any scenario
  triggers a simulated margin call, the gross-exposure cap must be reduced — escalate.
- **Deliverable:** "The strategy maintains a minimum margin ratio of X% in the
  worst historical scenario (FTX crash with vol at 120%). The margin call threshold
  is Y gross leverage, corresponding to vol of Z% above target."

---

## Study BBBBB — Crypto Fama-French factor regression

### Why (research grounding)
The Jensen alpha computation in Session 12 only controls for BTC beta. In a more
complete factor model, TSMOM alpha should be computed after controlling for:
1. **Crypto market factor** (equal-weight BTC+ETH+SOL return): the "beta" to the
   overall crypto market.
2. **Size factor** (large-cap vs. small-cap crypto, proxied by BTC-weighted vs.
   SOL-weighted return): a size premium.
3. **Momentum factor** (past-winner vs. past-loser, the "factor" version of TSMOM
   itself): the strategy may be capturing the momentum risk premium, not generating
   excess alpha above it.

Computing `α_FF3 = TSMOM_return − β₁ × market − β₂ × size − β₃ × momentum`
would show whether TSMOM generates alpha beyond what a passive momentum-factor
ETF would provide.

### Mechanism
Construct the three factors from the OHLCV cache:
- Market: equal-weight BTC+ETH+SOL return.
- Size: BTC_return − SOL_return (large minus small, a proxy).
- Momentum: the in-sample equal-weight of 30d-winners minus 30d-losers
  (defined within the 3-asset universe).

Run the three-factor regression of daily TSMOM P&L on these factors. Report
the alpha (intercept), factor loadings, and R² of the model.

### Files (research only)
- `analysis/research/research_ff3_crypto.py` — factor construction, three-factor
  regression, alpha report; writeup `analysis/research_ff3_crypto.md`.

### Falsification / acceptance bar
- **Alpha significantly positive:** the FF3 alpha must be positive and
  significant at p < 0.10 (Newey-West) to claim genuine factor-adjusted alpha.
  If the alpha is insignificant, TSMOM's apparent edge is fully explained by
  exposure to the crypto momentum factor — a finding that deflates the uniqueness
  of the signal.
- **R² interpretation:** if R² > 0.8, the strategy is essentially a factor
  portfolio with no idiosyncratic alpha. If R² < 0.3, the strategy has
  substantial factor-unexplained return — both cases are informative.

## Sources (this round)
- Bybit margin requirements: practitioner reference (Bybit.com/en/help-center)
- Fama-French three-factor model: Fama & French (1993): <https://www.sciencedirect.com/science/article/pii/0304405X93900235>
- Crypto factor models / Liu, Tsyvinski & Wu (2022): <https://www.nber.org/papers/w28510>

---

## Study CCCCC — Calmar-maximizing vol target

### Why (research grounding)
Study HH (vol-target sweep) uses Sharpe as the optimisation objective. But some
operators prefer to maximise the **Calmar ratio** (CAGR / max-DD), which penalises
drawdown much more severely than Sharpe. For a fat-tailed distribution (kurtosis=25),
the Sharpe-optimal vol-target may differ materially from the Calmar-optimal one:
- Higher vol-target → higher CAGR but higher max-DD (roughly proportional).
- If max-DD scales faster than linearly with vol-target (which it does for
  fat-tailed returns), the Calmar-optimal target is lower than the Sharpe-optimal.

This study finds the vol-target that maximises the Calmar ratio, providing an
alternative deployment recommendation for operators who prioritise drawdown control.

### Mechanism
Using Study HH's vol-target sweep results, compute the Calmar ratio at each
`target_vol ∈ {10%, 15%, 20%, 25%, 30%}`. Report the Calmar curve. Find `target_vol*`
that maximises Calmar. Compare to the Sharpe-optimal target.

Also compute the bootstrap CI on the Calmar ratio at each vol level (using Study
BB's methodology extended to Calmar, which is already part of Study BB's spec).

### Files (research only)
- **Depends on Study HH.** Reuse HH's sweep results; compute Calmar at each level.
  Writeup `analysis/research_calmar_optimal_vol.md` (short note, not a full
  research script — the data is already in HH's output).

### Falsification / acceptance bar
- **Depends on HH:** this study can only run after Study HH. If HH is not complete,
  the Calmar-optimal vol can be estimated analytically: for a log-normal process,
  Calmar ∝ (μ − σ²/2) / DD_max where `DD_max ≈ σ²/(2μ)` — this gives the
  Calmar-maximising vol as `σ* = √(μ/3)` ≈ lower than the Sharpe-maximising vol.
  Report both the analytic estimate and the empirical result when HH is available.
- **Actionable recommendation:** state the Calmar-optimal vol target and compare
  to the Sharpe-optimal 20%. If they differ by > 5 percentage points, add a
  "risk-averse profile" configuration (memory `session17_config_profiles`) with
  the Calmar-optimal target.

---

## Study DDDDD — Canary signals: retrospective leading indicators before each drawdown

### Why (research grounding)
Studies AA (flash crashes) and UU (drawdown attribution) characterised individual
drawdown events. Study BBB specified a composite regime health score. But none of
these provided a systematic retrospective: **"For each historical drawdown in the
backtest, which indicators were elevated in the 48h before the drawdown started?"**

A canary signal analysis would:
1. List all drawdown events > 5% from peak.
2. For each event, check whether each regime indicator (vol, skewness, corr,
   IC, P&L autocorrelation, CUSUM, funding divergence) was elevated in the
   preceding 48h window.
3. Compute the "pre-drawdown sensitivity" of each indicator: `P(flag | drawdown within 48h)`.
4. Identify the highest-sensitivity canary signal (the indicator that most reliably
   preceded drawdowns).

This is the empirical basis for the composite health score's threshold calibration
(Study BBBB) and for deciding which indicators to prioritise in the live dashboard.

### Mechanism
Define drawdown events: all new drawdowns > 5% from peak (Study UU's event
definition). For each event, form a 48h pre-event window. Compute binary flags
for each indicator (from its study spec). Record whether each flag was elevated
in the pre-event window. Report `P(flag | event)` and `P(flag | no event)` for
each indicator; compute the signal-to-noise ratio: `P(flag | event) / P(flag | no event)`.

The indicator with the highest signal-to-noise ratio is the primary canary.

### Files (research only)
- `analysis/research/research_canary_signals.py` — depends on multiple prior
  study outputs (Studies T, P, GG, BBB, SSSS, KK, YYYY at minimum); event
  detection, pre-event flag analysis, signal-to-noise table; writeup
  `analysis/research_canary_signals.md`.

### Falsification / acceptance bar
- **Minimum event count:** ≥ 20 drawdown events of > 5% must be available in
  the backtest. If not, pool with > 3% events.
- **Best canary signal-to-noise ≥ 2.0:** the best indicator must have
  `P(flag|event) / P(flag|no event) ≥ 2.0` to be useful. If no indicator exceeds
  this, there are no reliable early-warning signals and the drawdowns are
  essentially unpredictable — report this honestly.
- **Deliverable:** a ranked table of all tested indicators by signal-to-noise
  ratio. The top canary becomes the primary alert in the live dashboard.

## Sources (this round)
- Calmar ratio optimization: practitioner reference
- Early warning indicators / Borio & Lowe (2002): <https://www.bis.org/publ/work114.htm>
- Leading indicators in systematic trading / practitioner: Winton Group risk management

---

## Study EEEEE — Missed rebalance cost analysis

### Why (research grounding)
The live daemon rebalances daily. System downtime (API error, server crash,
network outage) could cause a rebalance to be missed entirely. Study FFF (power
analysis) and Study CCCC (circuit breaker) cover planned pauses. This study
covers *unintended* missed rebalances — how much P&L is lost when a rebalance
fails to execute for 1, 2, or 3 consecutive days?

The cost of a missed rebalance has two components:
1. **Position drift:** the actual positions diverge from the target weights as
   asset prices move. The next rebalance corrects this, but the interim drift
   has a cost proportional to `|weight_deviation| × |price_move|`.
2. **Signal flip missed:** if the signal flips direction during the missed
   rebalance and the position stays wrong for 1-2 days, the cost is larger.

Understanding the typical and worst-case cost of 1–3 missed rebalances informs:
- The priority of implementing robust failure recovery in the daemon.
- Whether a "catch-up rebalance" (rebalancing immediately when the daemon restarts)
  is worth the extra transaction cost vs. waiting for the next scheduled time.

### Mechanism
Simulate missed rebalances: randomly remove 1, 2, or 3 consecutive rebalances
from the backtest (N=1000 Monte Carlo trials of which days to miss). For each
trial, compute the P&L difference vs. the full-rebalance baseline. Report the
distribution: mean cost per missed day, 95th-percentile cost per missed day.

Also compute the "signal-flip missed" rate: what fraction of missed-rebalance
trials contain a signal flip (the most costly case)?

### Files (research only)
- `analysis/research/research_missed_rebalance.py` — Monte Carlo missed-
  rebalance simulation, cost distribution; writeup
  `analysis/research_missed_rebalance.md`.

### Falsification / acceptance bar
- **Not falsifiable** — operational risk study. The acceptance bar:
  - Report the expected cost of one missed rebalance (in bps of AUM).
  - Report the 95th-percentile cost (the bad-luck case).
  - If 95th-percentile cost of 1 missed day > 30 bps of AUM, this is a high
    operational risk — the daemon must have robust automatic recovery.

---

## Study FFFFF — Sobol global sensitivity analysis (multi-parameter importance ranking)

### Why (research grounding)
Prior studies (HH, VV, OO, TT) all sweep one parameter at a time, holding others
fixed — a one-at-a-time (OAT) sensitivity analysis. OAT does not capture
*interactions* between parameters (e.g., the vol-target and the fee assumption
may interact: at high vol-target, the strategy generates more volume and reaches
a higher fee tier — the Sharpe benefit of lower fees compounds with vol-target).

**Sobol indices** (Saltelli et al. 2010) provide a variance-based global
sensitivity measure that decomposes `Var(Sharpe)` into first-order indices
(parameter main effects) and total-order indices (main effect + interactions).
The parameter with the highest total-order index is the most important for the
Sharpe's variability.

For this project, the top parameters to include are: `{lookback_lb, target_vol,
rebalance_hour, fee_bps, slippage_bps, vol_estimator_lb}`. With N=10,000 samples,
the Sobol analysis would take ≈ 10,000 backtests to compute — feasible with
a fast engine (Study FFFF showed the daily-bar engine is much faster).

### Mechanism
Define a 6-dimensional parameter space with realistic ranges:
- `lookback_lb ∈ [168, 1008]` hours
- `target_vol ∈ [0.10, 0.30]`
- `rebalance_hour ∈ [0, 23]` UTC
- `fee_bps ∈ [4, 15]`
- `slippage_bps ∈ [3, 10]`
- `vol_estimator_lb ∈ [168, 720]` hours

Use Saltelli's sampling scheme (quasi-Monte Carlo, N=1024 or 2048 samples). For
each sample, run the portfolio backtest. Compute first- and total-order Sobol
indices for each parameter.

### Files (research only)
- `analysis/research/research_sobol_sensitivity.py` — Saltelli sampling, N
  backtests, Sobol index computation (use SALib library); writeup
  `analysis/research_sobol_sensitivity.md`.

### Falsification / acceptance bar
- **Lookback must dominate:** based on prior studies, the lookback parameter
  should have the highest Sobol index. If fee or slippage dominates instead,
  the strategy's alpha is more sensitive to cost assumptions than to signal
  quality — a significant finding requiring investigation.
- **Total-order > first-order by < 50%:** if `S_T/S_1 > 1.5` for any parameter,
  there are significant interactions involving that parameter — report which pair
  has the strongest interaction (second-order Sobol index).
- **Deliverable:** a Sobol sensitivity bar chart ranking all 6 parameters by
  importance, for inclusion in the deployment risk report.

## Sources (this round)
- Missed rebalance risk: practitioner reference (systematic fund operations)
- Sobol sensitivity indices / Saltelli et al. (2010): <https://www.sciencedirect.com/science/article/pii/S0010465509003087>
- SALib Python library: <https://salib.readthedocs.io/>

---

## Study GGGGG — Real-time rolling Sharpe display bias correction

### Why (research grounding)
The live dashboard (and Study P's alpha-decay monitor) displays a rolling Sharpe
over a recent window (e.g., 30 or 90 days). Due to estimation noise — especially
with fat tails (kurtosis=25) — this rolling Sharpe is highly variable and can
mislead the operator. A strategy with true Sharpe 1.0 will display rolling 90-day
Sharpe values ranging from ~−0.5 to ~+3.0 simply by chance.

The **bias problem**: when the rolling Sharpe is first computed (after N days),
it *overestimates* the true Sharpe on average because the estimator has high
variance and the operator is selectively reading it at a favourable time (the
"look-everywhere" bias). The Lo (2002) formula provides a correction for the
annualisation factor, but not for the rolling-window selection bias.

A practical fix: display the *bias-corrected* rolling Sharpe = `SR_rolling × correction_factor`
where `correction_factor = 1 / √(1 + SR_rolling² × (κ−3)/4)` (the ASR correction
from Study XXX applied at rolling timescale). This shrinks extremely high/low
rolling Sharpe values toward the prior, providing a more accurate live display.

### Mechanism
Simulate 10,000 rolling 90-day Sharpe estimates from the fitted Student-t distribution
(Study FF). Compute the mean and variance of the estimate. Apply the ASR correction.
Compare the distribution of corrected vs. uncorrected rolling Sharpe estimates:
does the corrected estimator have lower bias (mean closer to the true Sharpe of 1.35)?

### Files (research only)
- `analysis/research/research_rolling_sr_bias.py` — simulation, bias correction,
  corrected vs. uncorrected distribution; writeup
  `analysis/research_rolling_sr_bias.md`.

### Falsification / acceptance bar
- **Bias reduction confirmed:** the mean of the corrected rolling Sharpe estimates
  must be closer to the true Sharpe (1.35) than the uncorrected estimates. If
  the correction worsens the bias, the correction formula is wrong for this
  distribution — investigate.
- **Adopt in dashboard:** if bias reduction is confirmed, display the bias-corrected
  rolling Sharpe in the live dashboard alongside the raw rolling Sharpe.

---

## Study HHHHH — Consecutive losing streak distribution

### Why (research grounding)
For the operator's psychological resilience and capital planning, knowing the
distribution of **consecutive losing-day streaks** is as important as knowing
the average Sharpe. A strategy with Sharpe 1.35 will still have losing streaks.
The question: "What is the typical and worst-case consecutive losing-day streak?"

For a process with win-rate `p` (fraction of positive days), the geometric
distribution gives the expected streak length: `E[streak] = 1 / (1 − p)`. For
a 65% win rate, `E[streak] ≈ 2.9 days`. But with fat tails, extreme streaks
are more likely than the geometric distribution predicts.

Knowing the 95th-percentile streak (e.g., "you will likely experience at most
14 consecutive losing days in your first year") is essential for setting
psychological expectations and for calibrating the circuit breaker patience
threshold.

### Mechanism
From the backtest daily return series:
1. Identify all losing streaks (consecutive negative days).
2. Compute the distribution: mean, std, maximum, and 5th/25th/75th/95th percentiles
   of streak length.
3. Compare to the geometric distribution prediction under the empirical win rate.
4. Also compute "losing dollar streaks" (consecutive days where cumulative dollar
   P&L is negative, not just consecutive losing days) — more relevant for capital
   planning.

### Files (research only)
- `analysis/research/research_losing_streaks.py` — streak detection, distribution
  analysis, geometric vs. empirical comparison; writeup
  `analysis/research_losing_streaks.md`.

### Falsification / acceptance bar
- **Not falsifiable** — reporting study. Acceptance bar: report the 95th-percentile
  streak and compare to the geometric distribution prediction. If the empirical
  95th-percentile is > 2× the geometric prediction, the fat tails are materially
  extending streak lengths — flag this for the deployment expectations document.
- **Deliverable:** "The longest historical losing streak is N days. The 95th-
  percentile streak (expected to be exceeded < once per year) is M days."

## Sources (this round)
- Rolling Sharpe bias correction / Lo (2002): <https://www.pm-research.com/content/iijfandd/18/4/36>
- Losing streak distribution / practitioner: CTA performance reporting
- Geometric distribution of runs: standard probability reference

---

## Study IIIII — Per-asset performance across crypto market structure periods

### Why (research grounding)
The full-sample Sharpe of 1.35 aggregates over periods with very different crypto
market structures:
- **2020–2021:** retail-driven bull run, high trend persistence, low institutional presence.
- **2022:** institutional liquidation (3AC, Celsius, FTX), contagion, correlated crash.
- **2023:** recovery, ETF speculation, BTC dominance.
- **2024:** halving, first spot Bitcoin ETFs, institutional inflows.
- **2025–2026:** post-halving normalization, possible rate environment changes.

If the strategy's edge is driven by retail-momentum (2020-2021), and the market
has become more institutionally driven (2024+), the full-sample Sharpe overstates
forward performance expectations. Conversely, if the edge survives across all
structural periods, it is robust to market evolution.

This extends Study JJJ (Chow break test, which tests specific breakpoint dates)
by providing a descriptive performance breakdown across natural market phases.

### Mechanism
Define structural periods based on well-known market events:
1. 2020-01-01 to 2021-11-30 (bull run).
2. 2021-12-01 to 2022-12-31 (bear market, multi-crisis).
3. 2023-01-01 to 2023-12-31 (recovery).
4. 2024-01-01 to 2024-12-31 (ETF era).
5. 2025-01-01 onwards (current).

Report per-asset Sharpe (SOL, ETH, BTC) and portfolio Sharpe for each period.
Also report the dominant driver (which asset contributed most in each period).

### Files (research only)
- `analysis/research/research_market_structure.py` — period-based performance split,
  per-asset table; writeup `analysis/research_market_structure.md`.

### Falsification / acceptance bar
- **Not falsifiable** — descriptive study. Acceptance bar: report Sharpe for all
  five periods for all four series (3 assets + portfolio). If any single period
  drives > 60% of the total Sharpe, flag as concentration risk.
- **Deliverable:** a per-period performance table for the deployment risk report,
  with a qualitative assessment of whether the strategy's edge is structural or
  cyclical.

---

## Study JJJJJ — Intraday vs. overnight return decomposition

### Why (research grounding)
Academic equity research shows that most equity market returns accrue overnight
(while US markets are closed), not intraday. For crypto (24/7 market), the
equivalent split is: **US-session returns** (16:00–00:00 UTC, when US desks are
active) vs. **Asian/off-session returns** (00:00–08:00 UTC). The TSMOM signal
captures the 720h trend regardless of which session generates it; but if most
of the trend's P&L comes from one session, the strategy's alpha has session
concentration risk.

This study decomposes the 720h rolling return into: (a) returns accumulated during
US session hours and (b) returns during off-session hours. If TSMOM's alpha is
primarily a US-session effect, it may be captured more efficiently with an
intraday strategy rather than a 24h holding.

### Mechanism
Define "US session" as 13:00–23:00 UTC (US market hours) and "off session" as
23:00–13:00 UTC. For each daily bar:
- `US_session_return[t]` = log(close_23_UTC / close_13_UTC).
- `off_session_return[t]` = log(close_13_UTC_{t} / close_23_UTC_{t-1}).

Compute the running Sharpe of the TSMOM signal conditioned on US vs. off-session:
does the signal have higher IC for US-session returns or off-session returns?

Also compute: what fraction of the total 720h return in each direction comes from
US vs. off-session hours?

### Files (research only)
- `analysis/research/research_intraday_decomp.py` — session-based return split,
  IC by session, P&L decomposition; writeup `analysis/research_intraday_decomp.md`.

### Falsification / acceptance bar
- **Session return data at 1h resolution required:** this study needs 1h OHLCV
  bars to identify specific session returns. If hourly data is unavailable for
  some period, note the limitation.
- **No significant session concentration:** if US-session and off-session returns
  contribute approximately equally to the total P&L (within 60/40 split), the
  strategy has no session concentration risk — a positive finding. If > 75% comes
  from one session, flag as session-concentrated.
- **Connection to Study I:** cross-reference with the optimal rebalance hour (Study I).
  If the optimal rebalance hour falls at the session boundary, the two studies are
  related — note this.

## Sources (this round)
- Crypto market structure periods: practitioner reference (CoinGecko / Messari reports)
- Intraday vs. overnight returns / Barclay & Hendershott (2003, RFS): <https://academic.oup.com/rfs/article-abstract/16/4/1553/1598993>
- Session effects in crypto: <https://www.sciencedirect.com/science/article/pii/S1057521920301253>

---

## Study KKKKK — ARCH LM test: confirming vol clustering for GARCH model justification

### Why (research grounding)
Study N (EWMA/GARCH vol forecast) proposes replacing the trailing realized vol with
a GARCH(1,1) one-step-ahead forecast. But GARCH is only justified if the return
series exhibits **ARCH effects** — that is, if large returns today predict large
returns tomorrow (volatility clustering). If the crypto perp returns do NOT exhibit
ARCH effects, GARCH adds computational complexity without a corresponding benefit,
and the simpler EWMA (which also models vol clustering but with fewer parameters)
is preferred.

The **ARCH LM test** (Engle 1982) formally tests the null hypothesis of no ARCH
effects: regress squared residuals on their lags and test whether the coefficients
are jointly zero (LM statistic follows χ² under the null). If the test rejects
(p < 0.05), ARCH effects are confirmed and GARCH is justified. If it fails to
reject, the return distribution is conditionally homoskedastic and Study N's GARCH
should be replaced with EWMA only.

### Mechanism
For each asset's 1h log-return series: run the ARCH LM test at lags 1, 5, 10, 24.
Use `statsmodels.stats.diagnostic.het_arch`. Report the test statistic and p-value
per lag per asset. Also run the test on the daily portfolio returns.

### Files (research only)
- `analysis/research/research_arch_test.py` — ARCH LM test per asset and portfolio,
  recommendation for Study N; writeup `analysis/research_arch_test.md`.

### Falsification / acceptance bar
- **If ARCH effects not significant:** conclude that GARCH is not justified for
  this return series; Study N should focus on EWMA only and drop the GARCH option.
- **If ARCH effects confirmed (p < 0.05):** confirm GARCH is justified and
  provide this test result as the empirical basis for Study N's adoption.

---

## Study LLLLL — Macro conditioning: performance in high vs. low rate environments

### Why (research grounding)
2022 saw both the most severe crypto bear market and the fastest US interest rate
hiking cycle since the 1980s (Fed Funds Rate from 0.25% to 4.5% in 12 months).
The correlation between crypto returns and macro variables (DXY, real rates, equity
vol) increased significantly in this period. If TSMOM's alpha is sensitive to the
macro rate environment, the operator should adjust expectations accordingly.

The Study GGGG (traditional asset correlations) computes the full-sample correlation
with SPY/TLT/GLD. This study extends that analysis by **conditioning on the rate
environment**: high rates (US 10y real yield > 1.5%) vs. low rates (< 1.5%).

If TSMOM performs worse in high-rate environments, this is a macro risk factor
that should inform the deployment decision and possibly trigger a position reduction
when real rates rise rapidly.

### Mechanism
Download US 10y TIPS yield (real rate) from FRED (`DGS10` − `T10YIE` or the direct
TIPS yield `DFII10`). Define "high rate regime" as trailing 30d average real yield
> 1.5% and "low rate regime" as < 0.5%. For each regime, compute TSMOM Sharpe,
max-DD, and correlation with SPY.

Also compute the correlation between `Δreal_rate` (change in real yield over the
past 30 days) and the TSMOM portfolio return over the next 30 days.

### Files (research only)
- `analysis/research/research_macro_rate.py` — FRED real yield download, regime
  conditioning, performance table; writeup `analysis/research_macro_rate.md`.

### Falsification / acceptance bar
- **Data availability:** if TIPS yield data from FRED covers < 80% of the backtest
  period, flag and run on the available sub-period only.
- **Regime-conditional Sharpe:** if Sharpe in the high-rate regime is < 0.5 AND
  the sample is ≥ 12 months, this is a material finding — the strategy's edge may
  be rate-dependent. Recommend adding real-rate level as a monitoring variable.
- **Predictive correlation:** if `corr(Δreal_rate, next_30d_TSMOM_return)` is
  significant (p < 0.10, HAC), the macro rate is a TSMOM performance predictor
  — add to the composite regime health score (Study BBB).

## Sources (this round)
- ARCH LM test / Engle (1982, Econometrica): <https://www.jstor.org/stable/1912773>
- Real interest rates and crypto / Bianchi & Tamoni (2022): <https://papers.ssrn.com/vol3/papers.cfm?abstract_id=3866576>
- FRED TIPS yield data: <https://fred.stlouisfed.org/series/DFII10>

---

## Study MMMMM — Long vs. short leg P&L attribution

### Why (research grounding)
TSMOM generates both long signals (when the 720h trailing return is positive) and
short signals (when negative). Study DDD decomposed P&L into signal × vol-target ×
allocation. This study decomposes further: within the signal component, how much
comes from *long positions* vs. *short positions*?

If the strategy earns 80% of its alpha from long legs and only 20% from short legs,
it is effectively a long-biased strategy with a small short hedge. The implications:
- **Long-only operation is viable:** running a long-only version (Study B tested
  a long-bias gate) would retain most of the alpha with simpler regulatory treatment.
- **Short quality is low:** if shorts consistently lose or are near-breakeven, the
  strategy is better characterised as "long momentum with opportunistic hedges."

Separately, attributing *drawdowns* to long vs. short legs: if most drawdown comes
from being long in bear markets (expected), the drawdown is a price to pay for
long alpha; if most comes from being short during rallies, the shorts are a liability.

### Mechanism
For each daily bar, split the portfolio P&L into: `PnL_long[t] = sum_i (return_i × w_i if w_i > 0)`,
`PnL_short[t] = sum_i (return_i × w_i if w_i < 0)`. Sum over the full sample.
Compute the long Sharpe, short Sharpe, and the correlation between long and short
daily P&L (negative = they hedge each other; positive = both move together).

Report: the fraction of total Sharpe from long vs. short legs, the fraction of
max-DD attributable to long legs.

### Files (research only)
- `analysis/research/research_long_short_attr.py` — long/short P&L split, Sharpe
  attribution, DD attribution; writeup `analysis/research_long_short_attr.md`.

### Falsification / acceptance bar
- **Accounting identity:** `PnL_long + PnL_short = total_PnL`. Assert.
- **If short Sharpe < 0:** short positions are destroying value; recommend
  testing a long-only version (Study B's gate, permanently enabled).
- **If short Sharpe > 0 but << long Sharpe:** shorts add marginal value; report
  whether the Sharpe improvement from keeping shorts justifies the complexity.

---

## Study NNNNN — BTC dominance as a per-asset momentum quality conditioning variable

### Why (research grounding)
BTC dominance (BTC.D) was refuted as a *standalone alpha signal* (Study R1 of the
crypto alpha batch — "BTC.D: artifact"). But using BTC.D as a *conditioning variable
for the quality of per-asset momentum signals* is a different hypothesis.

The mechanism: when BTC.D is rising (risk-off, money flowing out of alts into BTC),
ETH and SOL momentum signals tend to be noise-contaminated (alts correlate with BTC
direction, not their own trend). When BTC.D is falling (alt season, money flowing
into alts), ETH and SOL have cleaner trend signals.

This is testing `IC(signal_ETH, signal_SOL) | BTC.D_regime` — not using BTC.D as
a predictor of returns, but using it to condition the *quality* of the momentum
signal for the alt sleeves.

Different from Study R1 (BTC.D → return, refuted) because this is BTC.D →
IC/signal_quality (a different causal model).

### Mechanism
Compute `BTC.D[t]` = BTC rolling market cap / total market cap proxy (BTC price ×
estimated BTC supply / total crypto market proxy from the available data; if the
precise market cap series is unavailable, use a proxy: BTC 720h Sharpe > ETH/SOL
720h Sharpe as a BTC-dominant flag).

For each BTC.D regime (high vs. low), compute `IC(signal_ETH)` and `IC(signal_SOL)`
separately. Test whether IC is significantly different across regimes.

### Files (research only)
- `analysis/research/research_btcd_conditioning.py` — BTC.D proxy, IC by regime,
  significance test; writeup `analysis/research_btcd_conditioning.md`.

### Falsification / acceptance bar
- **R1 independence check:** partial correlation of `IC(ETH signal)` with BTC.D
  after controlling for the BTC 720h return must be non-negligible. If partial
  correlation ≈ 0, BTC.D provides no information beyond BTC momentum — refute.
- **Significant IC difference required:** IC in low-BTC.D regime must be > IC in
  high-BTC.D regime at p < 0.10 (Newey-West) for at least one alt asset (ETH or SOL).
  If not, refute BTC.D as a conditioning variable.

## Sources (this round)
- Long vs. short momentum attribution: Asness, Moskowitz & Pedersen (2013, JF)
- BTC dominance and altcoin cycles: practitioner reference (crypto market analysis)
- Conditional alpha quality in factor models: Ferson & Harvey (1993, cited in SSS)
