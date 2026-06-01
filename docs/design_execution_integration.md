# Design — Execution integration (stage ⑤): book targets → AC schedules

> Status: **design + implementation** (`execution/scheduler.py`).
> Author: Strategy Architect (Session 13). Closes the one gap left open by Book v2
> (#245): the book layer stops at *desired* weights; this turns the desired-vs-live
> **delta** into per-leg Almgren–Chriss child-order schedules.

## 1. Where this sits

```
 book layer (#245)           THIS layer                 broker (existing)
 latest_book_targets ─► target contracts          ┌► maker-first / TWAP
                          │                        │   per child slice
 live positions ───────► current contracts        │
                          │                        │
                          ▼                        │
                 plan_rebalance(current, target,   │
                   market, config)                 │
                          │  per leg:              │
                          │   Δ = target − current │
                          │   no-trade band        │
                          │   urgency → λ          │
                          │   AC trajectory ───────┘
                          ▼
                 {symbol: LegPlan(schedule, est_cost, est_var)}
```

The book layer (⑤'s input) is **weight**-space; the live trader already converts
weights → contracts using equity and price. So this adapter operates on
**contracts** — it is deliberately decoupled from *how* the target was formed
(TSMOM, ensemble, HRP, regime — all upstream) and only answers *how to trade the
delta*. Each leg's schedule is then fed slice-by-slice to the existing
maker-first / TWAP executor in `execution/broker.py`.

## 2. What it computes, per leg

For each symbol `s` with current contracts `c_s` and target contracts `t_s`:

1. **Delta** `Δ_s = t_s − c_s` (signed; >0 buy, <0 sell/cover).
2. **No-trade band.** If `|Δ_s| < band` (absolute, or a fraction of `|c_s|`),
   **skip** the leg — re-trading tiny deltas just pays spread for noise. This is
   the execution-side complement to the book's daily rebalance throttle and
   directly protects the ~10.5 % break-even maker-fill (`EXECUTION_FINDINGS.md`).
3. **Urgency → λ.** One dial chosen by *why* we are trading:
   - routine daily rebalance → `urgency ≈ 0.3` (cheap, TWAP-ish);
   - circuit-breaker de-risk / emergency close → `urgency ≈ 0.9` (fast).
   The book layer's regime gate flipping to cash is the canonical high-urgency
   trigger: when the gate closes, the resulting large negative delta should be
   executed *fast*, not stretched.
4. **AC schedule.** `ACParams.from_market(sigma_s, spread_s, adv_s, urgency)` then
   `optimal_trajectory(Δ_s, n_intervals, tau, params)` — the sinh trajectory that
   trades off impact vs timing risk. Sign-preserving (a buy schedules a buy).
5. **Cost estimate.** `expected_cost` + `cost_variance` for the leg, so the caller
   can see the modelled implementation shortfall *before* sending anything.

## 3. API (`execution/scheduler.py`)

```python
@dataclass
class SchedulerConfig:
    n_intervals: int = 12         # child slices per rebalance
    tau: float = 1.0              # interval length (bars)
    no_trade_band: float = 0.0    # skip |Δ| below this many contracts
    no_trade_frac: float = 0.0    # ...or below this fraction of |current| (max of the two)
    urgency: float = 0.3          # 0≈TWAP … 1≈immediate
    lam_min / lam_max             # urgency→λ endpoints (passed through to from_market)

@dataclass
class LegPlan:
    symbol: str; delta: float; schedule: Schedule
    est_cost: float; est_variance: float; urgency: float

def plan_rebalance(
    current: dict[str, float],     # symbol → current contracts
    target: dict[str, float],      # symbol → target contracts (from the book layer)
    market: dict[str, dict],       # symbol → {"sigma","spread","adv"} for AC
    config: SchedulerConfig | None = None,
) -> dict:
    # → {"legs": {sym: LegPlan}, "skipped": [sym,...],
    #    "gross_turnover": float, "est_total_cost": float}
```

`market[s]` carries the three quantities AC needs (`sigma` = price vol per
interval, `spread` = full bid/ask, `adv` = traded volume per interval) — all
already available on the live path (`realised_vol`, `Broker.best_quote`, recent
volume). The adapter does **not** fetch anything; it is a pure function of its
inputs, so it is fully unit-testable and deterministic.

## 4. Design choices & why

- **Contracts, not weights.** Keeps the adapter ignorant of equity/price and of
  *how* the target was formed — single responsibility: schedule a delta. The
  weight→contract conversion stays in the live trader where equity lives.
- **No-trade band here AND in the book.** The book throttles *when* weights
  update (daily); this throttles *whether* a small resulting delta is worth
  trading at all. Two different jobs; both protect net-of-cost Sharpe.
- **Urgency is the only knob the caller must think about.** Everything else
  (λ, trajectory curvature, slice sizes) follows from urgency + market state, so
  the daemon passes intent (`routine` vs `emergency`) and gets a correct schedule.
- **Estimate before send.** Returning modelled cost/variance per leg lets the
  daemon log the expected shortfall and, if desired, gate on it — observability
  the maker-first path (next_improvements Item 3) wants anyway.

## 5. Acceptance bar / invariants (`tests/test_scheduler.py`)

- a leg with `current == target` is **skipped** (zero delta);
- `|Δ| < no_trade_band` ⇒ skipped; `|Δ| ≥ band` ⇒ planned;
- each leg's `schedule.trades` sums to its `Δ` (conservation), sign preserved;
- higher `urgency` ⇒ more front-loaded first slice (inherited from AC);
- `gross_turnover` == Σ|Δ| over planned legs; `skipped` lists exactly the
  banded/zero legs;
- empty/missing symbols handled (a symbol only in `target` ⇒ open from 0; only in
  `current` ⇒ close to 0).

## 6. Not in scope

- The actual order placement (maker-first / TWAP) — that is `execution/broker.py`;
  this layer produces the *schedule* it consumes.
- η, γ calibration — uses `ACParams.from_market`'s conservative prior until the
  `executions` table (Item 3) has realised slippage-vs-rate data to fit.
- Intra-slice re-planning — a schedule is computed per rebalance; adapting it
  mid-flight to fills is the broker/Item-3 adverse-drift logic's job.

## 7. Sequencing

Stacks on #245 (book layer) and #168 (`execution/optimal.py`). Ships as a pure
planner the daemon *may* call; the default live path is unchanged until the
weight→contract wiring and η,γ calibration are in place. First experiment: replay
historical rebalances through `plan_rebalance` and compare modelled shortfall of
`urgency=0.3` vs a naive all-at-once cross.
```
