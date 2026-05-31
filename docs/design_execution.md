# Design — Optimal Execution (Almgren–Chriss)

> Status: **design + core implementation** (`execution/optimal.py`).
> Author: Strategy Architect (Session 13). Builds on `docs/EXECUTION_FINDINGS.md`,
> `execution/broker.py` (PostOnly maker-first + TWAP), and `next_improvements.md`
> Item 3 (adverse-selection guards).

## 1. Where this fits

The project already has **micro**-level execution: a maker-first PostOnly path
that rests on the near side and re-quotes, with a taker fallback (PR #120), plus
a TWAP splitter for large orders. What it lacks is the **scheduling** layer above
them: given a target position change of `X` contracts, *how should the order be
sliced over time* to trade off market-impact cost against the timing risk of
holding an unexecuted position while the price moves?

TWAP answers "slice evenly." That is optimal only in the risk-neutral limit.
Almgren–Chriss (2000) gives the *risk-aware* schedule: it front-loads execution
when you are urgent (high timing risk, high vol) and stretches it out when impact
dominates. The maker-first path is then the **per-slice** executor; this module
decides **how big each slice is and when**.

```
   target Δposition  ──►  execution/optimal.py   ──►  per-slice child orders
   (TSMOM rebalance)      (AC schedule: how much,        │
                           how fast — urgency vs impact) ▼
                                              execution/broker.py
                                          (maker-first / TWAP per slice)
```

## 2. The model

Liquidate (or acquire) `X` contracts over horizon `T`, split into `N` intervals
of length `τ = T/N`. Let `x_k` be the holdings remaining after interval `k`
(`x_0 = X`, `x_N = 0`) and `n_k = x_{k-1} − x_k` the shares traded in interval
`k`.

**Cost components** (per the standard linear-impact AC model):

- **Temporary impact** — trading `n_k` over `τ` moves your *own* fill price by
  `h(n_k/τ) = ε·sgn(n_k) + η·(n_k/τ)`. The `ε` term is the half-spread / fixed
  cost; `η` is the temporary-impact coefficient (price per unit rate). Cost of
  the slice ≈ `n_k·(ε + η·n_k/τ)`.
- **Permanent impact** — `g(n_k/τ) = γ·(n_k/τ)` per share, a lasting shift the
  trade leaves in the book.
- **Timing risk** — while you still hold `x_k`, the price moves with volatility
  `σ` (per interval). The execution's variance is `σ²·Σ_k τ·x_k²`.

**Objective.** Minimise a mean–variance utility of implementation shortfall:

```
   minimise   E[cost]  +  λ · Var[cost]
```

`λ ≥ 0` is risk aversion: `λ=0` → minimise expected cost only (→ TWAP);
`λ→∞` → minimise variance (→ trade everything immediately).

## 3. Closed-form solution

AC show the optimiser is a hyperbolic trajectory. With

```
   η̃  = η · (1 − γτ / (2η))                 # impact net of permanent part
   κ̃² = λ σ² / η̃
   κ   = (1/τ) · arccosh( κ̃²τ²/2 + 1 )        # decay rate
```

the optimal **holdings** trajectory is

```
   x_k = X · sinh( κ (T − t_k) ) / sinh( κ T ),     t_k = k·τ
```

and the optimal **trade list** is

```
   n_k = X · ( 2 sinh(κτ/2) / sinh(κT) ) · cosh( κ (T − t_{k-1/2}) )
```

Limiting behaviour (both are unit-tested invariants):

- `λ → 0` ⇒ `κ → 0` ⇒ `x_k → X·(1 − k/N)` — **linear liquidation = TWAP.**
- `λ → ∞` ⇒ `κ → ∞` ⇒ `x_k → 0` for `k ≥ 1` — **immediate execution.**

The "half-life" of the schedule is `1/κ`: trade faster than this and you over-pay
impact, slower and you over-eat risk. Reporting `1/κ` gives a human-readable
"this order should mostly complete in ~M bars" read.

## 4. From "urgency" to λ (the operator knob)

`λ` is not intuitive; `urgency ∈ [0,1]` is. We expose a monotone map so the live
caller passes urgency and the module picks `λ`:

```
   λ(urgency) = λ_min · (λ_max / λ_min) ** urgency        # log-spaced
```

with `urgency=0` ≈ TWAP and `urgency=1` ≈ near-immediate. Defaults are calibrated
so that at the daily-rebalance horizon a routine TSMOM rebalance (small `X`
relative to ADV) lands around `urgency≈0.3`, while a circuit-breaker
de-risking / emergency-close uses `urgency≈0.9`. This is the single dial the
daemon sets based on *why* it is trading.

## 5. Calibration of impact coefficients

`η, γ, ε, σ` are in price-per-contract units and must be estimated from data, not
guessed. The honest, light-compute path (per the session mandate):

- `σ`: the per-bar realised vol already computed in `strategy/tsmom.py`
  (`realised_vol`), converted to price units — reuse it, do not re-estimate.
- `ε`: half the typical bid/ask spread from `Broker.best_quote()` — already
  available on the maker-first path.
- `η, γ`: bootstrap from the `executions` table that Item 3 (next_improvements)
  adds — regress realised slippage-vs-arrival on trade-rate. Until that table has
  data, use a conservative literature prior (`γ ≈ η/10`, `η` set so a full-ADV
  trade costs ~1 day's vol) and **flag the schedule as un-calibrated** so it is
  not trusted blindly. The module ships with explicit, documented defaults and a
  `from_market()` constructor that wires σ and ε from live quotes.

## 6. Implementation surface (`execution/optimal.py`)

Pure numpy, no scipy:

```python
@dataclass
class ACParams:
    sigma: float          # price volatility per interval
    eta: float            # temporary impact coef (price per unit rate)
    gamma: float          # permanent impact coef
    epsilon: float = 0.0  # fixed / half-spread cost per unit
    risk_aversion: float  # λ

    @classmethod
    def from_market(cls, sigma, spread, adv, urgency=0.3, ...): ...   # wire from quotes

def kappa(p: ACParams, tau: float) -> float
def optimal_trajectory(total: float, n_intervals: int, tau: float, p: ACParams) -> Schedule
def expected_cost(schedule, p, tau) -> float
def cost_variance(schedule, p, tau) -> float
def urgency_to_lambda(urgency, lam_min, lam_max) -> float
def twap_schedule(total, n_intervals) -> Schedule          # the λ→0 reference
```

`Schedule` carries `holdings`, `trades`, `times`, and the diagnostic `half_life =
1/κ`. `optimal_trajectory` reduces **exactly** to `twap_schedule` when
`risk_aversion == 0` (the regression guard), and the trade list always sums to
`total` (conservation).

## 7. Acceptance bar / invariants (encoded in `tests/test_optimal_execution.py`)

- trades sum to `total`; holdings are monotone from `total` to 0;
- `risk_aversion=0` ⇒ trajectory == TWAP to 1e-9;
- increasing `risk_aversion` ⇒ more front-loaded (first trade strictly larger);
- increasing `sigma` ⇒ more front-loaded (more timing risk → trade sooner);
- increasing `eta` ⇒ flatter / more TWAP-like (impact dominates → spread out);
- `expected_cost` and `cost_variance` ≥ 0 and move in the expected directions;
- `urgency_to_lambda` monotone increasing, hits the endpoints.

## 8. Expected impact & honest caveats

The win is **a principled urgency dial** replacing the binary "TWAP or not"
choice — emergency de-risking executes fast, routine rebalances execute cheap,
both from one model. The caveat is that AC is only as good as `η, γ`: with the
universe this size and daily rebalances, routine trades are likely small vs ADV,
so the schedule will often look close to TWAP — which is the *correct* answer
there, and exactly why the model is valuable for the *non-routine* (circuit
breaker, large reallocation) cases. It ships as a scheduler the daemon *may* call;
the default rebalance path is unchanged until the `executions`-table calibration
exists.
```
