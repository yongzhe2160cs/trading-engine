# Design — Regime Classifier (TSMOM ↔ cash)

> Status: **design** (implementation in a follow-up; see §7).
> Author: Strategy Architect (Session 13).

## 0. Read this first: the project already refuted naive regime gating

Session 8 tested a 2-state Gaussian HMM (pure-numpy Baum-Welch, causal forward
filter) on the Kaufman efficiency ratio as a TSMOM trend/mean-revert gate. Result
(memory `session8_alpha_combinations`, R3):

> **Gating HALVES in-sample Sharpe (1.54 → 0.92), OOS −3.08.** Horizon mismatch:
> a 48h regime filter flattens the book during chop *inside* an intact 720h
> trend.

And the durable lesson (R1/R5): **inverse-vol position sizing already absorbs
vol-level and vol-of-vol regime effects.** So a regime classifier that gates on
volatility, or on a fast trend/chop oscillator, is re-deriving information the
book already prices — and adds OOS-fragile timing risk on top.

A regime classifier in this project is therefore only defensible if it satisfies
**all three** conditions below. This design is built around them; anything that
fails them should not be shipped.

## 1. The three conditions for a *defensible* regime gate

1. **Horizon-matched.** The regime state must change on the *same timescale as
   the trade*, not faster. TSMOM trades a 720h (30-day) signal rebalanced daily.
   A gate that toggles every 48h will, with certainty, flatten the book inside
   intact trends (R3). The regime estimator must use a **slow** window (≥ the
   TSMOM lookback) and **hysteresis** so it cannot flicker.
2. **Orthogonal to vol-targeting.** The gate must key on something inverse-vol
   sizing does *not* already capture. Volatility level and vol-of-vol are out
   (R1/R5). What remains: **sustained, broad market structure** — specifically a
   *crisis/deleveraging* state where (a) cross-asset correlation spikes toward 1
   (diversification fails) *and* (b) the trend signal itself is being whipsawed
   (momentum crashes). This is the "momentum crash" regime of Daniel & Moskowitz
   (2016), which is *not* the same as "high vol."
3. **Cash, only as a tail control.** The gate's job is not to time chop. It is to
   step out of the way during the rare, persistent states where trend-following
   structurally loses money (post-crash sharp reversals). It should be **closed
   (cash) a small fraction of the time** (target ≲ 10–15%), with the burden of
   proof on *closing*, not on staying invested.

If the gate is on > ~20% of the sample, it has reverted to a chop-timer and will
reproduce R3 — that is an automatic design failure, checked in validation.

## 2. Specification — a slow, hysteretic, rule-based crisis gate

Rule-based, **not** an HMM. The HMM's latent-state inference is exactly what made
R3 flicker (the Viterbi/forward path switches on local likelihood). A transparent
rule with explicit persistence is both more robust and auditable. (An HMM variant
is kept in §6 as a documented alternative, parameterised so its dwell time is
forced long — but the rule is the recommendation.)

### 2.1 Inputs (all causal, on the daily-rebalanced grid)

For the book of `N` assets with TSMOM net-return sleeves `r_i(t)`:

- **Trend health** `H(t)`: the rolling Sharpe of the *book* over a slow window
  `W_H` (default 720 bars). Trend-following crashes show up as a sustained
  *negative* book Sharpe — the strategy's own equity rolling over, which is the
  most direct possible signal that the edge is currently absent.
- **Correlation stress** `ρ̄(t)`: the average pairwise correlation of the sleeve
  returns over `W_ρ` (default 336 bars). ρ̄ → 1 is the "diversification has
  failed" tell that precedes/accompanies deleveraging cascades in crypto.
- **Drawdown depth** `DD(t)`: the book's current drawdown from its trailing peak.

### 2.2 State machine (hysteresis is the whole point)

Two states: `RISK_ON` (TSMOM fully active, gate=1) and `RISK_OFF` (cash, gate=0).
Transitions require a condition to hold for `persist` consecutive bars (default
72 bars ≈ 3 days) — this is the hysteresis that prevents R3-style flicker:

```
enter RISK_OFF  when, for `persist` consecutive bars:
        H(t) < h_off            (book trend health decisively negative)
    AND ρ̄(t) > rho_off          (correlations clustered — diversification gone)
    [optionally AND DD(t) < dd_off]

return RISK_ON  when, for `persist` consecutive bars:
        H(t) > h_on             (h_on > h_off → a deadband, no chattering)
     OR ρ̄(t) < rho_on
```

`h_off < h_on` and `rho_on < rho_off` create an explicit **deadband**: once in
cash, you require a clearly *better* reading to re-enter than the reading that
ejected you. The default thresholds are set conservatively so RISK_OFF is rare
(condition 3): `h_off=−0.5, h_on=0.0, rho_off=0.75, rho_on=0.6, persist=72`.

### 2.3 Output

A `gate ∈ {0,1}` Series, consumed by the ensemble as a **hard gate**
(`Component(kind="modulating", is_gate=True)` in `strategy/ensemble.py`). The gate
multiplies the whole book to cash; it never changes any sleeve's direction or
relative size. Because it is a `is_gate` component, the ensemble applies it
regardless of DSR — it is a *risk control*, not an alpha claim, and is justified
by tail-management, not by improving average Sharpe.

## 3. Why this can clear the bar R3 failed

- **Horizon-matched:** `W_H ≥ TSMOM lookback` and `persist=72` mean the state
  cannot toggle inside a 720h trend the way the 48h efficiency-ratio HMM did.
- **Orthogonal:** it keys on *negative book Sharpe + correlation clustering*, not
  on volatility — information inverse-vol sizing does not already hold.
- **Tail-only:** the deadband + rarity target keep it out of the chop-timing
  regime that destroys trend edge.

These are necessary, not sufficient. The honest prior, given R3 and the "vol-
targeting already absorbs regimes" lesson, is that **this too may fail OOS** —
the gate must prove a Calmar/max-DD improvement on the 6-month holdout *net of
the cash drag* before it ships, and ships OFF by default like every other
overlay.

## 4. Acceptance bar / invariants

- `gate ≡ 1` everywhere → ensemble book is **bit-for-bit** pure TSMOM (regression).
- Fraction of bars in RISK_OFF ≤ 20% on the full sample (else it is a chop-timer;
  fail).
- No transition occurs unless its trigger held for `persist` consecutive bars
  (hysteresis invariant — unit-testable on synthetic step inputs).
- On the validated BTC/ETH/SOL book, RISK_OFF episodes line up with known crypto
  deleveraging windows (2022 LUNA/3AC, FTX) — a face-validity check, not a fit.
- 6-month OOS: max-DD strictly improves and OOS Sharpe does **not** fall below
  the pure-TSMOM holdout (the standing project bar). If it cannot clear this, the
  finding is "regime gating refuted *again*, now with the horizon-matched
  variant" — a publishable negative result, consistent with how the project
  treats refutations as first-class output.

## 5. Implementation surface (follow-up PR)

`strategy/regime.py`, pure numpy/pandas:

```python
@dataclass
class RegimeParams:
    w_health: int = 720; w_corr: int = 336
    h_off: float = -0.5; h_on: float = 0.0
    rho_off: float = 0.75; rho_on: float = 0.6
    persist: int = 72; dd_off: float | None = None
    bars_per_year: int = 24 * 365

def book_trend_health(sleeve_returns: pd.DataFrame, w: int, bars_per_year: int) -> pd.Series
def avg_pairwise_corr(sleeve_returns: pd.DataFrame, w: int) -> pd.Series
def regime_gate(sleeve_returns: pd.DataFrame, p: RegimeParams) -> pd.Series   # {0,1}, hysteretic
```

`regime_gate` returns the `{0,1}` Series that drops straight into
`ensemble.Component(name="regime", kind="modulating", series=gate, is_gate=True)`.
No persisted state: the gate is a deterministic function of the trailing sleeve
returns, so a daemon restart recomputes it identically.

## 6. Documented alternative — long-dwell HMM (not recommended)

If a probabilistic state is wanted, reuse the Session-8 pure-numpy Baum-Welch but
**force long dwell times** by (a) fitting on slow features (book rolling Sharpe +
ρ̄, not the 48h efficiency ratio) and (b) flooring the transition self-loop
probabilities (e.g. `P(stay) ≥ 0.98`) so expected dwell ≥ ~50 bars. This addresses
R3's flicker but reintroduces latent-state estimation risk; the transparent rule
in §2 is preferred precisely because its persistence is explicit rather than
inferred.

## 7. Status & sequencing

Design only in this PR (the implementation is deferred so each module lands with
focused tests). It depends on the sleeve-return frame already produced by
`analysis.portfolio_opt.sleeve_returns`, and plugs into the ensemble via the
`is_gate` path implemented in `strategy/ensemble.py` (this PR). Ship order:
ensemble (done) → regime gate → A/B on the 6-month holdout.
```
