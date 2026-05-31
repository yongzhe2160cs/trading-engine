# Design — Principled Signal Ensemble

> Status: **design + core implementation** (`strategy/ensemble.py`).
> Author: Strategy Architect (Session 13).

## 1. The problem, stated honestly

The project has built several signals, but only **one survived validation**:
per-asset vol-targeted TSMOM. The others are either refuted standalone (XSMOM,
ML, funding-arb, stat-arb, the five crypto-alpha hypotheses, the five Session-8
combinations) or validated-but-Sharpe-neutral overlays (DVOL/IV, multi-TF).

So an ensemble here is **not** "average a basket of edges." It is a disciplined
way to let the *validated* TSMOM signal remain the backbone while admitting a
*neutral-or-better* overlay **only if it earns its place out of sample**. The
ensemble's job is to make adding a signal *safe* — to guarantee that a useless or
harmful component cannot degrade the book — rather than to manufacture alpha that
the components don't individually have.

This reframing is forced by the project's own history (memory
`session8_alpha_combinations`): naive combination overlays overfit in-sample and
die out-of-sample, and inverse-vol sizing already absorbs vol-level and
vol-of-vol regime information. Any ensemble design that ignores this will
reproduce R1/R5.

## 2. Design principles (each a direct response to a past failure)

1. **Backbone + overlays, not a flat average.** TSMOM is the only validated
   edge; it must dominate by construction. Overlays *modulate* it, they do not
   outvote it.
2. **Sign-preserving combination.** An overlay may scale conviction or veto, but
   may not flip the backbone's direction unless it is itself a validated
   directional signal (none currently is). This prevents a noisy ML probability
   from reversing a 720h trend (the R3 horizon-mismatch failure in disguise).
3. **Shrinkage toward the backbone.** Every overlay weight is shrunk toward
   "ignore me" (weight 0) by a factor tied to its *out-of-sample* evidence. With
   no evidence, the ensemble == pure TSMOM, bit-for-bit. This is the multiple-
   testing discipline of `docs/next_improvements.md` Item 1 applied at the
   combination layer.
4. **Causality and leak-freeness inherited.** Every component already emits a
   causal series aligned to the 1h grid; the ensemble only does pointwise
   arithmetic on them, so it cannot introduce look-ahead.

## 3. Mathematical specification

### 3.1 Component taxonomy

Each component `k` emits, at bar `t`, one of two kinds of output:

- **Directional** `g_k(t) ∈ [−1, +1]` — a signed conviction (TSMOM's blended
  sign-of-trailing-return is the canonical one; a validated XS overlay would be
  another).
- **Modulating** `m_k(t) ≥ 0` — a non-negative multiplier on conviction
  (DVOL/IV `iv_multiplier`, a regime gate ∈ {0,1}, an agreement filter). A
  modulator is sign-agnostic: it can dampen or amplify but never flip.

This is exactly the split the existing modules already make: `tsmom.direction`,
`multi_tf.combine_directions` are directional; `iv_overlay.iv_multiplier`,
`multi_tf.agreement_filter`, a regime classifier's state are modulating.

### 3.2 Directional aggregation (precision-weighted, shrunk)

Let the validated backbone be `g_0` (TSMOM). For the set `D` of directional
components, the ensemble conviction is a **shrunk, precision-weighted blend that
can never override the backbone's sign without majority validated agreement**:

```
g_ens(t) = clip(  Σ_{k∈D} a_k · g_k(t)  ,  −1, +1 )

with weights        a_k = a_0 · ρ_k                         (backbone-relative)
backbone weight     a_0 = 1
overlay credibility ρ_k = λ_k · sign_agreement_k            ∈ [0, ρ_max]
shrinkage           λ_k = max(0, (DSR_k − 0.5) / 0.5)       ∈ [0, 1]
```

- `DSR_k` is the **Deflated Sharpe Ratio** of component `k`'s *standalone*
  net-return stream (the statistic specced in `next_improvements.md` Item 1).
  `λ_k` is 0 until the component clears DSR 0.5 and ramps to 1 at DSR 1.0 — so an
  un-validated overlay contributes nothing.
- `ρ_max` (default 0.5) caps any single overlay at half the backbone's weight: no
  overlay can outvote TSMOM even at full credibility.
- `sign_agreement_k` is the rolling fraction of bars where `sign(g_k)==sign(g_0)`
  over a slow window; an overlay that *systematically disagrees* with the
  validated backbone is down-weighted, not trusted to be "contrarian alpha"
  (that claim must pass its own gate first).

Degenerate check: with no overlays, or all `λ_k = 0`, `g_ens ≡ g_0` — the
ensemble is **provably** pure TSMOM. This is the regression guard.

### 3.3 Modulating aggregation (geometric, mean-1-normalised)

Modulators combine **multiplicatively** (a veto from any one zeroes the product)
but each is normalised to have rolling mean 1, so a modulator that is "on
average neutral" does not silently de-lever the book:

```
M(t) = Π_{j∈Mod}  ( m_j(t) / mean_window(m_j) ) ^ β_j

β_j  = λ_j ∈ [0,1]          # same DSR shrinkage; a non-validated modulator → β=0 → factor 1
```

`mean_window` is a causal trailing mean. Raising to `β_j` shrinks the modulator
toward 1 (no-op) when it lacks out-of-sample evidence. A hard regime gate is the
special case `m_j ∈ {0,1}` with `β_j` forced to 1 (a gate is a risk control, not
an alpha claim — see `docs/design_regime.md` for why the gate must be *slow*).

### 3.4 Final position

```
position_ens(t) = g_ens(t) · M(t) · weight_voltarget(t)
```
where `weight_voltarget` is TSMOM's existing inverse-vol sizing (unchanged). The
ensemble touches **conviction and modulation only**; vol-targeting, the rebalance
throttle, and funding accounting stay exactly as in `strategy/tsmom.py`.

## 4. Why this is safe (the core argument)

The whole construction is engineered so that **the worst an overlay can do is
nothing**:

- a directional overlay with no evidence → `λ=0` → `a_k=0` → drops out;
- a modulator with no evidence → `β=0` → factor exactly 1 → drops out;
- a fully-credible overlay is still capped (`ρ_max`, mean-1 normalisation) so it
  *tilts* rather than *replaces* the validated edge.

This converts "should we add signal X?" from a faith-based decision into a
monotone one: adding X can only help once X clears its DSR gate, and helps
proportionally to its out-of-sample credibility. It is the antidote to the
Session-8 pattern where every overlay looked good IS and bled OOS.

## 5. Implementation surface (`strategy/ensemble.py`)

Pure functions over aligned pandas Series; no new persisted state.

```python
@dataclass
class Component:
    name: str
    kind: str            # "directional" | "modulating"
    series: pd.Series    # causal, 1h-grid-aligned
    dsr: float = 0.5     # out-of-sample credibility; 0.5 = no evidence → ignored

def shrinkage(dsr: float) -> float                      # λ = clip((dsr-0.5)/0.5, 0, 1)
def sign_agreement(g_k, g_0, window) -> pd.Series       # rolling P(sign match)
def aggregate_directional(components, backbone, rho_max=0.5, window=720) -> pd.Series
def aggregate_modulating(components, window=720) -> pd.Series
def ensemble_position(backbone_signals, components, weight, ...) -> pd.Series
```

The core (`shrinkage`, the two aggregators, and `ensemble_position`) is
implemented now; `dsr` values are supplied by the caller (from
`analysis/significance.py` once Item 1 lands, or 0.5 to disable an overlay).
Default construction with only the TSMOM backbone reproduces `tsmom_signals`'
position column exactly — the test that matters.

## 6. Validation plan (light compute, per the session mandate)

1. **Regression:** ensemble with backbone only == `tsmom_signals.position` to
   1e-12 on real BTC/ETH/SOL. (Unit-testable, no backtest.)
2. **Neutrality:** a random-noise overlay with `dsr=0.5` leaves the book
   bit-identical; with an inflated `dsr` it tilts but the **6-month OOS** Sharpe
   must not fall below the pure-TSMOM holdout (the project's standing bar).
3. **Only then** consider feeding a *real* component's DSR. No component is
   wired in by default — the ensemble ships inert, exactly like the IV overlay.

## 7. Relationship to existing modules

This is the *combination layer* the project lacked; it does not replace any
signal. `strategy/tsmom.py` stays the backbone; `iv_overlay`, `multi_tf` become
candidate `Component`s; a future validated XS overlay (backlog item) or the
regime gate (`design_regime.md`) plug in through the same `Component` interface.
The ensemble is the one place where "add a signal" is finally a *bounded-risk*
operation.
```
