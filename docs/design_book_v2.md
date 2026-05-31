# Design — Book v2: the unified composition layer

> Status: **design + implementation** (`strategy/book.py`, `tests/test_book.py`).
> Author: Strategy Architect (Session 13). Capstone of the architecture-v2 series
> (HRP #168, ensemble #168, regime #176, Almgren–Chriss execution #168).

## 1. Why this exists

The four architecture-v2 modules are each useful in isolation, but on their own
they are just *parts*. HRP produces capital weights, the ensemble modulates a
sleeve's conviction, the regime gate emits {0,1}, Almgren–Chriss schedules a
child-order list. Nothing yet says **in what order they compose**, **what each one
is allowed to touch**, and **how the whole stack stays leak-free**. That is this
layer: a single, explicit decision function that turns the per-asset OHLCV book
into one set of executable target weights — the "next-generation book" the series
was building toward.

It is deliberately a *composition* of already-validated pieces, not a new edge.
The only thing it can do that the pieces can't is **assemble them wrong**; the
whole design is about making the assembly correct and auditable.

## 2. The pipeline (and the contract at each stage)

```
 data{sym: OHLCV}
        │
        ▼  (per sleeve, causal — prices through t)
 ① tsmom_signals(df_s)                      → direction_s, weight_s   [strategy/tsmom]
        │
        ▼  (per sleeve — modulate conviction only)
 ② ensemble_position(sig_s, overlays_s)     → pos_s = g_ens·M·weight  [strategy/ensemble]
        │                                      (overlays shrunk by DSR; ∅ ⇒ pos_s = tsmom position)
        │
        │   sleeve_returns(data)  ─────────►  r_s(t)   [analysis/portfolio_opt]
        │                                      │  (realised t→t+1; used only through t-1)
        ▼                                      ▼
 ③ HRP capital weights  W_s(t)  ◄── rolling, leak-free exclusive window  [strategy/hrp]
        │                                      │
        ▼                                      ▼
 ④ regime gate  gate(t) ∈ {0,1}  ◄── book trend-health + ρ̄, shifted 1 bar  [strategy/regime]
        │
        ▼  compose
   target_s(t) = gate(t) · W_s(t) · pos_s(t)
        │
        ▼  (per rebalance, on the Δ between target and live book)
 ⑤ Almgren–Chriss schedule  →  child slices  [execution/optimal]  →  maker-first executor
```

**The composition identity** — the single equation the whole layer computes:

```
   target_s(t) = gate(t) · W_s(t) · pos_s(t)
```

- `pos_s(t)` — the sleeve's *own* signed exposure as a fraction of the sleeve's
  capital (vol-targeted, ensemble-modulated). Decided from prices through `t`.
- `W_s(t)` — the *capital split* across sleeves (HRP), `Σ_s W_s = 1`. Estimated
  from sleeve returns strictly before `t`.
- `gate(t)` — the book-level risk switch (1 = invested, 0 = cash). Estimated from
  sleeve returns strictly before `t`.

So book exposure to sleeve `s` = (capital share) × (sleeve exposure) × (risk
gate). Execution (⑤) acts on the *change* in `target` and is orthogonal to *what*
the target is — it only decides *how* to get there.

## 3. Information-set discipline (why it's leak-free)

The subtle part of composing a signal with a capital weight and a gate is that
they live on **different information sets**, and mixing them naively leaks.

- **Signal (`pos`)** is decided at the *close of bar t* from prices through `t` —
  it is applied to the return realised over `t→t+1`. (Inherited from
  `tsmom_signals`, already causal.)
- **Capital weight (`W`)** and **gate** are *slower* and are estimated from the
  realised sleeve-return history. But `sleeve_returns` are *forward* returns
  (`r_s(t)` is realised over `t→t+1`, i.e. known only at `t+1`). So a weight/gate
  applied at decision-bar `t` may use `r_s` only through index `t-1` (= the bar
  realised over `t-1→t`, known at `t`).

The layer enforces this by:
- computing `W` with a **rolling exclusive window** `r.iloc[t-window:t]` (the exact
  `build_weights` convention — rows strictly before `t`); and
- feeding the gate the sleeve returns and applying it **shifted one bar**
  (`gate.shift(1)`), so the gate in force at `t` was computed from returns through
  `t-1`.

Net: every factor multiplied at decision-bar `t` depends only on information known
at `t`. The acceptance test perturbs the **last** bar and asserts every earlier
`target` row is unchanged — a direct, model-free leak check.

## 4. Reduction guarantees (everything ships OFF)

The layer is built so that with all overlays disabled it is **exactly** today's
equal-weight TSMOM book — the regression guard that lets it ship without changing
live behaviour:

| Knob | Off value | Effect when off |
|---|---|---|
| `components` (ensemble overlays) | `None` | `pos_s` == `tsmom_signals` position |
| capital scheme | `"equal"` | `W_s ≡ 1/N` — the current equal-capital split |
| `regime` | `None` | `gate ≡ 1` — never steps to cash |

With all three off, `target_s(t) = (1/N)·tsmom_position_s(t)` — i.e.
`backtest_tsmom_portfolio`'s equal-capital book, sleeve by sleeve. Turning any
single knob on is then an isolated, A/B-testable change against that baseline.

## 5. API (`strategy/book.py`)

```python
@dataclass
class BookConfig:
    tsmom: TsmomParams                       # the validated backbone config
    capital: str = "equal"                   # "equal" | "hrp"
    hrp_window: int = 720
    hrp_rebalance: int = 24
    regime: RegimeParams | None = None       # None = gate always open
    components: Callable[[str, pd.DataFrame], list[Component]] | None = None
    fee_bps / slippage_bps / funding_bps

def book_target_series(data, config) -> dict
    # {"targets": T×N book weights, "capital_weights": W, "gate": Series,
    #  "sleeve_positions": pos_frame}  — for backtest / inspection
def latest_book_targets(data, config) -> dict
    # {sym: target_weight} at the last bar — the live daily-rebalance decision
```

`latest_book_targets` is the live entry point: it mirrors
`tsmom.latest_target_positions` but returns the *fully composed* book weight per
symbol, ready to diff against live positions and feed to the AC scheduler.

## 6. What this layer does NOT do

- It does not introduce a new alpha source — composition only.
- It does not own execution: ⑤ (Almgren–Chriss) consumes the `target` delta but
  lives in `execution/optimal.py`; the book layer stops at *desired* weights.
- It does not persist state: every output is a deterministic function of the input
  data + config, so a daemon restart recomputes identically (same property the
  individual modules already guarantee).

## 7. Acceptance bar / invariants (in `tests/test_book.py`)

- all-off config ⇒ `targets` == equal-capital TSMOM positions, to 1e-9;
- `capital="hrp"` ⇒ per-bar capital weights sum to 1, long-only;
- `regime` on with a forced-closed gate ⇒ `targets` are all 0 (book in cash);
- **leak check**: perturbing the last bar leaves all earlier `targets` unchanged;
- `latest_book_targets` equals the last row of `book_target_series`.

## 8. Sequencing

Stacks on #168 (HRP/ensemble/AC) and #176 (regime). Once both merge and this
rebases on main, its diff collapses to the three new files
(`docs/design_book_v2.md`, `strategy/book.py`, `tests/test_book.py`). Ships OFF;
the first real experiment is the `capital="hrp"` and `regime`-on A/Bs against the
equal-weight baseline on the 6-month holdout — the standing project bar.
```
