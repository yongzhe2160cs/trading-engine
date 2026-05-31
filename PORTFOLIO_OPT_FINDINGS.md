# Optimal Portfolio Construction — Findings

Construction methods layered on top of the per-asset TSMOM sleeves (the
deployable `lb=720`, daily-rebalance, vol-targeted book — see
`tsmom_significance` / `TSMOM_*_FINDINGS`). The baseline is the existing
equal-capital combination (`backtest_tsmom_portfolio`, which just averages the
per-asset net-return streams). Code: `analysis/portfolio_opt.py`,
`run_portfolio_opt.py`, tests in `tests/test_portfolio_opt.py`.

All weights are **rolling, daily-rebalanced and leak-free**: a weight applied at
bar *t* is fitted only on sleeve returns strictly before *t* (a property test
perturbs a future return and asserts past weights are unchanged). The portfolio
cost model charges weight-turnover `Σ|Δwᵢ|·cost` *on top of* each sleeve's own
internal cost, so equal weight (constant weights → zero weight-turnover)
reproduces the baseline average exactly and every scheme is judged on identical
footing.

## Headline result (real BTC/ETH/SOL, 47,381×1h bars ≈ 5.4y, 10.5 bps/turnover)

| scheme | Sharpe | Δ vs base | maxDD | return | weight turnover/bar |
|---|---|---|---|---|---|
| **equal-weight (baseline)** | **+1.36** | — | −18.2% | +221.9% | 0.0000 |
| risk parity (inverse-vol) | +1.33 | −0.03 | −18.2% | +215.0% | 0.0003 |
| min-variance (MVO) | +1.29 | −0.07 | **−16.0%** | +204.4% | 0.0023 |
| MVO + turnover penalty | +1.35 | −0.00 | **−16.0%** | +223.2% | 0.0013 |
| half-Kelly (on equal book) | +1.13 | −0.23 | −50.0% | +618.9% | n/a |

All five **PASS** the 12-fold walk-forward edge gate (the underlying TSMOM edge
is real and survives every weighting). Verdicts below.

## 1. Fractional (half) Kelly — REFUTED as an improvement

`kelly_fraction()` reports both the brief's win-rate/payoff Kelly
`f* = W − (1−W)/R` and the continuous-Kelly leverage `L* = μ/σ²` for a return
stream; we apply **half** of the continuous figure on a causal rolling window.

- **Per-bar win rate is ~49.5% with payoff ~1.01 → Bernoulli `f*` ≈ 0** for all
  three legs: at the bar level TSMOM is almost a coin-flip, so the win/loss
  Kelly says bet essentially nothing.
- Continuous Kelly disagrees (it keys off the small positive mean → `L*` of
  3–6×). Applying **half-Kelly (~1.6× avg leverage)** triples the return
  (+619%) but **deepens maxDD to −50%** and **lowers Sharpe to +1.13**.
- **Verdict:** Kelly on noisy near-coin-flip crypto returns over-levers. The
  fixed 20% vol target is the better risk-adjusted sizing. The Bernoulli-vs-
  continuous divergence is itself the lesson: don't size a high-frequency,
  ~50%-win book off `μ/σ²` with an error-laden `μ`.

## 2 & 3. MVO and risk parity — ~NEUTRAL (sleeves are already vol-targeted)

- **Risk parity ≈ equal weight.** Each sleeve is independently vol-targeted to
  the *same* 20%, so their realised sleeve-return vols are nearly equal →
  inverse-vol weights collapse to ~0.33 each (avg rp weights: BTC/ETH/SOL all
  0.33). Sharpe −0.03. Inverse-vol risk parity adds nothing once the legs are
  pre-equalised for risk — by construction, not by accident.
- **Min-variance** (scipy-free numpy QP, max-weight 0.6, validated against the
  closed-form `w ∝ Σ⁻¹·1`) tilts mildly (BTC 0.34 / ETH 0.29 / SOL 0.38) and
  **cuts maxDD −18.2% → −16.0%** but gives back a little Sharpe (−0.07) — it
  optimises variance, not Sharpe, and trades on noisy covariance.

## 4. Turnover penalty — WORKS as designed (the one clean win)

Adding `λ‖w − w_prev‖₁` to the min-variance objective (Huber-smoothed → a
~2%-weight no-trade band; sub-gradient descent that *converges*) **cuts MVO
weight-turnover 43% (0.0023 → 0.0013/bar) and simultaneously lifts Sharpe
+1.29 → +1.35**, keeping the −16.0% drawdown. Trading less on covariance noise
both saves cost and recovers the risk-adjusted return raw MVO gave up. Turnover
falls monotonically as λ rises (verified −9% → −65% across λ∈[0.005, 1.0]).

## Standing conclusion

On three **already-vol-targeted, highly-correlated** crypto sleeves, equal
weight is hard to beat on Sharpe — the diversification and risk-equalisation
that fancy weighting buys are mostly already priced in by the per-leg
vol-targeting. The defensible, honest improvement is **MVO + turnover penalty**:
Sharpe-neutral, ~12% shallower drawdown (−18.2%→−16.0%), 43% less rebalancing.
Kelly over-levers and is rejected. This is consistent with the project's broader
finding that on this universe, sophistication rarely beats the simple,
economically-grounded default — and the value is the honest measurement.

## Implementation note — why no scipy

`scipy.optimize.minimize(SLSQP)` is the textbook tool for the min-variance QP,
but **`import scipy` hangs indefinitely** in this environment
(Python 3.14.5 / numpy 2.4.6 / scipy 1.17.1) — a top-level scipy import would
freeze the module, the test suite and `app.py`. The QP is therefore solved with
a self-contained, deterministic **projected sub-gradient descent over the capped
simplex** (exact O(k log k) Euclidean projection), validated in the tests
against the closed-form unconstrained min-variance solution.
