# Multi-Timeframe TSMOM Signal Combination — Findings

**Verdict: REFUTED on the Sharpe criterion. Do NOT deploy any combination over single-timeframe TSMOM.**

Combining the TSMOM direction across timeframes (1h / 4h / daily / weekly) does
**not** produce a statistically significant Sharpe improvement over the best
single timeframe. The one real and consistent effect is a **drawdown reduction**
(the vol-weighted and all-agree ensembles roughly halve max drawdown via
diversification across horizons) — but a shallower drawdown at an unchanged,
not-significant Sharpe does not clear the project's commit gate
("only commit combinations that improve HAC-significant Sharpe"). Nothing here is
promoted to the deployable config.

This is the same outcome as the other TSMOM signal-enhancement studies (decay,
skip, multi-scale, regime, XSMOM): a plausible idea that does not survive honest
significance testing on real BTC/ETH/SOL data.

---

## What was tested

* **Resample** 1h OHLCV → 4h, daily (1D), weekly (1W), leak-free
  (`closed="left", label="right"` so each coarse bar is labelled by its right
  edge = the instant its close is known; mapped onto the 1h grid by ffill + a
  one-bar safety shift, so every higher-timeframe vote applied at 1h bar *t* was
  decided strictly before *t*). A dedicated unit test perturbs a *future* chunk
  of the price and asserts no earlier signal moves — the leak-freeness guarantee.
* **Per-timeframe TSMOM** computed independently on each timeframe (sign of the
  trailing return, in that timeframe's bars: a ladder of real horizons from ~4
  days at 1h to ~6 months at 1W).
* **Three combination rules**, each reducing the per-timeframe direction votes to
  one conviction in [-1, +1]:
  * `equal`    — plain mean of the directions.
  * `vol`      — inverse-vol weighted mean (steadier/lower-vol timeframe up-weighted).
  * `majority` — sign of the sum of the per-timeframe signs (unweighted majority).
* **Agreement filter** (`agree_all3`) — the equal-weight signal, traded only when
  all three higher timeframes (4h, 1D, 1W) agree on direction.

**Identical sizing for every config** (inverse-vol target 20%, leverage cap 1.0,
daily rebalance, 5.5+5.0 bps/turnover, 1 bp/8h funding) so the *only* difference
between strategies is the direction series — a clean isolation of the combination
effect. Evaluated on each book's common, fully-warmed window (~4.9 years).

## Statistical discipline

Same as `analysis/significance`: daily returns, Newey-West (HAC) t-stat on the
mean, stationary-bootstrap (3000 resamples) 95% CI on the annualised Sharpe.
**Plus** a paired stationary bootstrap of the Sharpe *difference* vs the best
single timeframe (same block indices for both legs, preserving cross-correlation)
— so an ensemble only "wins" if it is itself HAC-significant AND its Sharpe edge
over the best single timeframe has a CI excluding 0.

## Headline result — equal-weight majors book (BTC/ETH/SOL), 2021-07 → 2026-05

| config       | Sharpe |  maxDD  | HAC p | boot 95% Sharpe CI | significant? |
|--------------|:------:|:-------:|:-----:|:------------------:|:------------:|
| 1h (single)  | +0.08  | −28.6%  | 0.87  |  [−0.84, +0.95]    | no |
| 4h (single)  | +0.30  | −27.5%  | 0.53  |  [−0.64, +1.22]    | no |
| 1D (single)  | −0.09  | −42.8%  | 0.86  |  [−1.04, +0.86]    | no |
| 1W (single)  | −0.07  | −36.8%  | 0.88  |  [−1.03, +0.91]    | no |
| **equal**    | +0.28  | −18.1%  | 0.55  |  [−0.64, +1.19]    | no |
| **vol**      | +0.40  | −17.5%  | 0.39  |  [−0.52, +1.32]    | no |
| **majority** | +0.24  | −25.8%  | 0.61  |  [−0.68, +1.19]    | no |
| **agree_all3** | +0.24 | −14.1% | 0.61  |  [−0.69, +1.10]    | no |

Paired Sharpe edge vs the best single timeframe (4h, SR +0.30): every ensemble's
difference CI straddles 0 (`equal` −0.01 [−0.75,+0.69]; `vol` +0.11 [−0.56,+0.75];
`majority` −0.06 [−0.84,+0.70]; `agree_all3` −0.05 [−0.79,+0.67]). **No
improvement is significant.** The per-asset results (BTC/ETH/SOL) tell the same
story — see `run_multi_tf_tsmom.py` output.

## What is and isn't real

* **Drawdown reduction is real and consistent.** Across all four books the
  `vol` and `agree_all3` ensembles cut max drawdown substantially vs every single
  timeframe (majors: −17.5% / −14.1% vs −27.5%…−42.8%; BTC: −30% vs −56% for 1h).
  Combining imperfectly-correlated horizons diversifies away part of the
  drawdown — exactly as expected.
* **The Sharpe improvement is not.** The `vol` ensemble has the best Sharpe in 3
  of 4 books, but the effect is well within bootstrap noise (HAC p ≈ 0.17–0.55).
  With ~4.9 years of three correlated majors there simply isn't the power to call
  a +0.1–0.4 Sharpe edge significant.
* **The agreement filter does not reliably "filter out bad trades."** It helps
  drawdown but its Sharpe effect is mixed across assets (helps BTC, hurts ETH,
  ~neutral SOL/majors) and never significant. Cross-timeframe confirmation is not
  a dependable trade filter here.

## Conclusion

Per the commit rule, **no combination is promoted**. The deployable TSMOM config
(single-timeframe, SOL lb=720 / 3-major book) is unchanged. The multi-timeframe
machinery is kept as **research tooling** (`strategy/multi_tf_tsmom.py`,
`run_multi_tf_tsmom.py`) — it is correct, leak-free, and tested — but the study's
honest answer is that timeframe combination buys drawdown smoothing, not a
significant edge.

Reproduce: `.venv/bin/python run_multi_tf_tsmom.py --dir data/cache --n-boot 3000`
