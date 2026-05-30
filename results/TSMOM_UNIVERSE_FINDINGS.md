# TSMOM Universe Study — does "more assets" strengthen the edge? (No.)

The TSMOM survivor was packaged as a 3-major book (BTC/ETH/SOL) that clears the
project's |t|>=2 bar at 12 folds but only borderline on the sign test
(see `TSMOM_VALIDATION.md`). The textbook next move (Moskowitz-Ooi-Pedersen 2012)
is **diversification**: pool many independently vol-targeted assets so imperfect
correlation lifts the portfolio Sharpe and t-stat above any single name. This
study tests that claim honestly on a wider crypto universe — and **refutes it**.

Reproduce:
```
python3 -m data.download_binance --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT \
    XRPUSDT ADAUSDT DOGEUSDT LTCUSDT LINKUSDT DOTUSDT AVAXUSDT --start 2021-01-01
python3 run_tsmom_universe.py --dir data/cache --folds 12
```

Universe: 11 liquid perps, 1h, 2021-01-01 → 2026-05-30 (47,381 common bars).
Costs: 5.5 bps fee + 5.0 bps slippage per unit turnover. Config: lb=720, vol
window 336, 20% vol target, leverage cap 2.0. All numbers emitted in-process.

## Per-asset TSMOM edge (single lb=720, walk-forward t over 12 folds)

| asset | full Sharpe | full ret | wf t | pos folds |
|-------|------------:|---------:|-----:|:---------:|
| SOL  | +1.01 | +175% | **+2.17** | 8/12 |
| AVAX | +0.77 | +111% | +1.41 | 8/12 |
| ETH  | +0.76 | +109% | +1.95 | 8/12 |
| BTC  | +0.35 |  +31% | +0.92 | 9/12 |
| DOGE | +0.23 |  +16% | +0.72 | 8/12 |
| BNB  | +0.20 |  +11% | +0.30 | 6/12 |
| ADA  | +0.16 |   +7% | +0.54 | 6/12 |
| DOT  | -0.25 |  -33% | -0.75 | 5/12 |
| XRP  | -0.46 |  -49% | -0.91 | 7/12 |
| LINK | -0.47 |  -47% | -0.73 | 7/12 |
| **LTC** | **-0.86** | **-67%** | **-2.74** | 3/12 |

**TSMOM in crypto is asset-heterogeneous, not universal.** Momentum is real and
strong in SOL/ETH/AVAX (and weakly BTC/DOGE), flat in BNB/ADA, and **negative**
in XRP/LINK/DOT — with **LTC actively mean-reverting** (wf t = -2.74, i.e.
significantly *anti*-momentum). Pooling all of them averages the alpha against
this dead weight.

## Book constructions (walk-forward, 12 folds, |t|>=2 to pass)

| construction | single lb=720 | blend(168,336,720) |
|--------------|:-------------:|:------------------:|
| **all** (naive 11-asset pool) | t=+0.54 fail · 8/12 · p=0.194 | t=+0.75 fail · 7/12 · p=0.387 |
| **filtered** (leak-free, drop past-negative names) | t=+0.93 fail · 8/12 · p=0.194 | t=+0.91 fail · 7/12 · p=0.387 |
| **majors** (BTC/ETH/SOL) | **t=+2.19 PASS** · 9/12 · p=0.073 | t=+1.50 fail · 8/12 · p=0.194 |

The **filtered** book is the disciplined control: at each fold it trades only
the assets whose TSMOM Sharpe was positive over the *prior* bars (leak-free asset
selection — no hindsight). It recovers part of the dilution (t 0.54 → 0.93) but
**still does not beat the 3-major book**, proving the dilution is structural, not
a single unlucky cut. Hand-picking the momentum-positive names in hindsight would
overfit; the leak-free filter is the honest version and it isn't enough.

## Findings

1. **Widening the universe does not help — it dilutes.** The naive 11-asset pool
   (t=0.54) is far weaker than the 3-major book (t=2.19). The textbook
   "more assets = more diversification = higher t" claim **fails on this crypto
   universe** because the assets are momentum-heterogeneous: several altcoins
   carry zero or negative momentum, so equal-weighting them averages alpha
   against noise and cost.

2. **Even leak-free filtering can't rescue it.** Dropping the past-negative names
   each fold lifts t to 0.93 — still below the 3-major book. The majors simply
   carry the cleanest momentum; the alts add cost and correlation (avg pairwise
   corr ~0.4–0.5) without proportional edge.

3. **Multi-horizon blending dilutes the winners.** Blending (168,336,720)
   smooths the signal toward zero conviction, which trims the strong names
   (majors t 2.19 → 1.50) more than it helps the weak ones. On a clean-momentum
   book, a single well-chosen long lookback beats the blend. Blending is kept as
   an option (it reduces single-lookback overfit risk) but is **not** the
   portfolio-level improvement the literature promised here.

## Confirmed at the deployable daily-rebalance cadence

This study was first run at hourly rebalance. Re-run at the deployable config
(rebalance daily + 1 bp/8h funding, see `TSMOM_REBALANCE_FINDINGS.md`) the
conclusion **holds and sharpens**: the 3-major book goes to **t=3.98, sign test
10/12 (p=0.019)** while the naive 11-asset pool only reaches t=1.41 (still fails).
Daily rebalancing lifts both — but the majors-vs-universe gap is preserved, and
the majors book now clears the sign test too. Widening stays refuted at the
cadence we would actually trade.

## Verdict

**The 3-major (BTC/ETH/SOL) long-short lb=720 book remains the best TSMOM
packaging** — and it is the only construction tested that clears |t|>=2.
Widening to a broader altcoin universe is **refuted** as a way to strengthen the
edge. This is consistent with the recurring project lesson: crypto alpha is
concentrated and idiosyncratic, and naive breadth adds cost faster than edge.

TSMOM stays **real-but-borderline** (majors t=2.19, sign-test p=0.073 — clears
the t-bar, just misses the sign-test bar). The honest deploy stance is unchanged:
small size at most, keep validating. The valuable negative result here is that
the obvious "just add more coins" lever does not move it.

_Per-asset and per-book numbers emitted in-process from the backtest, not
transcribed._
