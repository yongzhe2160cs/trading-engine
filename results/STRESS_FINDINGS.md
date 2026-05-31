# Stress Testing & Scenario Analysis — TSMOM book through the crypto crises

`stress_test.py` runs the **deployable** TSMOM config (lb=720 / 30d momentum,
14d vol window, 20% vol target, leverage cap 1.0, daily rebalance, 1 bp/8h
funding) — the same locked config the holdout and significance gate use — through
the known historical crashes. For each event it isolates the **[-5d, +20d]**
window around the crash onset and reports, for the equal-capital 3-major book:
did TSMOM go short in time, the max drawdown vs an equal-weight buy & hold, and
the recovery time. It closes with a portfolio-level **tail beta**.

Run: `python3 stress_test.py --dir data/cache --html`

## Results (real BTC/ETH/SOL 1h, binance.vision cache)

| Event | Window | TSMOM ret | B&H ret | TSMOM maxDD | B&H maxDD | BTC went short |
|---|---|--:|--:|--:|--:|--|
| COVID crash (Mar 2020) | — | — | — | — | — | *pre-dates cache (starts 2021-01-01)* |
| China mining ban (May 2021) | 05-14→06-08 | −1.4% | −21.1% | **−4.0%** | −47.4% | 5d **before** |
| Luna / UST collapse (May 2022) | 05-04→05-29 | **+9.6%** | −35.9% | **−3.2%** | −42.7% | 5d **before** |
| 3AC / Celsius (Jun 2022) | 06-08→07-03 | **+8.3%** | −32.0% | **−4.5%** | −41.7% | 5d **before** |
| FTX collapse (Nov 2022) | 11-03→11-28 | −2.0% | −32.0% | **−5.2%** | −46.5% | 1.5d **after** |

**Tail beta** (worst 5% of BTC days, daily, full 5.4y): **corr = −0.143, beta =
−0.105** (n = 99/1975 days). On the days BTC averaged **−6.97%**, the strategy
averaged **+0.59%**.

## What it says

- **Drawdown protection is the headline and it is large and consistent.** In
  every covered crisis the book's max drawdown was **−3% to −5%** while buy &
  hold lost **−42% to −47%**. This is the vol-target + trend-sign overlay doing
  exactly what it is for: shrinking exposure as vol spikes and flipping with the
  trend.

- **TSMOM is a *lagging* defence, not a predictor — and that is visible in the
  short timing.** Going into Luna, 3AC and the China ban the 30-day trailing
  return was *already* negative, so the book was **already short** at the window
  start (−5d) and made money through the crash (+9.6% / +8.3%). FTX is the honest
  counter-example: BTC had drifted up through October, so the book went into the
  collapse **long** and only flipped short **~1.5 days after** the onset — it
  still lost only −2.0% vs B&H's −32%, but it did not anticipate the turn. A
  sharp 2-day air-pocket after an uptrend is the one shape momentum cannot dodge.

- **Recovery time is reported as "not recovered" because the book barely draws
  down.** The −3/−5% in-window dips bottom in the back half of the window, so the
  small drawdown is not recovered *inside* 25 days — but the strategy ends every
  covered window net **flat-to-up**, so this is a feature of a shallow drawdown,
  not a failure to heal.

- **Negative tail beta is the strongest single number.** On BTC's worst 5% of
  days the book's correlation to BTC is **−0.14** and its OLS beta is **−0.11** —
  it mildly *inverts* BTC precisely when BTC is in free-fall. This is the
  cross-event generalisation of the per-event story: the overlay is not just
  long-flat, it carries real short exposure in tails, which is why it can post a
  positive average return on BTC's worst days.

- **COVID (Mar 2020) is out of the data.** The cache starts 2021-01-01, so the
  2020 crash window is flagged as unavailable rather than fabricated. To include
  it, extend `data/download_binance.py` back to 2020 (the mirror has the history)
  and re-run.

## Caveats

- Funding is modelled as a conservative **two-sided** drag (1 bp/8h on held
  notional) — an upper bound; a short leg during positive funding would actually
  *earn* it, so the real crisis P&L is if anything slightly better than shown.
- The window P&L compounds the book's per-bar net returns inside the slice (the
  signal warmup is computed on the full history first, so the −5d edge already
  holds the correct, leak-free position). It is a return-overlay read, not a
  per-trade execution sim — consistent with the rest of the TSMOM analysis stack.
