# Funding-Rate Arbitrage (Delta-Neutral Carry) — Real-Data Findings

Strategy: hold a market-neutral book (short perp + long spot, or the reverse) to
collect the perpetual funding rate while the two legs' price moves cancel. Enter
when smoothed funding clears a cost-covering threshold, exit with hysteresis.
Net = funding collected − round-trip cost − optional spot-borrow cost.

Round-trip cost = 4 fills (open+close × 2 legs) × (5.5 taker + 2.0 slippage) bps
= **30 bps**.

Data source: **OKX** `funding-rate-history` (public, no key). Bybit (403) and
Binance (451) block this environment's egress; OKX USDT-SWAP funding is
economically equivalent for a carry study and the strategy is venue-agnostic.
OKX serves only ~3 months of public funding history (**271 settlements, 8h
cadence, 2026-02-28 → 2026-05-29**).

Reproduce: `python3 data/download_funding.py && python3 run_funding_compare.py`

## Results (actual run output)

**BTCUSDT** — mean funding ≈ 1.5% APR, 61% of intervals positive:

| config          | net APR | Sharpe | total ret | maxDD  | expo | cycles | gross | tcost |
|-----------------|---------|--------|-----------|--------|------|--------|-------|-------|
| entry=0.5bp     | −12.02% | −10.51 | −3.12%    | −3.17% | 39%  | 12     | 0.44% | 3.60% |
| entry=1bp       |   0.00% |   0.00 |  0.00%    |  0.00% |  0%  |  0     | 0.00% | 0.00% |
| entry=2bp       |   0.00% |   0.00 |  0.00%    |  0.00% |  0%  |  0     | 0.00% | 0.00% |
| 1bp +10% borrow |   0.00% |   0.00 |  0.00%    |  0.00% |  0%  |  0     | 0.00% | 0.00% |

**ETHUSDT** — mean funding ≈ 2.5% APR, 65% positive:

| config          | net APR | Sharpe | total ret | maxDD  | expo | cycles | gross | tcost |
|-----------------|---------|--------|-----------|--------|------|--------|-------|-------|
| entry=0.5bp     | −13.16% |  −8.77 | −3.43%    | −3.81% | 57%  | 14     | 0.71% | 4.20% |
| entry=1bp       |  −1.17% | −33.35 | −0.29%    | −0.29% |  1%  |  1     | 0.01% | 0.30% |
| entry=2bp       |   0.00% |   0.00 |  0.00%    |  0.00% |  0%  |  0     | 0.00% | 0.00% |
| 1bp +10% borrow |  −1.24% | −35.44 | −0.31%    | −0.31% |  1%  |  1     | 0.01% | 0.30% |

**SOLUSDT** — mean funding ≈ −0.4% APR, 50% positive: no carry to harvest in
either direction; threshold entries are noise and net negative after costs,
consistent with BTC/ETH.

## Verdict — REFUTED at realistic costs on this sample

**Threshold-triggered funding arbitrage does not work on this data.** The
mechanism is simple arithmetic:

- Average funding is **~0.14 bp (BTC) / 0.23 bp (ETH) per 8h interval**.
- A round trip costs **30 bps**.
- You must therefore **hold ~130–210 consecutive intervals (6–10 weeks)** of
  average funding just to break even on one open/close cycle.

Entering on a 0.5bp threshold (≈3–4× the mean) only catches brief spikes, holds
for a few intervals, then pays the full 30bp round trip — so the book churns
(12–14 cycles) and **bleeds −12% to −13% APR to transaction costs** while
collecting <1% gross funding. Raising the threshold to 1–2bp makes the strategy
almost never trigger (0% exposure). There is no threshold that wins: too low
churns, too high never fires.

**The only viable form is continuous, near-zero-turnover holding** of the
positive-funding side — open once, hold for months, rebalance rarely. Even then
the gross carry here is just **1.5–2.5% APR before borrow cost**, and a realistic
10% spot-borrow cost (or the opportunity cost of the long-spot capital) turns it
negative. The implemented hysteresis logic is correct; the *parameter regime*
that could profit is "hold forever," not "trade on signals."

## Honest conclusion

On the only public history reachable here (3 months, OKX, a benign
positive-funding regime), delta-neutral funding arb is **not a deployable edge
after costs** — the carry is too small relative to round-trip frictions, and the
strategy as a *signal-triggered* system is strictly cost-dominated. This is a
genuine negative result, in the same spirit as the EMA-cross refutation.

To revisit it properly you would need: (1) a much longer funding series spanning
a high-funding bull blow-off (where rates hit 5–10bp/interval and the carry
dwarfs costs), (2) a true buy-and-hold harvest variant with annual-scale holding
periods, and (3) explicit modeling of spot-borrow availability/cost and basis
risk. Until then, treat funding arb as **unproven on real data**, not validated.

## Caveats

- 271-settlement / 3-month sample; entirely within a positive-but-low funding
  regime. Not representative of funding-spike conditions.
- Backtest assumes the two legs net to exactly delta-zero (basis/execution risk
  unmodeled) — i.e. it is *optimistic*, and the edge is still negative.
- `+10% borrow` rows show borrow cost alone would sink even the gross carry.
