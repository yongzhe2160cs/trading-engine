# Quant Deep-Dive Part 3 — Tail Co-dependence, Shortfall & Drawdown Quality (2026-05-31)

Companion to `quant_report_2026-05-31.md` (§1–6) and `_part2.md` (§7–9). Same deployed pooled BTC/ETH/SOL 1h TSMOM book; reads the cached per-bar net-return series (`results/tsmom_series_cache.csv`). Lightweight numpy, no pandas. Analyst: Session-12.

- **Sample:** 2021-01-01 → 2026-05-29 (47,382 bars / 1,974 trading days)
- **Script:** `analysis/research/quant_tail_codependence.py`

## 10. Tail co-dependence between sleeves — the diversification ratio is optimistic in crashes

Part 2 reported avg pairwise correlation 0.466 → diversification ratio 1.246 → ~20% vol cut. That uses the **full-sample Pearson** correlation, which is dominated by quiet days. The relevant question for sizing is: *when one sleeve has a worst-decile day, how often do the others crash too?* Empirical lower-tail co-dependence (daily):

| pair | full Pearson | lower-10% co-crash | lower-5% co-crash |
|---|---|---|---|
| BTC–ETH | +0.546 | 0.535 | 0.475 |
| BTC–SOL | +0.356 | **0.444** | **0.404** |
| ETH–SOL | +0.409 | **0.480** | 0.364 |

Independence baseline: 0.10 / 0.05. **Read:** for the two SOL pairs the co-crash probability (0.44–0.48) sits *well above* the linear correlation (0.36–0.41) — i.e. SOL decouples from BTC/ETH on ordinary days but **re-couples in the left tail**. BTC–ETH is roughly symmetric (linear ≈ tail). The implication: the 1.246 diversification ratio is a fair-weather number; in a joint sell-off the effective ratio collapses toward ~1.0 and the book carries close to single-sleeve crash risk.

**Actionable:** stress/position sizing should not credit the full ~20% vol reduction. Haircut the diversification benefit in the drawdown-de-risk overlay (treat sleeves as ~0.45-correlated in the tail, not 0.40 in the mean). Filed as a GH issue.

## 11. Expected shortfall & Cornish-Fisher VaR (daily pooled)

| metric | value |
|---|---|
| VaR95 / ES95 | −1.32% / −1.79% per day |
| VaR99 / ES99 | −2.07% / −2.54% per day |
| daily skew | **+0.754** |
| daily excess kurtosis | +4.27 |
| Gaussian VaR95 | 1.37% |
| Cornish-Fisher VaR95 | 1.48% |

**Read:** daily P&L is **positively skewed** (+0.75) — the fat tail is on the *upside*, consistent with trend-following convexity. ES99 of −2.54%/day is the realistic one-day stress loss to budget against. Cornish-Fisher VaR95 (1.48%) exceeds Gaussian (1.37%) only modestly, so kurtosis is real but not pathological at the daily horizon (the kurt-25 figure in the Session-12 memory is the *per-bar* number; aggregation to daily tames it to +4.3 excess).

## 12. Underwater-time distribution (daily equity)

| metric | value |
|---|---|
| % of days underwater | 88.9% |
| # distinct drawdown spells | 81 |
| longest spell | 275 days (0.75 yr) |
| median / 90th-pct spell | 3 / 57 days |
| max drawdown (daily) | −16.4% |

**Read:** 88.9% underwater sounds alarming but is normal for a strategy that spends most of its life at-or-below a steadily rising high-water mark — most spells are short (median 3 days). The tail of the *duration* distribution is what hurts: a 90th-percentile spell of 57 days and a worst case of 275 days mean an investor can sit ~9 months below peak. Pair this with the −16.4% max DD: the pain is **duration, not depth**.

## 13. Drawdown-quality ratios

| ratio | value | reading |
|---|---|---|
| CAGR (daily-compounded) | 24.0% | — |
| Max DD | −16.4% | shallow for crypto |
| **Calmar** (CAGR/MaxDD) | **1.46** | healthy |
| Ulcer index | 5.03% | low |
| **Martin ratio** (CAGR/Ulcer) | **4.77** | strong |

**Read:** Calmar 1.46 and Martin 4.77 both confirm the return is well-compensated per unit of drawdown pain — the Martin ratio (which penalises long, deep underwater stretches) being ~3× the Sharpe (1.35) says the drawdowns, while frequent, are shallow and quickly recovered.

## 14. Rolling 1-yr beta to BTC buy-and-hold — market-neutrality holds out-of-sample

| metric | value |
|---|---|
| rolling windows (365-day) | 1,609 |
| beta mean | −0.002 |
| beta std | 0.078 |
| beta range | [−0.131, +0.162] |
| % windows \|β\|<0.1 | 74% |
| latest 1-yr beta | −0.082 |

**Read:** the near-zero static beta from Part 1 is not an artifact of averaging — the *rolling* 1-year beta never leaves [−0.13, +0.16] across five years, sits inside ±0.1 three-quarters of the time, and the most recent window is −0.08. The book is structurally market-neutral to BTC across every regime in sample, including the weak 2026 YTD stretch. The 22.9%/yr Jensen alpha (Part 1 §5) is therefore genuine, not disguised beta.

---

### Synthesis (Parts 1–3)

The deployed TSMOM book is a **genuine, market-neutral, positively-skewed** trend strategy (Sharpe 1.35, Calmar 1.46, β≈0). Its one understated risk is **tail co-dependence**: the sleeves diversify in calm markets but re-couple in the left tail, so the booked ~20% vol reduction is optimistic precisely when it matters. Recommend haircutting the diversification credit in stress sizing — the only actionable gap surfaced across the three-part dive.
