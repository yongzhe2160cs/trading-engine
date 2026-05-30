# TSMOM Sizing & Leverage — the cap barely binds; deploy at 1.0×

Before sizing real capital on the deployable TSMOM book (lb=720, daily rebalance,
3 majors), this checks how leverage cap interacts with return and drawdown — the
liquidation-risk question the vectorised screen does not model directly.

Reproduce: sweep `TsmomParams.max_leverage` on the 3-major book (daily rebalance,
1 bp/8h funding, 5.5+5.0 bps costs).

## Leverage cap sweep (3-major book, lb=720)

| lev cap | Sharpe | CAGR | total ret | max DD | Calmar | avg \|position\| |
|--------:|-------:|-----:|----------:|-------:|-------:|---------------:|
| 0.5 | +1.10 | +18% | +148% | -19% | 0.97 | 0.31 |
| 1.0 | +1.14 | +20% | +163% | -19% | 1.03 | 0.32 |
| 1.5 | +1.15 | +20% | +166% | -19% | 1.04 | 0.32 |
| 2.0 | +1.15 | +20% | +166% | -19% | 1.04 | 0.32 |
| 3.0 | +1.15 | +20% | +166% | -19% | 1.04 | 0.32 |

## Findings

1. **The book runs at ~0.32× exposure, not 2×.** Crypto realised vol (~0.6–0.7
   annualised) is far above the 0.20 vol target, so the vol-target sizing factor
   `target_vol / realised_vol` averages ~0.3. The 2.0 cap is hit only in
   occasional low-vol windows — which is why Sharpe and max-DD are flat from cap
   1.0 to 3.0.

2. **The cap above 1.0 adds nothing.** Cap 1.0 vs 2.0: Sharpe 1.14 vs 1.15, same
   -19% max DD, same +20% CAGR. Even cap 0.5 keeps a +1.10 Sharpe (it only starts
   to clip the low-vol peaks). So **leverage is not where this strategy's return
   comes from** — the vol target already governs sizing.

3. **The -19% max DD is a signal property, not a leverage one.** It is identical
   across all caps ≥ 1.0; it comes from the momentum signal being on the wrong
   side through sharp reversals (notably 2022), not from leverage. Lowering the
   cap does not materially reduce it.

## Recommendation

**Deploy at `max_leverage = 1.0` (no leverage).** It captures essentially all of
the edge (Sharpe 1.14 vs 1.15) while removing margin/liquidation risk entirely —
at ~0.32× average exposure the account is never structurally levered. This is the
prudent default; raising the cap buys ~0 extra Sharpe and adds tail risk the
backtest does not model (margin calls, liquidation cascades, funding spikes on
levered notional). Size the *whole book* so the -19% historical max DD is an
acceptable fraction of capital, and treat that DD as the planning figure since it
is leverage-invariant.

_Single-asset legs are vol-targeted independently then equal-capital split; the
portfolio vol is below each leg's because the majors are imperfectly correlated
(~0.4–0.5)._
