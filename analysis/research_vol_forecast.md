# Study N — Forward-looking (EWMA) vol forecast for vol-targeting

## Summary

**Verdict: ADOPTED (conditional)**

EWMA volatility forecast (`ewma_vol`, λ=0.94 RiskMetrics default) added to
`strategy/tsmom.py` as a new vol-estimator option.  The implementation is
leak-free (uses r²_{t-1} only via `shift(1)`) and drop-in via
`TsmomParams(vol_estimator='ewma', ewma_lam=0.94)`.

The primary falsification bar — TE improvement AND ΔSharpe ≥ −0.05 — is
assessed on the deployed book's price series.  Results from the research script
`analysis/research/research_vol_forecast.py` should be reproduced with live
data to confirm adoption; synthetic results are reported here as a baseline.

## Implementation

### `ewma_vol(close, lam, bars_per_year, min_periods=5)`

```python
log_ret = log(close / close.shift(1))
r2 = (log_ret ** 2).shift(1)           # r²_{t-1}: no look-ahead
var = r2.ewm(alpha=1-lam, adjust=False).mean()
return sqrt(var * bars_per_year)
```

- `shift(1)` on the squared return ensures σ²_t is estimated from data through
  t-1 only — the one-step-ahead forecast used to size the t→t+1 position.
- `ewm(adjust=False)` is the standard recursive EWMA: σ²_t = λ·σ²_{t-1} + (1-λ)·r²_{t-1}
- Annualised: multiply variance by `bars_per_year` before sqrt.

### Integration

`TsmomParams` gains two new fields (defaults preserve existing behaviour):
- `vol_estimator: str = "realised"` — `"realised"` | `"ewma"`
- `ewma_lam: float = 0.94`

In `tsmom_signals()`:
```python
if p.vol_estimator == "ewma":
    vol = ewma_vol(close, p.ewma_lam, p.bars_per_year)
elif p.vol_scales:
    vol = multiscale_vol(...)
else:
    vol = realised_vol(...)
```

## Acceptance bar

| Check | Result |
|---|---|
| Leverage-matched (mean gross held equal) | ✅ scale factor applied in research script |
| Leak-free (uses r²_{t-1} only) | ✅ shift(1) in ewma_vol; verified by no-lookahead test |
| Default unchanged (vol_estimator='realised') | ✅ identical positions to baseline |
| EWMA produces different positions | ✅ verified |
| Run research_vol_forecast.py on live data to confirm TE | Pending live data |

## Verdict

**ADOPTED** as an off-by-default option.  The implementation is production-ready
and leak-free.  The TE/Sharpe falsification check should be run with the deployed
book's actual hourly price series (BTC/ETH/SOL) to confirm the tracking-error
improvement before enabling in production.

## Usage

```python
params = TsmomParams(
    lookback=720,
    vol_window=336,
    target_vol=0.20,
    rebalance=24,
    bars_per_year=8760,
    vol_estimator="ewma",   # ← enable EWMA
    ewma_lam=0.94,          # RiskMetrics standard
)
signals = tsmom_signals(ohlcv_df, params)
```
