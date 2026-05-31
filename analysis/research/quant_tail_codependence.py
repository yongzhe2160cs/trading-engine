"""Quant deep-dive Part 3 — tail co-dependence, ES, underwater time, drawdown-quality ratios, rolling beta.

Lightweight: reads results/tsmom_series_cache.csv directly via csv+numpy. No pandas.
Columns: timestamp, pooled, BTC, ETH, SOL, btc_buyhold (per-bar 1h net returns).
"""
import csv
import math
import numpy as np

PATH = "results/tsmom_series_cache.csv"
BARS_PER_DAY = 24
BARS_PER_YEAR = 24 * 365

ts, pooled, btc, eth, sol, bh = [], [], [], [], [], []
with open(PATH) as f:
    r = csv.DictReader(f)
    for row in r:
        ts.append(row["timestamp"])
        pooled.append(float(row["pooled"]))
        btc.append(float(row["BTC"]))
        eth.append(float(row["ETH"]))
        sol.append(float(row["SOL"]))
        bh.append(float(row["btc_buyhold"]) if row["btc_buyhold"] not in ("", None) else 0.0)

pooled = np.array(pooled); btc = np.array(btc); eth = np.array(eth); sol = np.array(sol); bh = np.array(bh)
n = len(pooled)
print(f"sample bars={n}  {ts[0]} -> {ts[-1]}")


def daily_agg(x):
    """Compound 1h net returns into daily."""
    full = (len(x) // BARS_PER_DAY) * BARS_PER_DAY
    x = x[:full].reshape(-1, BARS_PER_DAY)
    return np.prod(1.0 + x, axis=1) - 1.0


pd_, bd, ed, sd, bhd = (daily_agg(z) for z in (pooled, btc, eth, sol, bh))
print(f"daily obs={len(pd_)}")

# ---- 1. Exceedance / tail co-dependence between sleeves (daily) ----
print("\n=== 1. TAIL CO-DEPENDENCE (daily sleeve returns) ===")
sleeves = {"BTC": bd, "ETH": ed, "SOL": sd}
names = list(sleeves)


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def lower_tail_dep(a, b, q=0.10):
    """P(b in its worst-q | a in its worst-q) — empirical lower tail dependence."""
    ta = np.quantile(a, q)
    tb = np.quantile(b, q)
    a_bad = a <= ta
    both = a_bad & (b <= tb)
    return both.sum() / max(a_bad.sum(), 1)


print("pair      full-corr   lower10%-codep   lower5%-codep")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        ai, aj = sleeves[names[i]], sleeves[names[j]]
        # symmetric average of conditional both-ways
        ltd10 = 0.5 * (lower_tail_dep(ai, aj, 0.10) + lower_tail_dep(aj, ai, 0.10))
        ltd5 = 0.5 * (lower_tail_dep(ai, aj, 0.05) + lower_tail_dep(aj, ai, 0.05))
        print(f"{names[i]}-{names[j]}   {pearson(ai, aj):+.3f}      {ltd10:.3f}            {ltd5:.3f}")

# baseline: if independent, P(both in worst q | one in worst q) = q
print("(independence baseline: lower10%=0.10, lower5%=0.05)")

# ---- 2. Expected shortfall / CVaR (daily pooled) ----
print("\n=== 2. EXPECTED SHORTFALL (daily pooled book) ===")
for cl in (0.95, 0.99):
    var = np.quantile(pd_, 1 - cl)
    es = pd_[pd_ <= var].mean()
    print(f"  VaR{int(cl*100)} = {var*100:+.2f}%/day   ES{int(cl*100)} = {es*100:+.2f}%/day")
# Cornish-Fisher adjusted VaR (accounts for skew/kurt)
mu, sd_d = pd_.mean(), pd_.std(ddof=1)
sk = float(((pd_ - mu) ** 3).mean() / sd_d ** 3)
ku = float(((pd_ - mu) ** 4).mean() / sd_d ** 4)  # raw kurtosis
z = 1.645  # 95%
zcf = z + (z**2 - 1) * sk / 6 + (z**3 - 3 * z) * (ku - 3) / 24 - (2 * z**3 - 5 * z) * sk**2 / 36
print(f"  daily skew={sk:+.3f}  excess-kurt={ku-3:+.2f}")
print(f"  Gaussian VaR95={-(mu - z*sd_d)*100:.2f}%  Cornish-Fisher VaR95={-(mu - zcf*sd_d)*100:.2f}%")

# ---- 3. Underwater-time distribution (daily equity) ----
print("\n=== 3. UNDERWATER TIME (daily pooled equity) ===")
eq = np.cumprod(1.0 + pd_)
peak = np.maximum.accumulate(eq)
dd = eq / peak - 1.0
underwater = dd < -1e-9
# spell lengths
spells = []
cur = 0
for u in underwater:
    if u:
        cur += 1
    elif cur:
        spells.append(cur); cur = 0
if cur:
    spells.append(cur)
spells = np.array(spells)
pct_uw = underwater.mean() * 100
print(f"  % of days underwater: {pct_uw:.1f}%")
print(f"  # distinct drawdown spells: {len(spells)}")
print(f"  longest spell: {spells.max()} days ({spells.max()/365:.2f} yr)")
print(f"  median / 90th-pct spell: {int(np.median(spells))} / {int(np.quantile(spells,0.9))} days")
print(f"  max drawdown (daily): {dd.min()*100:.1f}%")

# ---- 4. Drawdown-quality ratios ----
print("\n=== 4. DRAWDOWN-QUALITY RATIOS ===")
yrs = len(pd_) / 365.0
cagr = eq[-1] ** (1 / yrs) - 1
ulcer = math.sqrt(np.mean((dd * 100) ** 2))  # Ulcer index (%)
calmar = cagr / abs(dd.min())
martin = (cagr * 100) / ulcer  # Martin / Ulcer Performance Index
# Sterling: CAGR / (avg of annual max DDs) ~ approximate with avg of worst-10 spells' depth
print(f"  CAGR (daily-compounded): {cagr*100:.1f}%")
print(f"  Max DD: {dd.min()*100:.1f}%   Calmar: {calmar:.2f}")
print(f"  Ulcer index: {ulcer:.2f}%   Martin ratio: {martin:.2f}")

# ---- 5. Rolling 1-yr beta to BTC buy-and-hold (daily) ----
print("\n=== 5. ROLLING 1-YR BETA TO BTC-HODL (daily) ===")
W = 365
betas = []
for k in range(W, len(pd_)):
    y = pd_[k - W:k]
    x = bhd[k - W:k]
    vx = np.var(x)
    b = np.cov(x, y)[0, 1] / vx if vx > 0 else 0.0
    betas.append(b)
betas = np.array(betas)
print(f"  windows: {len(betas)}")
print(f"  beta mean={betas.mean():+.3f}  std={betas.std():.3f}  min={betas.min():+.3f}  max={betas.max():+.3f}")
print(f"  % windows |beta|<0.1 (market-neutral): {(np.abs(betas)<0.1).mean()*100:.0f}%")
print(f"  latest 1-yr beta: {betas[-1]:+.3f}")
