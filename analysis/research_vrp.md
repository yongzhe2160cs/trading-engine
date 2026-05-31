# R15: Variance Risk Premium (Implied − Realized Vol) — REFUTED

**Question.** DVOL (Deribit implied-vol index, options market) is forward-looking
risk information orthogonal to spot price. The variance risk premium VRP =
implied_vol − realized_vol is a known equity return predictor (a high fear
premium often precedes positive forward returns). Does VRP predict crypto returns
or yield a tradable tilt? (BTC & ETH only — no SOL DVOL.)

**Method.** Hourly DVOL_close (implied vol) minus trailing-168h realized vol.
(A) HAC regression of forward-24h return on VRP + a quartile split. (B) Standalone
tilt (long when VRP > trailing-720h median, daily). 6-month OOS holdout.

## Results

**(A)** VRP → forward-24h return: β = 0.0016, HAC t = **0.47, p = 0.64** (n=90400).
Quartile forward means are **non-monotone** (Q0 +0.13%, Q1 −0.02%, Q2 +0.06%,
Q3 +0.09%) — no clean fear-premium relationship; the highest forward return is in
the *lowest* VRP quartile (opposite of the thesis) and insignificant.

**(B)** Standalone VRP tilt: FULL +0.665, IS +0.512, **OOS +2.380**, mean
+0.435 bp, HAC t = **+1.52, p = 0.127**.

## Verdict: REFUTED (fails the significance gate)

The forward-return regression is clearly null (p=0.64). The standalone tilt has a
*striking* recent OOS Sharpe (+2.38), but its full-sample edge is **not
significant** (HAC t = 1.52, p = 0.127) and IS Sharpe is only 0.512 — so the OOS
pop is **unbacked by in-sample evidence** and reads as one-window regime luck, the
same trap as R12's carry sleeve. Under the pre-registered discipline (p<0.05 AND
OOS>baseline) it fails the p<0.05 leg. This is the *least-dead* of the orthogonal
signals (positive full-sample Sharpe, unlike carry), and re-examining VRP with a
longer options-data history could be worthwhile — but on current evidence it does
not clear the bar. Consistent with the prior "DVOL real but Sharpe-neutral." No
integration.
