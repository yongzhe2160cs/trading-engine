# R16: VRP Tilt — Adversarial Robustness — DEFINITIVELY REFUTED

**Context.** R15's VRP tilt had a striking OOS Sharpe (+2.38) but insignificant
full-sample (HAC t=1.52, p=0.127). This deep-dive settles whether the OOS is a
real edge or luck.

## Results

**1. Per-year Sharpe (unstable):**

| 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| +0.43 | +2.00 | −0.73 | +0.02 | +0.42 | +2.13 |

Two strong years (2022, 2026) carry it; one negative; the rest ≈ 0.

**2. Stationary-bootstrap Sharpe CI:**
- FULL: Sharpe 0.665, boot-95% **[−0.155, 1.497]** (straddles 0), P(Sharpe≤0) =
  **5.3%**, nw_p = 0.127.
- OOS: Sharpe 2.38, boot-95% **[−0.371, 5.131]** (straddles 0), P(Sharpe≤0) =
  4.6%, nw_p = 0.106.

**3. OOS PnL concentration (smoking gun):** OOS total +56.87%; **top-5 days
+43.03% = 76% of the entire net OOS PnL.**

**4. Market-beta check:** β to equal-weight market = −0.18 (r²=0.039) — *not*
disguised beta; but the market-neutral residual Sharpe is +0.744, HAC t **+1.70**
(still insignificant).

## Verdict: DEFINITIVELY REFUTED

Every robustness lens fails it: the full-sample Sharpe CI **includes zero**
(P(Sharpe≤0)=5.3%), per-year performance is **unstable** (carried by 2022 & 2026),
and **76% of the headline OOS comes from just 5 days** — the +2.38 OOS Sharpe is
concentrated tail luck (vol-spike days where the signal happened to be
positioned), not a harvestable edge. It is not even disguised market beta, but
the residual is still insignificant (t=1.70). This closes the one lead that
showed OOS life and confirms the session-wide conclusion. The disciplined process
worked exactly as intended: the signal that looked alive out-of-sample dissolved
under adversarial stress-testing. No integration.
