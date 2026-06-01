"""
Principled signal ensemble — see ``docs/design_signal_ensemble.md`` for the spec.

The project has exactly **one** validated signal (vol-targeted TSMOM); every
other signal is refuted standalone or Sharpe-neutral as an overlay. So this is
not "average a basket of edges" — it is a *bounded-risk combination layer* whose
guarantee is: **the worst an overlay can do is nothing.**

Two component kinds:
  * **directional** g_k ∈ [−1,+1] — signed conviction (TSMOM is the backbone g_0);
  * **modulating**  m_k ≥ 0       — a sign-agnostic multiplier (IV mult, regime gate).

Every overlay is shrunk toward "ignore me" by a factor λ tied to its
*out-of-sample* credibility (Deflated Sharpe). With no evidence (DSR ≤ 0.5) an
overlay contributes nothing and the ensemble reproduces pure TSMOM bit-for-bit.
This is the discipline the Session-8 combination study (memory
``session8_alpha_combinations``) showed is mandatory: naive overlays overfit
in-sample and bleed out-of-sample.

All functions are pure, operate on causal 1h-grid-aligned Series, and add no
persisted state, so leak-freeness is inherited from the components.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "Component",
    "shrinkage",
    "sign_agreement",
    "aggregate_directional",
    "aggregate_modulating",
    "ensemble_position",
]

DIRECTIONAL = "directional"
MODULATING = "modulating"


@dataclass
class Component:
    """One ensemble input.

    Attributes:
        name: identifier (for diagnostics).
        kind: ``"directional"`` (signed conviction in [-1,1]) or
            ``"modulating"`` (non-negative multiplier).
        series: causal, 1h-grid-aligned signal.
        dsr: out-of-sample credibility in [0,1] — the component's Deflated Sharpe
            Ratio (``analysis/significance.py``, Item 1). 0.5 = "no evidence" →
            the component is shrunk completely away and contributes nothing.
        is_gate: a modulating component that is a hard {0,1} risk gate rather than
            an alpha claim; its β is forced to 1 (no shrinkage) — a gate is a risk
            control, applied regardless of DSR. Ignored for directional kinds.
    """

    name: str
    kind: str
    series: pd.Series
    dsr: float = 0.5
    is_gate: bool = False

    def __post_init__(self):
        if self.kind not in (DIRECTIONAL, MODULATING):
            raise ValueError(f"kind must be {DIRECTIONAL!r} or {MODULATING!r}, got {self.kind!r}")


def shrinkage(dsr: float) -> float:
    """λ = clip((DSR − 0.5) / 0.5, 0, 1).

    0 at/below DSR 0.5 (no out-of-sample evidence → ignore the overlay), ramping
    linearly to 1 at DSR 1.0 (certain the true Sharpe > 0). This is the single
    lever that makes adding a signal *monotone-safe*: an un-validated overlay's
    weight is exactly 0.
    """
    return float(np.clip((dsr - 0.5) / 0.5, 0.0, 1.0))


def sign_agreement(g_k: pd.Series, g_0: pd.Series, window: int) -> pd.Series:
    """Rolling fraction of bars where ``g_k`` agrees in sign with the backbone
    ``g_0`` over a trailing ``window``. Bars where either is flat (sign 0) are
    neutral (counted as 0.5 agreement). Causal: trailing window only.

    An overlay that *systematically disagrees* with the validated backbone is
    down-weighted rather than trusted as "contrarian alpha" — that claim must
    pass its own gate (a high ``dsr``) before it is believed.
    """
    s_k = np.sign(g_k)
    s_0 = np.sign(g_0)
    both_active = (s_k != 0) & (s_0 != 0)
    match = np.where(both_active, (s_k == s_0).astype(float), 0.5)
    match = pd.Series(match, index=g_k.index)
    return match.rolling(window, min_periods=1).mean()


def aggregate_directional(
    components: list[Component],
    backbone: pd.Series,
    rho_max: float = 0.5,
    window: int = 720,
) -> pd.Series:
    """Shrunk, backbone-relative blend of directional convictions, clipped to
    [−1,+1].

        g_ens = clip( g_0 + Σ_k a_k · g_k , −1, +1 )
        a_k   = ρ_max · λ_k · sign_agreement_k          ∈ [0, ρ_max]

    The backbone ``g_0`` always enters with weight 1; each overlay enters with at
    most ``rho_max`` (default 0.5) so no single overlay can outvote the validated
    edge even at full credibility (λ=1, perfect agreement). With no overlays — or
    all λ=0 — this returns ``backbone`` unchanged (the regression guard).
    """
    g = backbone.copy()
    for c in components:
        if c.kind != DIRECTIONAL:
            continue
        lam = shrinkage(c.dsr)
        if lam <= 0.0:
            continue
        agree = sign_agreement(c.series, backbone, window)
        a_k = rho_max * lam * agree
        g = g + a_k * c.series.reindex(g.index).fillna(0.0)
    return g.clip(-1.0, 1.0)


def aggregate_modulating(
    components: list[Component],
    window: int = 720,
) -> pd.Series:
    """Geometric product of mean-1-normalised modulators, each shrunk by its DSR.

        M = Π_j ( m_j / mean_window(m_j) ) ^ β_j
        β_j = 1 if gate else λ_j

    Normalising each modulator to trailing mean 1 stops an "on average neutral"
    modulator from silently de-levering the book; raising to β_j shrinks a
    non-validated modulator toward 1 (a no-op). A hard gate (m∈{0,1}) uses β=1 so
    a 0 zeroes the product regardless of DSR — it is a risk control, not alpha.
    Returns a Series of 1.0 when there are no modulating components.
    """
    mods = [c for c in components if c.kind == MODULATING]
    if not mods:
        # need an index to return on; caller multiplies, so derive from first comp
        idx = components[0].series.index if components else None
        return pd.Series(1.0, index=idx) if idx is not None else pd.Series(dtype=float)

    M = pd.Series(1.0, index=mods[0].series.index)
    for c in mods:
        beta = 1.0 if c.is_gate else shrinkage(c.dsr)
        if beta <= 0.0:
            continue
        m = c.series.reindex(M.index)
        if c.is_gate:
            factor = m.fillna(1.0)  # gate: use raw {0,1}, no normalisation
        else:
            roll_mean = m.rolling(window, min_periods=1).mean()
            norm = (m / roll_mean).replace([np.inf, -np.inf], np.nan).fillna(1.0)
            factor = np.power(norm.clip(lower=0.0), beta)
        M = M * factor
    return M


def ensemble_position(
    backbone_signals: pd.DataFrame,
    components: list[Component] | None = None,
    rho_max: float = 0.5,
    window: int = 720,
) -> pd.Series:
    """The ensemble's signed target exposure.

        position_ens = position_tsmom · (g_ens / direction) · M

    ``backbone_signals`` is a ``tsmom_signals(...)`` frame (needs ``direction`` and
    ``position`` columns). The ensemble modulates the *already-throttled* TSMOM
    ``position`` by (a) a conviction-scale factor ``g_ens / direction`` — how much
    the overlays changed conviction relative to the backbone — and (b) the
    modulator product ``M``. With ``components`` empty/None, ``g_ens == direction``
    so the scale is exactly 1 and this returns ``backbone_signals['position']``
    **bit-for-bit** — the provable "ensemble degrades to pure TSMOM" guarantee.

    Crucially this builds on the throttled ``position`` rather than re-multiplying
    the *un-throttled* ``weight``: vol-targeting AND the rebalance throttle are
    inherited untouched, so the ensemble cannot silently re-introduce hourly
    churn on the vol-target. Where the backbone is flat (``direction == 0``) the
    position is already 0, so the scale is irrelevant (set to 1). Feed the result
    through the same backtest/live path as ``tsmom_signals['position']``.
    """
    comps = components or []
    backbone = backbone_signals["direction"].astype(float)
    base_position = backbone_signals["position"].astype(float)

    g_ens = aggregate_directional(comps, backbone, rho_max=rho_max, window=window)
    # conviction scale relative to the backbone; 1 where the backbone is flat
    # (base_position is 0 there anyway, so the factor cannot matter).
    denom = backbone.where(backbone != 0.0, np.nan)
    scale = (g_ens / denom).fillna(1.0)

    if any(c.kind == MODULATING for c in comps):
        M = aggregate_modulating(comps, window=window).reindex(g_ens.index).fillna(1.0)
    else:
        M = pd.Series(1.0, index=g_ens.index)

    return (base_position * scale * M).fillna(0.0)
