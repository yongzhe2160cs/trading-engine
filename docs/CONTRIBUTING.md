# Contributing Guide

How to extend this engine without breaking its core discipline: **every claimed edge is
leak-free, cost-aware, and significance-gated, or it doesn't ship.** This guide covers the
dev environment, the code style, how to run tests, and the playbook for adding a new
strategy.

---

## 1. Philosophy (read this first)

This is a **research engine**, not just a trading bot. The most valuable artifacts in the
repo are the *negative results* — the dozen-plus refuted hypotheses, each with a written
`*_FINDINGS.md`. Before you propose a change, internalise the house rules:

1. **No look-ahead, ever.** A position decided at the close of bar `t` may only earn the
   return realised from `t→t+1`. New signal code must pass the truncated-run property test.
2. **Costs are not optional.** Fees, slippage, and (for always-in books) *funding* must be
   in every backtest. A cost-blind result is meaningless — the project has been burned by
   exactly this (early benchmarks overstated until funding was added).
3. **Significance, not point estimates.** A high Sharpe with `p > 0.05` is not an edge. New
   strategies are judged by `analysis/significance.py` (HAC t-stat + bootstrap CI) and/or
   the fold test, not by a pretty equity curve.
4. **Don't tune on synthetic data.** Synthetic GBM has no persistent regimes; tuning on it
   is overfitting. Validate on real data via the CSV path.
5. **Write the verdict down.** Whether it works or not, document it in a `*_FINDINGS.md`
   and update the memory index. A refutation is a deliverable.

---

## 2. Development environment

```bash
python3 -m venv .venv && source .venv/bin/activate    # Python 3.12+ required
pip install -r requirements.txt
pip install -r requirements-dev.txt                   # ruff, black, mypy, pytest, etc.
```

- **Python 3.12+** is required (`requires-python = ">=3.12"`; deps pinned from a 3.12 venv).
- A separate `.venv-ml` (Python 3.11) exists only for the refuted ML experiments
  (`requirements-ml.txt`). You don't need it for normal work.
- Copy `.env.example` → `.env` if you'll touch live/exchange code (tests don't need it —
  ccxt imports are lazy and the live trader takes an injectable broker).

---

## 3. Running tests

```bash
python -m pytest -q                    # full suite (testpaths=tests, -q --tb=short)
python -m pytest tests/test_tsmom_internals.py -q          # one file
python -m pytest -q -k "tsmom and not daemon"              # by keyword
```

### Coverage

```bash
python -m pytest --cov --cov-report=term-missing
```

Coverage is configured (`pyproject.toml`) over `strategy`, `risk`, `backtest`, `config`
with `fail_under = 80`. Live-money modules (daemon/risk/tsmom_trader/trader) are held to
100 % — see the QA-coverage memory. **New code in those modules needs full coverage.**

### A note on the local suite

The *full* local pytest run can hang in some environments. The pragmatic project signal is
**GitHub Actions CI** — push your branch and let CI be the gate. If you run locally, prefer
targeted files/keywords over the whole suite. Optimizer tests use monkeypatched tiny grids
to stay fast; keep them that way.

---

## 4. Code style

Enforced by pre-commit and CI. Match the surrounding code.

| Tool | Config | Rule |
| --- | --- | --- |
| **black** | line-length **100**, py312 | The formatter. Run `black .` before committing. |
| **ruff** | line-length 100, selects `E,F,W` | Linter. Several rules are intentionally ignored (see below). |
| **mypy** | py312, `ignore_missing_imports` | Type-checks a **specific allowlist** of core files only. |

```bash
black .
ruff check .
mypy            # checks the files listed in [tool.mypy]
```

### Ruff ignores (deliberate)

`E701/E702` (multi-statement lines), `F841` (unused vars — common in `run_*.py` studies),
`E741`, `E722`, `E402` (the `sys.path` setup pattern), `F821`, `E501` (black owns line
length). Don't "fix" these globally; they reflect real codebase patterns.

### mypy scope

mypy only checks the core deployable/analysis files (`strategy/tsmom.py`, `risk/manager.py`,
`backtest/engine.py`, `analysis/significance.py`, `analysis/tsmom_gate.py`, etc.). **If you
touch one of those, it must stay mypy-clean.** Exploratory `run_*.py` scripts are not type-
checked — but new *library* code that the deployable path depends on should be added to the
`files` list.

### Type hints & docstrings

- **Type hints on all public function signatures.** The core modules are fully annotated;
  match that.
- **Google-style docstrings** on public functions and classes (Args / Returns / Raises),
  and a module-level docstring explaining purpose, inputs, outputs, dependencies. Look at
  `strategy/tsmom.py` and `risk/manager.py` as the reference standard — they explain the
  *why* (causality, cost modelling) inline, not just the *what*.

---

## 5. CI gate order

CI runs (and fails on) roughly this order — get them green locally before pushing:

```
pytest  →  deploy gate  →  ruff  →  black --check  →  mypy (allowlist)  →  pip-audit
```

The **deploy gate** (`python -m analysis.tsmom_gate`) is part of CI: a change that breaks
the deployable edge fails the build. `pip-audit` checks dependencies for known CVEs.

---

## 6. Adding a new strategy (the playbook)

Strategies live in `strategy/` and follow the TSMOM template. Here's the end-to-end path,
using a hypothetical "carry" signal as the example.

### 6.1 Write the signal — pure, vectorised, leak-free

```python
# strategy/carry.py
"""<One-line what>. <Why it might have an edge>. <Citation if any>.

Signal at bar t: ...
Causality: bar t uses only data at or before t; the position is applied to t→t+1.
"""
from dataclasses import dataclass
import pandas as pd

@dataclass
class CarryParams:
    lookback: int = 168
    # ... defaults that reproduce the textbook baseline

def carry_signals(df: pd.DataFrame, params: CarryParams | None = None) -> pd.DataFrame:
    """Return direction/weight/position columns aligned to df.index. Leak-free."""
    ...
```

Rules:

- **Causal by construction** — use `.shift()` so no future bar leaks in; force the warmup
  window flat.
- Return a `position` column (signed target exposure) so it composes with the existing
  backtest/portfolio helpers.
- Keep params in a frozen-ish `@dataclass` whose **defaults reproduce the plain baseline**
  (so an unset instance is the textbook strategy and every knob is an explicit deviation).

### 6.2 Backtest net of costs

Mirror `backtest_tsmom` / `tsmom_net_returns`: charge `(fee_bps + slippage_bps)` on
turnover, and `funding_drag()` on `|position|` if the book is always-in. Apply the position
to `close.shift(-1)/close - 1`.

### 6.3 Test it (test-first is the norm)

Add `tests/test_carry.py`. At minimum:

- A **no-look-ahead** test: results on a truncated series match the full-run prefix.
- A **baseline-equivalence** test: default params reproduce the textbook formula.
- An **edge-case** test: empty/short input returns a flat result, not a crash.

### 6.4 Significance, not vibes

```python
from analysis.significance import significance_report
rep = significance_report(net_returns.to_numpy(), bars_per_year=365, label="carry")
# Deployable only if nw_p < 0.05 AND the bootstrap Sharpe CI excludes 0.
```

Run it on **real** data (`data/cache/*.csv` via `data/csv_loader.py`), across folds, net of
funding. If it doesn't clear the bar, that's a finding — write it up.

### 6.5 Write a runner and a findings doc

- `run_carry_compare.py` — the study script (IS/OOS or rolling WFO on a *fixed* config; no
  grid-search-then-report, which overfits).
- `CARRY_FINDINGS.md` — the verdict (works/refuted), the numbers, and *why*. Add a line to
  the memory index.

### 6.6 Only if it clears the gate

A genuinely significant strategy can be wired into a deploy gate (analogous to
`analysis/tsmom_gate.py`) and a live path. Until then it stays a study. **Don't add an
unvalidated strategy to the live daemon.**

---

## 7. Git & PR workflow

- **Branch off `main`** (or off `origin/main` in a worktree if multiple agents/sessions are
  active — many share this checkout and will scramble a shared working tree).
- **Stage explicit file lists** (`git add path/a path/b`), never `git add -A` — concurrent
  work pollutes the index.
- Keep PRs scoped. Title with a conventional prefix (`feat`, `fix`, `research`, `docs`,
  `test`, `refactor`).
- Get **CI green** before requesting review. The deploy gate, tests, and the formatters all
  run there.
- Commit message footer (repo convention):

  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  ```

> **Automation warning.** This repo has had automation that auto-merges PRs to `main` and a
> bot that spams draft PRs. If you see unexpected merges/drafts, that's the cause — disable
> both rather than fighting them.

---

## 8. Documentation

- Docstrings and type hints as in §4.
- Cross-link related guides with relative links (this `docs/` dir + the top-level
  `*_FINDINGS.md` and `*.md`).
- When you change the deployable config or a risk default, update
  [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md) / [`RISK_GUIDE.md`](RISK_GUIDE.md) so the docs don't
  drift from `config/settings.py`.
- A negative result without a written finding is an incomplete contribution.

---

## 9. Project map (where things live)

| Path | What |
| --- | --- |
| `strategy/` | Signal logic (`tsmom.py` is the deployable one; the rest are studied/refuted). |
| `risk/manager.py` | Position sizing + circuit breakers (backtest & live share it). |
| `backtest/` | Authoritative event-driven `engine.py`, `optimizer.py`, `forward_sim.py`. |
| `config/settings.py` | All params, `TSMOM_DEPLOY_PARAMS`, execution/funding constants. |
| `live/` | `tsmom_daemon.py`, `tsmom_trader.py`, `preflight.py`, `reconcile.py`, `metrics.py`, alerting, heartbeat. |
| `analysis/` | `significance.py`, `edge_gate.py`, `tsmom_gate.py`, reporting. |
| `data/` | `download_binance.py`, `csv_loader.py`, `fetcher.py`, cache. |
| `run_*.py` | Study runners and live entry points. |
| `docs/` + `*_FINDINGS.md` | This guide set + research verdicts. |

---

*See also:* [`SIGNAL_GUIDE.md`](SIGNAL_GUIDE.md), [`RISK_GUIDE.md`](RISK_GUIDE.md),
[`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md), [`FAQ.md`](FAQ.md),
[`ARCHITECTURE.md`](../ARCHITECTURE.md), [`STRATEGY.md`](../STRATEGY.md).
