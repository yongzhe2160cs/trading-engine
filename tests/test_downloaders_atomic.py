"""Guard that the auxiliary downloaders write their CSVs atomically.

These downloaders fetch over the network, so rather than exercise the fetch path
we assert the *structural* property we care about: each module routes its cache
write through data.atomic_io.atomic_write (crash-safe: write temp → fsync →
os.replace) instead of a raw ``<path>.open("w")`` (which truncates an existing
file on a crash mid-write). The csv.writer call inside the context manager is
unchanged. Pure source/AST inspection — no network.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Downloaders converted to atomic writes (download_binance covered separately).
ATOMIC_DOWNLOADERS = [
    "download_funding_history",
    "download_dvol",
    "download_onchain",
    "download_marketcap",
    "download_feargreed",
    "download_gtrends",
    "download_funding",
]


def _source(mod: str) -> str:
    return (DATA_DIR / f"{mod}.py").read_text()


@pytest.mark.parametrize("mod", ATOMIC_DOWNLOADERS)
def test_imports_atomic_write(mod):
    assert "from data.atomic_io import atomic_write" in _source(mod)


@pytest.mark.parametrize("mod", ATOMIC_DOWNLOADERS)
def test_uses_atomic_write_context_manager(mod):
    assert "with atomic_write(" in _source(mod)


@pytest.mark.parametrize("mod", ATOMIC_DOWNLOADERS)
def test_no_raw_write_mode_open_of_cache(mod):
    # The non-atomic pattern was `<path>.open("w", newline="")`; it must be gone.
    assert '.open("w"' not in _source(mod)


@pytest.mark.parametrize("mod", ATOMIC_DOWNLOADERS)
def test_no_builtin_write_open(mod):
    # Belt-and-suspenders AST check: no builtin open(..., "w"...) on the cache.
    tree = ast.parse(_source(mod))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "open":
            for a in node.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str) and "w" in a.value:
                    raise AssertionError(f"{mod} still has a write-mode builtin open()")


@pytest.mark.parametrize("mod", ATOMIC_DOWNLOADERS)
def test_module_imports_clean(mod):
    importlib.import_module(f"data.{mod}")
