"""Guard that data.fetcher and core.data_manager write their caches atomically.

Both write through data.atomic_io.atomic_write (write temp -> fsync ->
os.replace) instead of a raw df.to_parquet(path) / df.to_csv(path), so a crash
mid-write can't truncate an existing cache file. Source/AST inspection — no
network, no ccxt calls.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from data.atomic_io import atomic_write

REPO = Path(__file__).resolve().parents[1]
FETCHER = REPO / "data" / "fetcher.py"
DATA_MANAGER = REPO / "core" / "data_manager.py"


def test_fetcher_imports_and_uses_atomic_write():
    src = FETCHER.read_text()
    assert "from data.atomic_io import atomic_write" in src
    assert "with atomic_write(" in src
    # The raw, non-atomic parquet write must be gone.
    assert "df.to_parquet(cache_file)" not in src


def test_data_manager_imports_and_uses_atomic_write():
    src = DATA_MANAGER.read_text()
    assert "from data.atomic_io import atomic_write" in src
    assert "with atomic_write(" in src
    assert "df.to_csv(filepath)" not in src


def _no_bare_frame_write(src: str) -> None:
    """No df.to_parquet(<path>) / df.to_csv(<path>) outside an atomic_write block.

    Heuristic AST check: a to_parquet/to_csv call whose first arg is a Name
    (a path variable) is the non-atomic pattern; inside atomic_write the arg is
    the yielded handle ``fh``, which we allow.
    """
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("to_parquet", "to_csv") and node.args:
                first = node.args[0]
                if isinstance(first, ast.Name):
                    assert first.id == "fh", f"non-atomic {node.func.attr}({first.id}) found"


def test_fetcher_no_bare_frame_write():
    _no_bare_frame_write(FETCHER.read_text())


def test_data_manager_no_bare_frame_write():
    _no_bare_frame_write(DATA_MANAGER.read_text())


def test_atomic_write_parquet_roundtrip(tmp_path):
    # The behaviour the fetcher relies on: to_parquet through the binary handle.
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    path = tmp_path / "x.parquet"
    with atomic_write(path, mode="wb", encoding=None) as fh:
        df.to_parquet(fh)
    assert pd.read_parquet(path).equals(df)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.parquet"]


def test_atomic_write_csv_roundtrip(tmp_path):
    # The behaviour data_manager relies on: to_csv through the text handle.
    df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    path = tmp_path / "y.csv"
    with atomic_write(path, mode="w") as fh:
        df.to_csv(fh)
    assert (tmp_path / "y.csv").exists()
    back = pd.read_csv(path, index_col=0)
    assert list(back.columns) == ["a", "b"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["y.csv"]
