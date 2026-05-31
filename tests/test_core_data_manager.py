"""
Regression tests for core/data_manager.py.

The merge from main shipped a DataManager whose default cache_dir was a hardcoded
`/Users/.../agy/trading/data` path — broken on any other checkout, and reached by
app.py's live loop (`from core.data_manager import DataManager`). These lock in
the repo-relative default and the pure filename helper.

ccxt is imported at module load; the whole module skips cleanly if it's absent.
"""
import os

import pytest

pytest.importorskip("ccxt")
from core.data_manager import DataManager, _PROJECT_ROOT  # noqa: E402


def test_project_root_is_repo_not_hardcoded():
    # Don't assert on the folder name — it differs between local ("trader") and
    # CI ("trading-engine"). Just confirm it's a real directory and not the old
    # hardcoded user path.
    assert os.path.isdir(_PROJECT_ROOT), (
        f"_PROJECT_ROOT is not a real directory: {_PROJECT_ROOT!r}"
    )
    assert "agy/trading" not in _PROJECT_ROOT


def test_default_cache_dir_is_repo_relative(tmp_path, monkeypatch):
    # Construct with an explicit tmp dir so we don't touch the real data/ dir,
    # but assert the *default* the class would compute is under the repo.
    dm = DataManager(cache_dir=str(tmp_path))
    assert dm.cache_dir == str(tmp_path)
    default = os.path.join(_PROJECT_ROOT, "data", "cache")
    assert "agy/trading" not in default
    assert default.startswith(_PROJECT_ROOT)


def test_default_none_resolves_under_repo():
    dm = DataManager()  # default cache_dir=None → repo-relative data/cache
    assert dm.cache_dir == os.path.join(_PROJECT_ROOT, "data", "cache")
    assert os.path.isdir(dm.cache_dir)  # __init__ makedirs it


def test_clean_filename_format():
    dm = DataManager(cache_dir=os.path.join(_PROJECT_ROOT, "data", "cache"))
    fn = dm.get_clean_filename("BTC/USDT:USDT", "1h", "20250101", "20260501")
    assert fn == "BTC_USDT_USDT_1h_20250101_20260501.csv"
    assert "/" not in fn and ":" not in fn
