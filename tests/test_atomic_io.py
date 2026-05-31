"""Tests for data.atomic_io — crash-safe cache writes."""

from __future__ import annotations

import csv

import pytest

from data import atomic_io


# --- atomic_write_text ---------------------------------------------------
def test_write_text_creates_file(tmp_path):
    p = tmp_path / "a.txt"
    ret = atomic_io.atomic_write_text(p, "hello")
    assert ret == p
    assert p.read_text() == "hello"


def test_write_text_creates_parent_dirs(tmp_path):
    p = tmp_path / "nested" / "deep" / "a.txt"
    atomic_io.atomic_write_text(p, "x")
    assert p.read_text() == "x"


def test_write_text_overwrites(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("old")
    atomic_io.atomic_write_text(p, "new")
    assert p.read_text() == "new"


# --- atomic_write_csv ----------------------------------------------------
def test_write_csv_with_header(tmp_path):
    p = tmp_path / "d.csv"
    atomic_io.atomic_write_csv(p, [[1, 2, 3], [4, 5, 6]], header=["a", "b", "c"])
    rows = list(csv.reader(p.open()))
    assert rows[0] == ["a", "b", "c"]
    assert rows[1] == ["1", "2", "3"]
    assert len(rows) == 3


def test_write_csv_no_header(tmp_path):
    p = tmp_path / "d.csv"
    atomic_io.atomic_write_csv(p, [[1, 2], [3, 4]])
    rows = list(csv.reader(p.open()))
    assert rows == [["1", "2"], ["3", "4"]]


def test_write_csv_empty_rows(tmp_path):
    p = tmp_path / "d.csv"
    atomic_io.atomic_write_csv(p, [], header=["a", "b"])
    rows = list(csv.reader(p.open()))
    assert rows == [["a", "b"]]


# --- atomicity guarantees ------------------------------------------------
def test_failure_leaves_original_intact(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("original,data\n1,2\n")

    def boom():
        yield [1, 2]
        raise RuntimeError("network died mid-pagination")

    with pytest.raises(RuntimeError, match="network died"):
        atomic_io.atomic_write_csv(p, boom())

    # Original content is untouched, not truncated.
    assert p.read_text() == "original,data\n1,2\n"


def test_failure_when_target_absent_creates_nothing(tmp_path):
    p = tmp_path / "new.csv"

    def boom():
        yield [1]
        raise ValueError("explode")

    with pytest.raises(ValueError):
        atomic_io.atomic_write_csv(p, boom())
    assert not p.exists()


def test_no_temp_files_left_behind_on_success(tmp_path):
    p = tmp_path / "d.csv"
    atomic_io.atomic_write_csv(p, [[1]], header=["a"])
    leftovers = [q for q in tmp_path.iterdir() if q.name != "d.csv"]
    assert leftovers == []


def test_no_temp_files_left_behind_on_failure(tmp_path):
    p = tmp_path / "d.csv"

    def boom():
        yield [1]
        raise RuntimeError

    with pytest.raises(RuntimeError):
        atomic_io.atomic_write_csv(p, boom())
    assert list(tmp_path.iterdir()) == []


# --- atomic_write context manager ----------------------------------------
def test_context_manager_direct_use(tmp_path):
    p = tmp_path / "x.txt"
    with atomic_io.atomic_write(p) as fh:
        fh.write("line1\n")
        fh.write("line2\n")
    assert p.read_text() == "line1\nline2\n"


def test_context_manager_binary(tmp_path):
    p = tmp_path / "x.bin"
    with atomic_io.atomic_write(p, mode="wb", encoding=None) as fh:
        fh.write(b"\x00\x01\x02")
    assert p.read_bytes() == b"\x00\x01\x02"


def test_context_manager_exception_propagates_and_cleans(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("keep")
    with pytest.raises(KeyError):
        with atomic_io.atomic_write(p) as fh:
            fh.write("partial")
            raise KeyError("boom")
    assert p.read_text() == "keep"
    assert list(tmp_path.iterdir()) == [p]
