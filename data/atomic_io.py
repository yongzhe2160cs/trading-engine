#!/usr/bin/env python3
"""Atomic file writes for the cache, so a crash never leaves a half-written CSV.

The downloaders (``data/download_binance.py`` et al.) open the destination CSV
and stream rows straight into it. If the process dies — OOM kill, Ctrl-C, a
dropped network mid-pagination followed by an exception — the cache file is left
truncated, and every downstream backtest silently reads corrupt data.

The fix is the standard write-temp-then-rename dance: write to a temporary file
in the *same directory*, ``flush`` + ``fsync`` it, then ``os.replace`` it onto
the target. ``os.replace`` is atomic on POSIX and Windows, so a reader either
sees the complete old file or the complete new one — never a partial write. On
any exception the temp file is cleaned up and the original is untouched.

These are drop-in replacements for the ``open(path, "w")`` + ``csv.writer`` and
``path.write_text`` patterns already in the codebase.
"""

from __future__ import annotations

import csv
import os
import tempfile
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_write(path: Path | str, *, mode: str = "w", encoding: str | None = "utf-8"):
    """Context manager yielding a temp file handle that is atomically renamed.

    Write to the yielded handle as usual; on clean exit it is flushed, fsync'd
    and ``os.replace``-d onto ``path``. On any exception the temp file is removed
    and ``path`` is left unchanged.

    ``mode`` should be a text/binary *write* mode (``"w"`` or ``"wb"``); for
    binary, pass ``encoding=None``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same-directory temp so os.replace stays on one filesystem (atomic).
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, mode, encoding=encoding) as fh:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        # Clean up the temp file; leave the original intact.
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write ``text`` to ``path``. Returns ``path``."""
    path = Path(path)
    with atomic_write(path, mode="w", encoding=encoding) as fh:
        fh.write(text)
    return path


def atomic_write_csv(
    path: Path | str,
    rows: Iterable[Sequence],
    *,
    header: Sequence[str] | None = None,
) -> Path:
    """Atomically write ``rows`` (and optional ``header``) as CSV. Returns ``path``.

    Mirrors the ``csv.writer`` usage in the downloaders: ``header`` is written
    first if given, then each row in ``rows``.
    """
    path = Path(path)
    with atomic_write(path, mode="w", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if header is not None:
            w.writerow(header)
        w.writerows(rows)
    return path
