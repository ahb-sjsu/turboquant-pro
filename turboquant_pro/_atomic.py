"""Crash-safe file writes: a reader sees the old file or the new one, never a
torn mix (issue #369).

Each write goes to a uniquely named temporary file in the target's directory,
is flushed and fsynced, then renamed over the target with ``os.replace`` (atomic
on POSIX and Windows), and the directory is fsynced so the rename itself
survives a crash. On any error the temporary file is removed. Two writers never
share a temporary name, unlike a fixed ``path + ".tmp"``.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterator
from typing import IO, Any


def fsync_dir(path: str) -> None:
    """fsync a directory so a rename in it is durable (a no-op on Windows,
    which has no directory handles to sync)."""
    if os.name == "nt":
        return
    fd = os.open(path or ".", os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_open(path: str | os.PathLike, mode: str = "wb", **kwargs) -> Iterator[IO]:
    """Open a temporary file beside ``path``; on clean exit it replaces ``path``.

    ``mode`` is ``"wb"`` or ``"w"`` (text, with ``kwargs`` such as ``encoding``).
    """
    if mode not in ("wb", "w"):
        raise ValueError(f"atomic_open writes only, got mode {mode!r}")
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(
        dir=directory, prefix=os.path.basename(path) + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, mode, **kwargs) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    fsync_dir(directory)


def write_bytes(path: str | os.PathLike, data: bytes) -> None:
    """Atomically replace ``path`` with ``data``."""
    with atomic_open(path, "wb") as f:
        f.write(data)


def write_json(path: str | os.PathLike, obj: Any, **kwargs) -> None:
    """Atomically replace ``path`` with ``obj`` as JSON (``kwargs`` go to
    :func:`json.dump`). The document is serialized before the file is opened,
    so an object that cannot be serialized leaves the old file untouched."""
    text = json.dumps(obj, **kwargs)
    with atomic_open(path, "w", encoding="utf-8") as f:
        f.write(text)


def save_npy(path: str | os.PathLike, arr) -> None:
    """Atomically write ``arr`` as ``.npy`` to exactly ``path``."""
    import numpy as np

    with atomic_open(path, "wb") as f:
        np.save(f, arr)
