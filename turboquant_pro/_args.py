"""Argument checks shared by every search entry point.

One definition of what ``k``, ``rerank`` and a query batch may be, so the flat,
IVF, sharded and HNSW paths refuse the same bad input with the same message
instead of each failing its own way (a segfault in the kernel for ``k=0``,
issue #345).

The result contract they share: a search returns ``(ids, scores)`` of shape
``(n_queries, k)``. Where fewer than ``k`` rows can be returned (a small index,
tombstones, an IVF probe that reaches fewer rows), the missing slots hold id
``-1`` and score ``NaN``; mask them with ``ids >= 0`` before indexing a corpus,
since ``corpus[-1]`` is silently the last row.
"""

from __future__ import annotations

import numbers
import re

import numpy as np


def check_k(k, name: str = "k") -> int:
    """``k`` as a Python int, or a TypeError/ValueError naming the problem."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {k!r}")
    if k < 1:
        raise ValueError(f"{name} must be at least 1, got {k}")
    return int(k)


def check_rerank(rerank) -> int:
    """The rerank oversampling factor as a non-negative int (0 = no rerank)."""
    if rerank is None:
        return 0
    if not isinstance(rerank, (numbers.Integral, np.bool_)):
        raise TypeError(f"rerank must be a non-negative integer, got {rerank!r}")
    if rerank < 0:
        raise ValueError(f"rerank must be non-negative, got {rerank}")
    return int(rerank)


def as_queries(queries, dim: int) -> np.ndarray:
    """A float32 query batch of shape ``(n, dim)``; one 1-D query becomes ``(1, dim)``.

    Refuses another rank, another width, and NaN or infinite entries (which would
    rank arbitrarily rather than fail)."""
    q = np.asarray(queries, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    if q.ndim != 2:
        raise ValueError(
            f"queries must be one vector or a 2-D batch of shape (n, {dim}), "
            f"got shape {q.shape}"
        )
    if q.shape[1] != dim:
        raise ValueError(f"queries have dimension {q.shape[1]}; the index takes {dim}")
    if not np.isfinite(q).all():
        raise ValueError("queries contain NaN or infinite values")
    return q


def as_row_filter(filter, n_rows: int):
    """A search filter as ``("mask", bool array of n_rows)`` or ``("ids", int64
    array)``.

    A filter names the rows a search may return: a boolean array with one entry
    per stored row, or an iterable of integer ids. Anything else is refused."""
    if isinstance(filter, (str, bytes)):
        raise ValueError("filter must be integer ids or a boolean array")
    try:
        f = filter if isinstance(filter, np.ndarray) else np.asarray(list(filter))
    except TypeError:
        raise ValueError(
            "filter must be an iterable of integer ids or a boolean array over "
            "the stored rows"
        ) from None
    if f.dtype == np.bool_:
        if f.shape != (n_rows,):
            raise ValueError(
                f"a boolean filter needs one entry per stored row, ({n_rows},); "
                f"got shape {tuple(f.shape)}"
            )
        return "mask", f
    if f.ndim != 1 or (f.size and f.dtype.kind not in "iu"):
        raise ValueError(
            "filter must be a 1-D sequence of integer ids or a boolean array "
            f"over the stored rows; got dtype {f.dtype}, shape {tuple(f.shape)}"
        )
    return "ids", f.astype(np.int64)


def pad_results(ids: np.ndarray, scores: np.ndarray, k: int):
    """``(ids, scores)`` cut or padded to ``k`` columns; empty slots -1 / NaN."""
    ids = np.asarray(ids, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float32)
    nq = ids.shape[0]
    out_ids = np.full((nq, k), -1, dtype=np.int64)
    out_sc = np.full((nq, k), np.nan, dtype=np.float32)
    w = min(k, ids.shape[1])
    out_ids[:, :w] = ids[:, :w]
    out_sc[:, :w] = scores[:, :w]
    empty = out_ids < 0
    out_ids[empty] = -1
    out_sc[empty] = np.nan
    return out_ids, out_sc


_SQL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*(\.[A-Za-z_][A-Za-z0-9_$]*)?")
_SQL_TYPE = re.compile(
    r"[A-Za-z][A-Za-z0-9_ ]*(\(\s*\d+\s*(,\s*\d+\s*)?\))?(\[\])?", re.ASCII
)


def sql_name(name: str, what: str = "table name") -> str:
    """``name`` if it is a plain SQL identifier, optionally schema-qualified.

    Table and view names are written into SQL text (a driver cannot bind an
    identifier), so anything else is refused rather than quoted: quoting
    would change how an existing name resolves (``Chunks`` folds to
    ``chunks`` unquoted).
    """
    if not isinstance(name, str) or not _SQL_NAME.fullmatch(name):
        raise ValueError(
            f"{what} must be a plain SQL identifier (letters, digits, _ and $, "
            f"optionally schema.name), got {name!r}"
        )
    return name


def sql_type(name: str) -> str:
    """``name`` if it reads as a SQL column type (``BIGINT``, ``VARCHAR(64)``,
    ``double precision``, ``TEXT[]``); anything else is refused."""
    if not isinstance(name, str) or not _SQL_TYPE.fullmatch(name.strip()):
        raise ValueError(f"not a SQL column type: {name!r}")
    return name.strip()
