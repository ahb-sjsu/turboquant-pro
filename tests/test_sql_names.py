"""Table names and column types reach SQL text only if they read as names
and types (issue #370): an identifier cannot be bound as a parameter."""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro import _args
from turboquant_pro.pgvector import TurboQuantPGVector


@pytest.mark.parametrize("ok", ["chunks", "public.chunks", "t_1$", "_x"])
def test_plain_names_pass(ok):
    assert _args.sql_name(ok) == ok


@pytest.mark.parametrize(
    "bad",
    ["x; DROP TABLE y", "a.b.c", "", "1abc", '"Quoted"', "t --", "t(1)", None, 3],
)
def test_anything_else_is_refused(bad):
    with pytest.raises(ValueError):
        _args.sql_name(bad)


@pytest.mark.parametrize(
    "ok",
    [
        "INTEGER",
        "BIGINT",
        "VARCHAR(64)",
        "double precision",
        "TEXT[]",
        "numeric(10, 2)",
    ],
)
def test_column_types_pass(ok):
    assert _args.sql_type(ok) == ok


@pytest.mark.parametrize(
    "bad", ["INT PRIMARY KEY); DROP TABLE x; --", "TEXT;", "", "int -- x"]
)
def test_other_types_are_refused(bad):
    with pytest.raises(ValueError):
        _args.sql_type(bad)


class _NoSQL:
    """A connection that fails the test if any SQL reaches it."""

    def cursor(self):
        raise AssertionError("SQL was sent for a refused name")

    def commit(self):
        raise AssertionError("commit after a refused name")


@pytest.mark.parametrize(
    "call",
    [
        lambda q, c: q.create_compressed_table(c, "t; DROP TABLE x"),
        lambda q, c: q.create_compressed_table(
            c, "t", id_type="INT); DROP TABLE x; --"
        ),
        lambda q, c: q.insert_compressed(c, "t x", [1], np.ones((1, 16), np.float32)),
        lambda q, c: q.search_compressed(c, "t;x", np.ones(16, np.float32)),
        lambda q, c: q.insert_compressed_copy(
            c, "a.b.c", [1], np.ones((1, 16), np.float32)
        ),
        lambda q, c: q.create_calibration_table(c, "t'"),
    ],
)
def test_pgvector_refuses_before_any_sql(call):
    with pytest.raises(ValueError):
        call(TurboQuantPGVector(dim=16, bits=3), _NoSQL())


def test_duckdb_helpers_refuse_bad_relation_names():
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from turboquant_pro import duckdb_ext

    with pytest.raises(ValueError):
        duckdb_ext.hub_census(None, edges="knn_edges; DROP TABLE strata")
