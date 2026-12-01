"""Row packs for the planner exit test (#172).

A run on the unpacked local files must read exactly the rows and bytes it would read
from the campaign's volume, and anything else must fail closed. Uses the loader's
``smoke-npy`` arm (two parts, queries held out from the pool, the wiki arm's layout)
with enough rows that a run's draws leave holes.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

from planner_exit import rowpack as RP  # noqa: E402
from planner_exit import run as R  # noqa: E402
from rabitq_public import datasets as D  # noqa: E402

ARM = "smoke-npy"
PARTS = (70_000, 70_000)  # > 50 held out + 500 queries + 100k plan + 30k fresh
DIM = 8


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("real")
    d = root / D.SPECS[ARM].path
    d.mkdir()
    rng = np.random.default_rng(0)
    for i, n in enumerate(PARTS):
        np.save(
            d / f"part_{i:03d}.npy", rng.standard_normal((n, DIM)).astype(np.float32)
        )
    return root


def _bits(x):
    return np.ascontiguousarray(x, np.float32).view(np.uint32)


def test_unpacked_files_give_a_run_the_same_rows_bit_for_bit(corpus, tmp_path):
    pack = tmp_path / "pack"
    RP.build(ARM, str(corpus), str(pack))
    local = tmp_path / "local"
    RP.unpack(ARM, str(pack), str(local))  # verifies, failing closed

    real, mine = D.Dataset(ARM, str(corpus)), D.Dataset(ARM, str(local))
    assert np.array_equal(_bits(real.queries), _bits(mine.queries))
    pa, qa, fa = R.draws(real, ARM)
    pb, qb, fb = R.draws(mine, ARM)
    assert np.array_equal(pa, pb) and np.array_equal(fa, fb)
    assert np.array_equal(_bits(qa), _bits(qb))
    assert np.array_equal(_bits(real.take(pa)), _bits(mine.take(pb)))
    assert np.array_equal(_bits(real.take(fa)), _bits(mine.take(fb)))

    # Rows no run reads are holes in the local parts, not copies.
    rows = np.load(pack / "rows.npy")
    assert len(rows) < sum(PARTS)
    unread = np.setdiff1d(np.arange(sum(PARTS)), rows)[0]
    part = int(unread >= PARTS[0])
    local_part = np.load(local / "smoke" / f"part_{part:03d}.npy", mmap_mode="r")
    assert not local_part[unread - part * PARTS[0]].any()


def test_the_row_set_is_the_registered_loaders(corpus, tmp_path):
    rows = RP.needed_rows(ARM, str(corpus))
    ds = D.Dataset(ARM, str(corpus))
    plan_pos, _q, fresh_pos = R.draws(ds, ARM)
    qpos = np.sort(
        np.random.default_rng(R.QUERY_SEED).choice(ds.n, R.Q_PLAN, replace=False)
    )
    want = np.unique(
        np.concatenate(
            [
                ds.query_pool_rows,
                ds._pool_rows(qpos),
                ds._pool_rows(plan_pos),
                ds._pool_rows(fresh_pos),
            ]
        )
    )
    assert np.array_equal(rows, want)


def test_a_tampered_pack_fails_closed(corpus, tmp_path):
    pack = tmp_path / "pack"
    RP.build(ARM, str(corpus), str(pack))
    vals = np.load(pack / "vals.npy")
    vals[7, 3] += 1.0
    np.save(pack / "vals.npy", vals)
    with pytest.raises(SystemExit, match="VERIFY FAILED"):
        RP.unpack(ARM, str(pack), str(tmp_path / "local"))


def test_a_pack_missing_a_row_fails_closed(corpus, tmp_path):
    pack = tmp_path / "pack"
    RP.build(ARM, str(corpus), str(pack))
    rows = np.load(pack / "rows.npy")
    vals = np.load(pack / "vals.npy")
    np.save(pack / "rows.npy", rows[:-1])
    np.save(pack / "vals.npy", vals[:-1])
    meta = json.loads((pack / "meta.json").read_text())
    meta["n_rows"] -= 1
    (pack / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="rows outside the pack"):
        RP.unpack(ARM, str(pack), str(tmp_path / "local"))


def test_build_keeps_an_existing_pack(corpus, tmp_path):
    pack = tmp_path / "pack"
    RP.build(ARM, str(corpus), str(pack))
    before = (pack / "meta.json").read_text()
    RP.build(ARM, str(corpus), str(pack))
    assert (pack / "meta.json").read_text() == before
