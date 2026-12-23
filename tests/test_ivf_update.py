"""IVFIndex.add, save and open (issue #380).

An IVF index could not take a row after it was built and could not be written
to disk. ``add`` puts new rows in the existing cells; ``save`` / ``open`` round
trip the index through one ``.npz`` file that is read without pickle and
checked before use.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from turboquant_pro import PCAMatryoshka
from turboquant_pro.ivf import IVF_FILE_VERSION, IVFIndex

DIM, OUT, N = 48, 32, 3000


def _corpus(n=N, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((40, DIM)).astype(np.float32) * 2.0
    x = centers[rng.integers(0, 40, n)] + rng.standard_normal((n, DIM)).astype(
        np.float32
    )
    return np.ascontiguousarray(x, dtype=np.float32)


def _blocks(x, block=1000):
    return lambda: (x[s : s + block] for s in range(0, len(x), block))


def _build(x, pca, train, **kw):
    kw.setdefault("nlist", 24)
    return IVFIndex.from_blocks(pca, _blocks(x), n=len(x), train=train, **kw)


@pytest.fixture(scope="module")
def corpus():
    return _corpus()


@pytest.fixture(scope="module")
def pca(corpus):
    p = PCAMatryoshka(input_dim=DIM, output_dim=OUT)
    p.fit(corpus)
    return p


def _same_index(a: IVFIndex, b: IVFIndex):
    np.testing.assert_array_equal(a._members, b._members)
    np.testing.assert_array_equal(a._offsets, b._offsets)
    np.testing.assert_array_equal(np.asarray(a._adc._codes), np.asarray(b._adc._codes))
    np.testing.assert_array_equal(a._adc._cnorm, b._adc._cnorm)
    np.testing.assert_array_equal(a._adc._vrnorm, b._adc._vrnorm)
    np.testing.assert_array_equal(a._radius, b._radius)
    np.testing.assert_array_equal(a._ang_radius, b._ang_radius)
    np.testing.assert_array_equal(a._vr, b._vr)


def _same_results(a, b, q, **kw):
    ia, sa = a.search(q, k=10, **kw)
    ib, sb = b.search(q, k=10, **kw)
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_array_equal(sa, sb)


# --------------------------------------------------------------------------- #
# add                                                                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kw",
    [
        {"bits": 4},
        {"bits": 4, "residual": False},
        {"bit_schedule": [(8, 4), (24, 3)]},
    ],
    ids=["residual", "plain", "segmented"],
)
def test_build_then_add_is_the_index_built_on_all_rows(corpus, pca, kw):
    """The whole claim of add: same projection, same training rows, so the cells
    are the same and every row gets the code the build would give it. The rows
    are added in the batch the build reads them in (1,000 rows), so the float
    arithmetic is the same and the two indexes are equal bit for bit."""
    train = corpus[:1500]
    whole = _build(corpus, pca, train, **kw)
    part = _build(corpus[:2000], pca, train, **kw)
    got = part.add(corpus[2000:])
    np.testing.assert_array_equal(got, np.arange(2000, N))
    _same_index(part, whole)
    assert part.stats()["n_rows"] == N
    q = corpus[::97]
    _same_results(part, whole, q, nprobe=6)
    _same_results(part, whole, q)  # the adaptive stop reads the updated bounds


def test_added_rows_are_found_and_reranked(corpus):
    ivf = IVFIndex.create(corpus[:2000], output_dim=OUT, nlist=24)
    new = corpus[2000:2300]
    rows = ivf.add(new)
    ids, _ = ivf.search(new, k=1, nprobe=24, rerank=10)
    np.testing.assert_array_equal(ids[:, 0], rows)  # each new row finds itself
    assert ivf._originals.shape == (2300, DIM)


def test_add_keeps_deletions_on_the_rows_they_were_made_on(corpus, pca):
    train = corpus[:1500]
    ivf = _build(corpus[:2000], pca, train)
    gone = np.arange(0, 2000, 3)
    ivf.delete(gone)
    rows = ivf.add(corpus[2000:])
    assert ivf.n_live == N - len(gone)
    ids, _ = ivf.search(corpus[::41], k=20, nprobe=24)
    assert not np.isin(ids, gone).any()
    assert np.isin(rows, ids).any()  # and the new rows are searchable
    assert ivf.delete(rows[:5]) == 5  # a new row can be deleted
    ids, _ = ivf.search(corpus[2000:2005], k=5, nprobe=24)
    assert not np.isin(ids, rows[:5]).any()
    only, _ = ivf.search(corpus[:3], k=4, nprobe=24, filter=rows[10:14])
    assert set(only.ravel().tolist()) == set(rows[10:14].tolist())


def test_add_refuses_what_it_cannot_index(corpus, pca):
    ivf = _build(corpus[:1000], pca, corpus[:800])
    before = ivf.stats()["n_rows"]
    assert len(ivf.add(np.empty((0, DIM), dtype=np.float32))) == 0
    with pytest.raises(ValueError, match="embeddings must be"):
        ivf.add(np.zeros((3, DIM + 1), dtype=np.float32))
    with pytest.raises(ValueError, match="embeddings must be"):
        ivf.add(np.zeros(DIM, dtype=np.float32))
    bad = corpus[:2].copy()
    bad[1, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ivf.add(bad)
    assert ivf.stats()["n_rows"] == before  # a refused call changed nothing


# --------------------------------------------------------------------------- #
# save / open                                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kw",
    [
        {"bits": 4},
        {"bits": 3, "residual": False},
        {"bit_schedule": [(8, 4), (24, 3)]},
    ],
    ids=["residual", "plain-3bit", "segmented"],
)
def test_save_open_round_trip(tmp_path, corpus, kw):
    ivf = IVFIndex.create(corpus, output_dim=OUT, nlist=24, **kw)
    ivf.delete(np.arange(0, N, 7))
    ivf.add(_corpus(200, seed=5))
    path = tmp_path / "index.ivf"
    ivf.save(path)
    assert path.exists() and not list(tmp_path.glob("*.tmp"))
    back = IVFIndex.open(path)
    _same_index(ivf, back)
    np.testing.assert_array_equal(ivf._dead, back._dead)
    assert back.stats() == ivf.stats()
    q = corpus[::53]
    _same_results(ivf, back, q, nprobe=5)
    _same_results(ivf, back, q)
    _same_results(ivf, back, q, nprobe=24, rerank=5)
    # the reopened index is a working index: it takes rows and saves again
    more = _corpus(50, seed=6)
    np.testing.assert_array_equal(back.add(more), ivf.add(more))
    back.save(path)
    _same_results(ivf, IVFIndex.open(path), q, nprobe=5)


def test_save_without_originals(tmp_path, corpus):
    ivf = IVFIndex.create(corpus[:1000], output_dim=OUT, nlist=16)
    path = tmp_path / "small.ivf"
    ivf.save(path, originals=False)
    back = IVFIndex.open(path)
    assert back._originals is None
    _same_results(ivf, back, corpus[:20], nprobe=4)


def test_save_needs_the_build_recipe(tmp_path, corpus, pca):
    built = _build(corpus[:1000], pca, corpus[:800])
    bare = IVFIndex(
        built._adc,
        built._c,
        built._members,
        built._offsets,
        built._radius,
        built._vr,
        built._ang_radius,
        None,
        True,
    )
    with pytest.raises(ValueError, match="does not know the quantizer"):
        bare.save(tmp_path / "x.ivf")
    assert not list(tmp_path.iterdir())


def _rewrite(src, dst, change):
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    change(arrays)
    np.savez(dst, **arrays)
    return str(dst) + ".npz"


def _set_meta(**kv):
    def change(a):
        meta = json.loads(a["meta"].tobytes().decode())
        meta.update(kv)
        a["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)

    return change


def _set(name, fn):
    def change(a):
        a[name] = fn(a[name].copy())

    return change


def _drop(name):
    return lambda a: a.pop(name)


def _swap_members(m):
    m[0] = m[1]
    return m


def _big_code(c):
    c[5, 2] = 200
    return c


def _nan(x):
    x[3] = np.nan
    return x


def _object_array(a):
    a["radius"] = np.array([{"a": 1}], dtype=object)


CASES = [
    ("format", _set_meta(format="something-else"), "does not name"),
    ("version", _set_meta(version=IVF_FILE_VERSION + 1), "this build reads"),
    ("bits", _set_meta(bits=99), "cannot be rebuilt"),
    ("no-seed", lambda a: _set_meta(seed=None)(a), "cannot be rebuilt"),
    ("missing", _drop("vrnorm"), "has no 'vrnorm'"),
    ("dtype", _set("members", lambda m: m.astype(np.int32)), "'members' is int32"),
    ("members", _set("members", _swap_members), "exactly once"),
    ("members-range", _set("members", lambda m: m + 1), "exactly once"),
    ("offsets", _set("offsets", lambda o: o[::-1].copy()), "cell boundaries"),
    ("offsets-end", _set("offsets", lambda o: o[:-1]), "cell boundaries"),
    ("codes-range", _set("codes", _big_code), "outside the quantizer's range"),
    ("codes-rows", _set("codes", lambda c: c[:-1]), "codes"),
    ("cnorm-rows", _set("cnorm", lambda c: c[:-1]), "one entry per row"),
    ("nan", _set("vrnorm", _nan), "NaN or infinity"),
    ("radius", _set("radius", lambda r: r[:-1]), "one entry per cell"),
    ("dead", _set("dead", lambda d: d[:-1]), "deletion mask"),
    ("originals", _set("originals", lambda o: o[:, :-1]), "original rows"),
    ("header", _set("meta", lambda m: m[:10]), "not JSON"),
]


@pytest.fixture(scope="module")
def saved(tmp_path_factory, corpus):
    ivf = IVFIndex.create(corpus[:1200], output_dim=OUT, nlist=16)
    ivf.delete([1, 2, 3])
    path = tmp_path_factory.mktemp("ivf") / "good.ivf"
    ivf.save(path)
    return path


@pytest.mark.parametrize(
    "change,match", [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_open_refuses_a_file_that_does_not_fit(tmp_path, saved, change, match):
    bad = _rewrite(saved, tmp_path / "bad", change)
    with pytest.raises(ValueError, match="not a valid IVF index file") as e:
        IVFIndex.open(bad)
    assert match in str(e.value)


def test_open_never_unpickles(tmp_path, saved):
    bad = _rewrite(saved, tmp_path / "pickled", _object_array)
    with pytest.raises(ValueError, match="not a valid IVF index file"):
        IVFIndex.open(bad)


@pytest.mark.parametrize("content", [b"", b"not an index", b"PK\x03\x04 torn"])
def test_open_refuses_a_foreign_or_torn_file(tmp_path, content):
    p = tmp_path / "junk.ivf"
    p.write_bytes(content)
    with pytest.raises(ValueError, match="not a valid IVF index file"):
        IVFIndex.open(p)


def test_open_refuses_a_truncated_file(tmp_path, saved):
    data = saved.read_bytes()
    p = tmp_path / "cut.ivf"
    p.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="not a valid IVF index file"):
        IVFIndex.open(p)


def test_open_refuses_a_single_array_file(tmp_path):
    p = tmp_path / "one.npy"
    np.save(p, np.arange(4))
    with pytest.raises(ValueError, match="not an archive"):
        IVFIndex.open(p)


# --------------------------------------------------------------------------- #
# ShardedIndex.add                                                            #
# --------------------------------------------------------------------------- #
def _sharded(tmp_path, name, x, **kw):
    from turboquant_pro import ShardedIndex

    blocks = (x[s : s + 1000] for s in range(0, len(x), 1000))
    return ShardedIndex.create_streaming(
        blocks, str(tmp_path / name), output_dim=OUT, bits=4, **kw
    )


def test_sharded_add_is_the_index_built_with_that_block(tmp_path, corpus):
    """Rows added as a shard give the index that a build over the same blocks
    gives: same ids, same scores, flat and IVF."""
    import os

    from turboquant_pro import ShardedIndex

    whole = _sharded(tmp_path, "whole", corpus)
    part = _sharded(tmp_path, "part", corpus[:2000])
    part.build_ivf(nlist=16)
    cent = np.load(os.path.join(part._dir, "coarse_centroids.npy"))
    whole.build_ivf(centroids=cent)

    ids = part.add(corpus[2000:])
    np.testing.assert_array_equal(ids, np.arange(2000, N))
    assert part.n_rows == N and part.n_shards == 3
    q = corpus[::61]
    for kw in ({}, {"nprobe": 4}, {"nprobe": 16}, {"rerank": 4}):
        a, sa = part.search(q, k=10, **kw)
        b, sb = whole.search(q, k=10, **kw)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(sa, sb)
    for name in ("coarse_radius.npy", "coarse_occupancy.npy"):
        np.testing.assert_array_equal(
            np.load(os.path.join(part._dir, name)),
            np.load(os.path.join(whole._dir, name)),
        )
    part.close()
    whole.close()

    # the manifest on disk names the shard: a fresh open sees the rows
    again = ShardedIndex.open(os.path.join(str(tmp_path / "part"), "manifest.json"))
    assert again.n_rows == N
    got, _ = again.search(corpus[2500:2520], k=1, nprobe=16, rerank=10)
    np.testing.assert_array_equal(got[:, 0], np.arange(2500, 2520))
    only, _ = again.search(corpus[:3], k=3, filter=[2100, 2200, 5])
    assert all(sorted(r.tolist()) == [5, 2100, 2200] for r in only)
    again.close()


def test_sharded_add_twice_and_hierarchical_ivf(tmp_path, corpus):
    sh = _sharded(tmp_path, "h", corpus[:2000])
    sh.build_ivf(hierarchical=True, top_nlist=4, sub_nlist=4)
    a = sh.add(corpus[2000:2400])
    b = sh.add(corpus[2400:])
    np.testing.assert_array_equal(np.concatenate([a, b]), np.arange(2000, N))
    assert sh.n_shards == 4 and sh.stats()["n_rows"] == N
    got, _ = sh.search(corpus[2000:2040], k=1, nprobe=16, rerank=10)
    np.testing.assert_array_equal(got[:, 0], np.arange(2000, 2040))
    got, _ = sh.search(corpus[2900:2940], k=1, nprobe=16, rerank=10)
    np.testing.assert_array_equal(got[:, 0], np.arange(2900, 2940))
    sh.close()


def test_sharded_add_refuses_what_it_cannot_index(tmp_path, corpus):
    import json as _json
    import os

    from turboquant_pro import ShardedIndex

    sh = _sharded(tmp_path, "r", corpus[:2000])
    files = sorted(os.listdir(sh._dir))
    assert len(sh.add(np.empty((0, DIM), dtype=np.float32))) == 0
    with pytest.raises(ValueError, match="embeddings must be"):
        sh.add(np.zeros((2, DIM - 1), dtype=np.float32))
    bad = corpus[:2].copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        sh.add(bad)
    assert sorted(os.listdir(sh._dir)) == files and sh.n_rows == 2000

    # one server's subset of a distributed index
    with open(sh._manifest_path, encoding="utf-8") as f:
        manifest = _json.load(f)
    manifest["shards"] = manifest["shards"][1:]
    manifest["occ_rows"] = [1]
    sub_path = os.path.join(sh._dir, "manifest_part.json")
    with open(sub_path, "w", encoding="utf-8") as f:
        _json.dump(manifest, f)
    sub = ShardedIndex.open(sub_path)
    with pytest.raises(ValueError, match="subset of a distributed index"):
        sub.add(corpus[:5])
    sub.close()

    # a second handle that did not see the first one's add
    other = ShardedIndex.open(sh._manifest_path)
    sh.add(corpus[2000:2100])
    with pytest.raises(ValueError, match="changed on disk"):
        other.add(corpus[2100:2200])
    other.close()
    sh.close()
