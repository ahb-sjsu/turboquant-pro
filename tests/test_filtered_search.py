"""Filtered search and deletes handled inside the scan (issue #380).

A search may be restricted to a set of rows, and deleted rows are left out by
the scan itself. These tests check three things on every scan path (compiled
kernel, numpy reference, bounded-memory blocks, memory-mapped):

* a filtered search returns exactly the best rows among those allowed, in the
  order the same scorer gives them unfiltered;
* it returns ``k`` rows whenever ``k`` rows qualify, however narrow the filter;
* the candidate list does not grow with the number of deleted rows.
"""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro import ADCIndex, PCAMatryoshka, TQEIndex, _adc

kernel = _adc.load()
needs_kernel = pytest.mark.skipif(kernel is None, reason="ADC kernel not compiled")

N, DIM, OUT = 1500, 64, 32


def _corpus(n=N, dim=DIM, seed=0):
    rng = np.random.default_rng(seed)
    rank = dim // 2
    basis = rng.standard_normal((rank, dim))
    coeffs = rng.standard_normal((n, rank)) * np.linspace(1.0, 0.3, rank)
    return (coeffs @ basis + 0.05 * rng.standard_normal((n, dim))).astype(np.float32)


@pytest.fixture(scope="module")
def corpus():
    return _corpus()


@pytest.fixture(scope="module")
def index(corpus):
    # External ids differ from row positions, so a test that confused the two
    # would fail.
    return TQEIndex.create(
        corpus, output_dim=OUT, bits=4, ids=np.arange(N, dtype=np.int64) * 3 + 7
    )


def _allowed_ids(index, every=5):
    return np.asarray(index._ids)[::every].copy()


def _filtered_reference(index, q, k, allowed, **kw):
    """The unfiltered ranking of every row by the same scorer, cut down to the
    allowed ids afterwards: what a filtered search has to return."""
    ids, sc = index.search(q, k=index.n_rows, **kw)
    allowed = set(int(a) for a in allowed)
    out = np.full((len(q), k), -1, dtype=np.int64)
    for r in range(len(q)):
        keep = [int(i) for i in ids[r] if int(i) in allowed][:k]
        out[r, : len(keep)] = keep
    return out


@pytest.mark.parametrize(
    "kw",
    [{"mode": "exact"}, {"mode": "fast"}, {"block": 4096}],
    ids=["exact", "fast", "blocked"],
)
def test_filter_by_ids_is_the_unfiltered_ranking_restricted(index, corpus, kw):
    q = corpus[:25]
    allowed = _allowed_ids(index)
    got, sc = index.search(q, k=10, filter=allowed, **kw)
    assert set(got.ravel().tolist()) <= set(allowed.tolist())
    assert (got >= 0).all() and np.isfinite(sc).all()
    np.testing.assert_array_equal(got, _filtered_reference(index, q, 10, allowed, **kw))


def test_boolean_mask_filter_matches_id_filter(index, corpus):
    q = corpus[:10]
    allowed = _allowed_ids(index, every=7)
    mask = np.isin(np.asarray(index._ids), allowed)
    a, sa = index.search(q, k=8, filter=allowed, mode="exact")
    b, sb = index.search(q, k=8, filter=mask, mode="exact")
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(sa, sb)


def test_filter_accepts_any_iterable_and_ignores_unknown_ids(index, corpus):
    q = corpus[:5]
    allowed = _allowed_ids(index, every=50)
    with_unknown = list(allowed.tolist()) + [10**12, 2]  # 2 is not of the form 3n + 7
    a, _ = index.search(q, k=5, filter=allowed, mode="exact")
    b, _ = index.search(q, k=5, filter=with_unknown, mode="exact")
    c, _ = index.search(q, k=5, filter=set(allowed.tolist()), mode="exact")
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


@pytest.mark.parametrize("kw", [{"mode": "exact"}, {"mode": "fast"}, {"block": 4096}])
def test_narrow_filter_pads_missing_slots(index, corpus, kw):
    allowed = np.asarray(index._ids)[[3, 400, 901]]
    got, sc = index.search(corpus[:6], k=10, filter=allowed, **kw)
    for r in range(len(got)):
        assert sorted(got[r, :3].tolist()) == sorted(allowed.tolist())
        assert (got[r, 3:] == -1).all() and np.isnan(sc[r, 3:]).all()
        assert np.isfinite(sc[r, :3]).all()


def test_empty_filter_returns_no_rows(index, corpus):
    got, sc = index.search(corpus[:3], k=4, filter=[])
    assert (got == -1).all() and np.isnan(sc).all()


def test_filter_with_rerank_stays_inside_the_filter(index, corpus):
    q = corpus[:20]
    allowed = _allowed_ids(index, every=4)
    got, sc = index.search(q, k=10, rerank=5, filter=allowed)
    assert set(got.ravel().tolist()) <= set(allowed.tolist())
    assert (got >= 0).all()
    # The rerank is exact against stored originals, so the first hit of a row
    # that is itself allowed is that row.
    ids = np.asarray(index._ids)
    for r in range(len(q)):
        if ids[r] in allowed:
            assert got[r, 0] == ids[r]


def test_filter_and_delete_combine(corpus):
    idx = TQEIndex.create(corpus, output_dim=OUT, bits=4)
    allowed = np.arange(0, N, 2)
    dead = np.arange(0, N, 6)  # every third allowed row
    idx.delete(dead)
    got, _ = idx.search(corpus[:15], k=10, filter=allowed)
    got = set(got.ravel().tolist())
    assert got <= set(allowed.tolist()) and not (got & set(dead.tolist()))


def test_memory_mapped_filter_matches_ram(tmp_path, corpus):
    idx = TQEIndex.create(
        corpus, output_dim=OUT, bits=4, ids=np.arange(N, dtype=np.int64) + 100
    )
    idx.delete(np.arange(100, 400))
    p = str(tmp_path / "f.tqe")
    idx.save(p)
    ram, mm = TQEIndex.open(p), TQEIndex.open(p, mmap=True)
    allowed = np.arange(100, 100 + N, 3)
    a, sa = ram.search(corpus[:12], k=10, filter=allowed, mode="exact")
    b, sb = mm.search(corpus[:12], k=10, filter=allowed, mode="exact")
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(sa, sb, rtol=0, atol=0)
    assert a.min() >= 400  # nothing deleted comes back


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(N - 1, dtype=bool),  # a mask of the wrong length
        np.array([1.5, 2.0]),  # ids must be integers
        np.zeros((2, 2), dtype=np.int64),  # ids must be one-dimensional
        "abc",
    ],
)
def test_bad_filters_are_refused(index, corpus, bad):
    with pytest.raises(ValueError):
        index.search(corpus[:2], k=3, filter=bad)


@pytest.mark.parametrize("kw", [{"mode": "exact"}, {"mode": "fast"}, {"block": 4096}])
def test_candidate_list_does_not_grow_with_deletions(corpus, kw):
    """With 1,000 of 1,500 rows deleted, a k=10 search asks the scan for 10
    candidates, not 1,010, and still returns 10 live rows."""
    idx = TQEIndex.create(corpus, output_dim=OUT, bits=4)
    idx.delete(np.arange(1000))
    asked = []
    real_adc, real_blocked = idx._adc.search, idx._candidate_search

    def adc_search(q, k=10, **kwargs):
        asked.append(k)
        return real_adc(q, k=k, **kwargs)

    def blocked_search(q, kk, block, skip=None):
        asked.append(kk)
        return real_blocked(q, kk, block, skip)

    idx._adc.search = adc_search
    idx._candidate_search = blocked_search
    got, sc = idx.search(corpus[1000:1010], k=10, **kw)
    assert asked == [10]
    assert (got >= 1000).all() and np.isfinite(sc).all()
    got, _ = idx.search(corpus[1000:1010], k=10, rerank=4, **kw)
    assert asked == [10, 40]
    assert (got >= 1000).all()


# --------------------------------------------------------------------------- #
# ADCIndex: the mask itself                                                   #
# --------------------------------------------------------------------------- #


def _adc_index(corpus, bits=4):
    pca = PCAMatryoshka(input_dim=DIM, output_dim=OUT)
    pca.fit(corpus)
    ix = ADCIndex(pca.with_quantizer(bits=bits, seed=0))
    ix.add(corpus)
    return ix


def _restricted(idx_full, skip, k):
    out = np.full((len(idx_full), k), -1, dtype=np.int64)
    for r, row in enumerate(idx_full):
        keep = [int(i) for i in row if i >= 0 and not skip[int(i)]][:k]
        out[r, : len(keep)] = keep
    return out


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_adc_skip_is_the_unfiltered_ranking_restricted(corpus, mode):
    ix = _adc_index(corpus)
    rng = np.random.default_rng(3)
    skip = rng.random(N) < 0.7
    q = corpus[:20]
    full, _ = ix.search(q, k=N, mode=mode)
    got, sc = ix.search(q, k=12, mode=mode, skip=skip)
    np.testing.assert_array_equal(got, _restricted(full, skip, 12))
    assert np.isfinite(sc).all()
    # uint8 is the same mask
    got8, _ = ix.search(q, k=12, mode=mode, skip=skip.astype(np.uint8))
    np.testing.assert_array_equal(got, got8)


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_adc_skip_everything_returns_padding(corpus, mode):
    ix = _adc_index(corpus)
    got, sc = ix.search(corpus[:3], k=5, mode=mode, skip=np.ones(N, dtype=bool))
    assert (got == -1).all() and np.isnan(sc).all()


def test_adc_skip_is_checked(corpus):
    ix = _adc_index(corpus)
    with pytest.raises(ValueError, match="one entry per indexed row"):
        ix.search(corpus[:2], k=3, skip=np.zeros(N + 1, dtype=bool))
    with pytest.raises(ValueError, match="boolean or uint8"):
        ix.search(corpus[:2], k=3, skip=np.zeros(N, dtype=np.int64))


def test_adc_skip_with_rerank(corpus):
    ix = _adc_index(corpus)
    skip = np.zeros(N, dtype=bool)
    skip[:30] = True  # the queries' own rows
    got, sc = ix.search(
        corpus[:30], k=5, rerank=4, originals=corpus, skip=skip, return_scores=True
    )
    assert (got >= 30).all() and np.isfinite(sc).all()


@needs_kernel
def test_kernel_and_numpy_agree_on_which_rows_are_left_out(corpus):
    ix = _adc_index(corpus)
    assert ix.uses_kernel
    skip = np.zeros(N, dtype=bool)
    skip[::2] = True
    q = corpus[:40]
    fast, _ = ix.search(q, k=20, mode="fast", skip=skip)
    assert ix.last_scorer["first_stage"]["scorer"] != "exact-float"
    exact, _ = ix.search(q, k=20, mode="exact", skip=skip)
    assert not skip[fast.ravel()].any() and not skip[exact.ravel()].any()
    overlap = np.mean([len(set(a) & set(b)) / 20 for a, b in zip(fast, exact)])
    assert overlap > 0.9


@needs_kernel
def test_pruned_scan_is_not_used_with_a_mask(corpus):
    ix = _adc_index(corpus)
    skip = np.zeros(N, dtype=bool)
    skip[: N // 2] = True
    got, _ = ix.search(corpus[:10], k=10, prune=(0.25, 3.0), skip=skip)
    assert (got >= N // 2).all()
    assert "pruned" not in ix.last_scorer["first_stage"]


@needs_kernel
def test_kernel_refuses_a_short_mask(corpus):
    ix = _adc_index(corpus)
    q_rot, qbias = ix._query_terms(corpus[:2])
    nc = len(ix._chunks)
    probes = np.broadcast_to(np.arange(nc, dtype=np.int32), (2, nc))
    biases = np.broadcast_to(qbias[:, None], (2, nc))
    with pytest.raises(ValueError, match="skip"):
        ix.search_chunks(q_rot, probes, biases, 5, skip=np.zeros(N - 1, dtype=np.uint8))


# --------------------------------------------------------------------------- #
# IVFIndex: filter and delete                                                 #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def ivf_corpus():
    return _corpus(4000, seed=5)


def _ivf(ivf_corpus):
    from turboquant_pro import IVFIndex

    return IVFIndex.create(ivf_corpus, output_dim=OUT, bits=4)


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_ivf_filter_is_the_unfiltered_ranking_restricted(ivf_corpus, mode):
    ivf = _ivf(ivf_corpus)
    n, nlist = len(ivf_corpus), ivf.stats()["nlist"]
    q = ivf_corpus[:25]
    allowed = np.zeros(n, dtype=bool)
    allowed[::4] = True
    full, _ = ivf.search(q, k=n, nprobe=nlist, mode=mode)
    got, sc = ivf.search(q, k=10, nprobe=nlist, mode=mode, filter=allowed)
    np.testing.assert_array_equal(got, _restricted(full, ~allowed, 10))
    assert np.isfinite(sc).all()
    by_ids, _ = ivf.search(
        q, k=10, nprobe=nlist, mode=mode, filter=np.flatnonzero(allowed)
    )
    np.testing.assert_array_equal(got, by_ids)


def test_ivf_adaptive_stop_fills_k_under_a_narrow_filter(ivf_corpus):
    ivf = _ivf(ivf_corpus)
    n, nlist = len(ivf_corpus), ivf.stats()["nlist"]
    q = ivf_corpus[:25]
    allowed = np.arange(0, n, 40)  # 100 rows of 4,000
    ref, _ = ivf.search(q, k=10, nprobe=nlist, mode="exact", filter=allowed)
    got, sc = ivf.search(
        q, k=10, nprobe=None, bound="admissible", mode="exact", filter=allowed
    )
    assert (got >= 0).all() and set(got.ravel().tolist()) <= set(allowed.tolist())
    overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, ref)])
    assert overlap > 0.99
    # Under the weighted bound the stop compares each cell's bound with the
    # k-th best allowed row, which a filter can only lower: the filtered search
    # probes at least as many cells as the unfiltered one, and still fills k.
    w = {"nprobe": None, "bound": "weighted", "radius_scale": 0.5, "mode": "exact"}
    wgot, _, filtered = ivf.search(q, k=10, filter=allowed, return_stats=True, **w)
    _, _, plain = ivf.search(q, k=10, return_stats=True, **w)
    assert (wgot >= 0).all() and set(wgot.ravel().tolist()) <= set(allowed.tolist())
    for f, p in zip(filtered, plain):
        assert f.cells_probed >= p.cells_probed
    assert sum(f.cells_probed for f in filtered) > sum(p.cells_probed for p in plain)


def test_ivf_delete_removes_rows_from_every_search(ivf_corpus):
    ivf = _ivf(ivf_corpus)
    n, nlist = len(ivf_corpus), ivf.stats()["nlist"]
    q = ivf_corpus[:30]
    before, _ = ivf.search(q, k=5, nprobe=nlist)
    victims = np.unique(before.ravel())
    assert ivf.delete(victims) == len(victims)
    assert ivf.delete(victims) == 0  # already gone
    assert ivf.delete([-1, n, n + 5]) == 0  # outside the index
    assert ivf.n_live == n - len(victims) == ivf.stats()["n_live"]
    for kw in ({"nprobe": nlist}, {"nprobe": 4}, {"nprobe": None}):
        for mode in ("exact", "fast"):
            got, _ = ivf.search(q, k=10, mode=mode, **kw)
            assert not (set(got.ravel().tolist()) & set(victims.tolist()))
    # with rerank against the originals too
    got, _ = ivf.search(q, k=5, nprobe=nlist, rerank=4)
    assert not (set(got.ravel().tolist()) & set(victims.tolist()))
    assert (got >= 0).all()


def test_ivf_filter_and_delete_combine(ivf_corpus):
    ivf = _ivf(ivf_corpus)
    n, nlist = len(ivf_corpus), ivf.stats()["nlist"]
    allowed = np.arange(0, n, 2)
    dead = np.arange(0, n, 6)
    ivf.delete(dead)
    got, _ = ivf.search(ivf_corpus[:20], k=10, nprobe=nlist, filter=allowed)
    got = set(got.ravel().tolist())
    assert got <= set(allowed.tolist()) and not (got & set(dead.tolist()))


def test_ivf_bad_filter_and_delete_arguments_are_refused(ivf_corpus):
    ivf = _ivf(ivf_corpus)
    with pytest.raises(ValueError):
        ivf.search(ivf_corpus[:2], k=3, nprobe=2, filter=np.zeros(7, dtype=bool))
    with pytest.raises(ValueError):
        ivf.search(ivf_corpus[:2], k=3, nprobe=2, filter=[0.5, 1.5])
    with pytest.raises(ValueError):
        ivf.delete([0.5])


# --------------------------------------------------------------------------- #
# ShardedIndex: filter in the flat and the IVF fan-out                        #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def sharded(tmp_path_factory, ivf_corpus):
    from turboquant_pro import ShardedIndex

    d = str(tmp_path_factory.mktemp("sh") / "s")
    sh = ShardedIndex.create(ivf_corpus, d, shard_size=700, output_dim=OUT, bits=4)
    sh.build_ivf(nlist=32)
    yield sh
    sh.close()


@pytest.mark.parametrize("kw", [{}, {"nprobe": 32}], ids=["flat", "ivf-all-cells"])
def test_sharded_filter_is_the_unfiltered_ranking_restricted(sharded, ivf_corpus, kw):
    n = len(ivf_corpus)
    q = ivf_corpus[:20]
    allowed = np.arange(0, n, 5)
    skip = np.ones(n, dtype=bool)
    skip[allowed] = False
    full, _ = sharded.search(q, k=n, mode="exact", **kw)
    got, sc = sharded.search(q, k=10, mode="exact", filter=allowed, **kw)
    np.testing.assert_array_equal(got, _restricted(full, skip, 10))
    assert np.isfinite(sc).all()


@pytest.mark.parametrize("kw", [{}, {"nprobe": 32}, {"nprobe": 4}])
def test_sharded_filter_never_returns_other_rows(sharded, ivf_corpus, kw):
    allowed = [3, 800, 1500, 2222, 3999, 10**9]  # one per shard or so, one unknown
    got, sc = sharded.search(ivf_corpus[:10], k=10, filter=allowed, **kw)
    seen = set(got.ravel().tolist()) - {-1}
    assert seen <= set(allowed[:-1])
    assert np.isnan(sc[got < 0]).all()
    if kw.get("nprobe") != 4:  # every cell or every row scanned: all five come back
        assert all(sorted(r[r >= 0].tolist()) == allowed[:-1] for r in got)


def test_sharded_filter_with_workers_matches_serial(sharded, ivf_corpus):
    allowed = np.arange(0, len(ivf_corpus), 3)
    a, sa = sharded.search(ivf_corpus[:15], k=10, nprobe=8, filter=allowed)
    b, sb = sharded.search(ivf_corpus[:15], k=10, nprobe=8, filter=allowed, workers=3)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(sa, sb)


def test_sharded_refuses_a_boolean_mask(sharded, ivf_corpus):
    with pytest.raises(ValueError, match="not a boolean mask"):
        sharded.search(ivf_corpus[:2], k=3, filter=np.ones(len(ivf_corpus), dtype=bool))
