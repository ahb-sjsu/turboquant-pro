"""Production index lifecycle: ingest -> search -> update -> compact -> migrate
-> certify -> drift, plus persistence round-trips.

Pure-numpy; runs in CI. Acceptance is rank fidelity (recall / the certificate),
never reconstruction cosine.
"""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro import TQEIndex
from turboquant_pro.index import CURRENT_VERSION


def _corpus(n=1500, dim=64, seed=0):
    """Moderate-rank embeddings with a decaying spectrum — a stand-in corpus."""
    rng = np.random.default_rng(seed)
    rank = dim // 2
    basis = rng.standard_normal((rank, dim))
    scale = np.linspace(1.0, 0.3, rank)
    coeffs = rng.standard_normal((n, rank)) * scale
    return (coeffs @ basis + 0.05 * rng.standard_normal((n, dim))).astype(np.float32)


def _exact_topk(queries, base, k):
    bn = base / (np.linalg.norm(base, axis=1, keepdims=True) + 1e-30)
    qn = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-30)
    return np.argsort(-(qn @ bn.T), axis=1)[:, :k]


def _recall(idx, corpus, queries, k=10, rerank=0):
    gt = _exact_topk(queries, corpus, k)  # ids == positions for a fresh index
    got, _ = idx.search(queries, k=k, rerank=rerank)
    return float(np.mean([len(set(a) & set(g)) / k for a, g in zip(got, gt)]))


# --------------------------------------------------------------------------- #
# Persistence round-trip                                                      #
# --------------------------------------------------------------------------- #


def test_create_save_open_roundtrip(tmp_path):
    corpus = _corpus()
    idx = TQEIndex.create(corpus, output_dim=32, bits=4, seed=1)
    p = tmp_path / "a.tqe"
    idx.save(str(p))
    re = TQEIndex.open(str(p))
    assert re.stats()["n_rows"] == len(corpus)
    assert re.stats()["format_version"] == CURRENT_VERSION
    q = corpus[:50]
    a, _ = idx.search(q, k=10)
    b, _ = re.search(q, k=10)
    np.testing.assert_array_equal(a, b)  # reopened index searches identically


def test_search_recall_is_reasonable(tmp_path):
    corpus = _corpus()
    idx = TQEIndex.create(corpus, output_dim=64, bits=4, seed=1)
    q = corpus[:100]
    assert _recall(idx, corpus, q, k=10) > 0.5
    # Exact rerank (stored originals) recovers near-perfect recall.
    assert _recall(idx, corpus, q, k=10, rerank=10) > 0.95


# --------------------------------------------------------------------------- #
# Append                                                                       #
# --------------------------------------------------------------------------- #


def test_add_appends_and_assigns_ids(tmp_path):
    a, b = _corpus(1000), _corpus(500, seed=9)
    idx = TQEIndex.create(a, output_dim=32, bits=4)
    new_ids = idx.add(b)
    assert idx.n_rows == 1500
    assert list(new_ids) == list(range(1000, 1500))
    # a vector from the appended batch is findable by its own content
    got, _ = idx.search(b[:5], k=5)
    assert all(any(i >= 1000 for i in row) for row in got)


# --------------------------------------------------------------------------- #
# Delete + compact                                                             #
# --------------------------------------------------------------------------- #


def test_delete_tombstones_excluded_from_search(tmp_path):
    corpus = _corpus(800)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4)
    # delete the true nearest neighbours of a query, then confirm they vanish
    q = corpus[:20]
    gt = _exact_topk(q, corpus, 5)
    victims = np.unique(gt.ravel())
    idx.delete(victims)
    assert idx.n_live == 800 - len(victims)
    got, _ = idx.search(q, k=10)
    assert not (set(victims.tolist()) & set(got.ravel().tolist()))


def test_compact_reclaims_and_preserves_live(tmp_path):
    corpus = _corpus(800)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4)
    victims = np.arange(700, 750)
    idx.delete(victims)
    reclaimed = idx.compact()
    assert reclaimed == 50
    assert idx.n_rows == 750 and idx.n_live == 750
    # External ids are preserved (not renumbered) through compaction, deleted ids
    # are gone, and each surviving query still finds itself (exact rerank).
    q_ids = np.arange(100, 150)
    got, _ = idx.search(corpus[q_ids], k=10, rerank=10)
    assert not (set(victims.tolist()) & set(got.ravel().tolist()))
    assert all(q_ids[i] in got[i] for i in range(len(q_ids)))


def test_compact_noop_without_tombstones(tmp_path):
    idx = TQEIndex.create(_corpus(300), output_dim=32, bits=4)
    assert idx.compact() == 0


# --------------------------------------------------------------------------- #
# Migrate                                                                      #
# --------------------------------------------------------------------------- #


def test_migrate_v1_to_v2(tmp_path):
    corpus = _corpus(400)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4)
    # Write a legacy v1 (implicit ids, no tombstone section).
    idx._format_version = 1
    p = tmp_path / "legacy.tqe"
    idx.save(str(p))
    v1 = TQEIndex.open(str(p))
    assert v1.stats()["format_version"] == 1
    v1.migrate(2)
    p2 = tmp_path / "upgraded.tqe"
    v1.save(str(p2))
    v2 = TQEIndex.open(str(p2))
    assert v2.stats()["format_version"] == 2
    # v2 unlocks delete/compact; ids are preserved through the upgrade
    assert v2.delete([0, 1, 2]) == 3
    assert v2.compact() == 3


def test_migrate_rejects_downgrade(tmp_path):
    idx = TQEIndex.create(_corpus(200), output_dim=16, bits=4)
    with pytest.raises(ValueError):
        idx.migrate(1)


# --------------------------------------------------------------------------- #
# Certify                                                                      #
# --------------------------------------------------------------------------- #


def test_certify_nonvacuous(tmp_path):
    corpus = _corpus(1000)
    idx = TQEIndex.create(corpus, output_dim=64, bits=4)
    cert = idx.certify(sample=300, n_anchors=128, seed=0)
    assert not cert.vacuous, cert.as_dict()
    assert cert.tau_floor > 0.0


def test_certify_requires_originals(tmp_path):
    idx = TQEIndex.create(_corpus(300), output_dim=32, bits=4, keep_originals=False)
    with pytest.raises(ValueError):
        idx.certify()


def test_no_originals_search_still_works(tmp_path):
    """Without stored originals, single-pass search works and rerank degrades
    to reconstruction (still runs, exact-rerank precision not guaranteed)."""
    corpus = _corpus(600)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4, keep_originals=False)
    got, _ = idx.search(corpus[:10], k=10)
    assert got.shape == (10, 10)
    got_rr, _ = idx.search(corpus[:10], k=10, rerank=5)  # reconstruction rerank
    assert got_rr.shape == (10, 10)


# --------------------------------------------------------------------------- #
# Drift                                                                        #
# --------------------------------------------------------------------------- #


def test_drift_flags_distribution_shift(tmp_path):
    # Same distribution = a held-out split of one generation (shared subspace).
    big = _corpus(3000, dim=64, seed=0)
    idx = TQEIndex.create(big[:2000], output_dim=32, bits=4)
    fresh = idx.drift(big[2000:])
    assert fresh.stale is False, fresh.reason
    # A full-rank isotropic batch the 32-d basis cannot capture: stale.
    rng = np.random.default_rng(7)
    shifted = (rng.standard_normal((1000, 64)) * 3.0 + 5.0).astype(np.float32)
    report = idx.drift(shifted)
    assert report.retained_var_new < report.retained_var_fit
    assert report.stale is True, report.reason


def test_drift_decides_on_recall_for_a_full_dimension_index():
    # Issue #354: with output_dim == input_dim retained variance is always 1.0,
    # so it cannot decide; the recall probe does.
    rng = np.random.default_rng(0)
    scale = np.linspace(3, 0.1, 64).astype(np.float32)
    x = rng.standard_normal((4000, 64)).astype(np.float32) * scale
    idx = TQEIndex.create(x, bits=3)
    q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    new = ((rng.standard_normal((2000, 64)) * scale[::-1]) @ q + 5.0).astype(np.float32)
    r = idx.drift(new)
    assert r.retained_var_new == pytest.approx(1.0, abs=1e-4)
    assert r.stale is True, r.reason
    assert r.recall_new < r.recall_fit
    same = rng.standard_normal((1500, 64)).astype(np.float32) * scale
    assert idx.drift(same).stale is False


def test_drift_without_originals_uses_the_stored_probe(tmp_path):
    big = _corpus(2600, dim=64, seed=1)
    idx = TQEIndex.create(big[:1600], output_dim=32, bits=4, keep_originals=False)
    p = str(tmp_path / "noorig.tqe")
    idx.save(p)
    back = TQEIndex.open(p)
    assert back._drift_probe == idx._drift_probe and back._drift_probe["se"] >= 0
    r = back.drift(big[1600:])
    assert r.probe["baseline"] == "build-time probe"
    assert r.stale is not True
    small = back.drift(big[1600:1700])  # fewer rows than the stored probe
    assert small.stale is None and "rows" in small.reason


def test_drift_is_undetermined_not_fresh_on_a_tiny_batch():
    idx = TQEIndex.create(_corpus(1500, dim=64), output_dim=32, bits=4)
    r = idx.drift(_corpus(20, dim=64, seed=9))
    assert r.stale is None and r.reason


# --------------------------------------------------------------------------- #
# Full lifecycle (the exit criterion)                                         #
# --------------------------------------------------------------------------- #


def test_full_lifecycle(tmp_path):
    """ingest -> search -> update -> compact -> migrate -> certify -> monitor."""
    corpus = _corpus(1200)
    p = tmp_path / "life.tqe"

    # ingest
    idx = TQEIndex.create(corpus, output_dim=48, bits=4, seed=3)
    idx.save(str(p))

    # search
    idx = TQEIndex.open(str(p))
    q = corpus[:60]
    assert _recall(idx, corpus, q, k=10, rerank=10) > 0.9

    # update: append + delete
    extra = _corpus(300, seed=5)
    idx.add(extra)
    assert idx.n_rows == 1500
    idx.delete(np.arange(0, 100))
    idx.save(str(p))

    # compact
    idx = TQEIndex.open(str(p))
    assert idx.compact() == 100
    idx.save(str(p))

    # certify
    idx = TQEIndex.open(str(p))
    cert = idx.certify(sample=300, n_anchors=128)
    assert not cert.vacuous

    # monitor: still healthy after the whole lifecycle
    assert idx.n_live == 1400
    assert idx.stats()["n_tombstoned"] == 0


# --------------------------------------------------------------------------- #
# Memmap + blocked search (bounded-memory, large-index path)                  #
# --------------------------------------------------------------------------- #


def test_mmap_search_matches_in_ram(tmp_path):
    corpus = _corpus(1500)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4, seed=1)
    p = tmp_path / "m.tqe"
    idx.save(str(p))
    ram = TQEIndex.open(str(p))
    mm = TQEIndex.open(str(p), mmap=True)
    # v3 packed codes present as a PackedCodes view; the backing store must
    # still be the memmap (nothing read into RAM at open).
    from turboquant_pro.packed_codes import PackedCodes

    codes = mm._adc._codes
    assert mm._mmap and isinstance(codes, (np.memmap, PackedCodes))
    if isinstance(codes, PackedCodes):
        assert isinstance(codes._packed, np.memmap)
    assert not ram._mmap
    q = corpus[:50]
    # Compare like with like: a memory-mapped search always scores in numpy, so
    # the RAM side is asked for the same scorer. With a compiled kernel built,
    # an unblocked in-RAM search is the *approximate* scorer and the two would
    # differ at the top-k boundary by the lookup table's resolution; that
    # contract is tested in tests/test_kernel_contract.py (issue #171).
    # Exact rerank is deterministic — memmap and in-RAM must agree exactly.
    a_ids, _ = ram.search(q, k=10, rerank=10, exact=True)
    b_ids, _ = mm.search(q, k=10, rerank=10)
    np.testing.assert_array_equal(a_ids, b_ids)
    # Single-pass top-k sets agree too (same ADC scores).
    a1, _ = ram.search(q, k=10, exact=True)
    b1, _ = mm.search(q, k=10)
    assert all(set(x) == set(y) for x, y in zip(a1, b1))


def test_blocked_search_matches_full(tmp_path):
    corpus = _corpus(1200)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4)
    q = corpus[:60]
    full, _ = idx.search(q, k=10, rerank=10)
    blocked, _ = idx.search(q, k=10, rerank=10, block=131)  # tiny block, many chunks
    np.testing.assert_array_equal(full, blocked)


def test_mmap_is_read_only(tmp_path):
    corpus = _corpus(400)
    idx = TQEIndex.create(corpus, output_dim=24, bits=4)
    p = tmp_path / "ro.tqe"
    idx.save(str(p))
    mm = TQEIndex.open(str(p), mmap=True)
    import pytest as _pytest

    for op in (
        lambda: mm.add(corpus[:10]),
        lambda: mm.delete([0]),
        lambda: mm.compact(),
        lambda: mm.migrate(2),
    ):
        with _pytest.raises(RuntimeError):
            op()


def test_mmap_certify_drift_and_delete_exclusion(tmp_path):
    corpus = _corpus(1000)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4)
    # tombstone some rows before saving, then reopen memory-mapped
    idx.delete(np.arange(0, 40))
    p = tmp_path / "c.tqe"
    idx.save(str(p))
    mm = TQEIndex.open(str(p), mmap=True)
    # tombstoned ids are still excluded from a memmap search
    got, _ = mm.search(corpus[:20], k=10)
    assert not (set(range(40)) & set(got.ravel().tolist()))
    # certify + drift work over memmapped arrays
    assert not mm.certify(sample=200, n_anchors=100).vacuous
    assert mm.drift(corpus[500:700]).stale is not True
    assert mm.n_live == 960 and mm.stats()["n_rows"] == 1000


# --------------------------------------------------------------------------- #
# Format v3: packed codes + elided arange ids                                 #
# --------------------------------------------------------------------------- #


def test_v3_packs_codes_and_elides_arange_ids(tmp_path):
    from turboquant_pro.index_file import read_container

    corpus = _corpus(2000)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4, keep_originals=False)
    p3 = tmp_path / "v3.tqe"
    idx.save(str(p3))
    version, sections = read_container(str(p3))
    assert version == 3
    import json

    meta = json.loads(sections["meta"].decode("utf-8"))
    # 4-bit codes ride 2/byte; arange ids + empty tombstones are elided.
    assert meta["codes_packed"] == {"slot_bits": 4, "dim": 32}
    assert meta["ids_arange_start"] == 0
    assert "ids" not in meta["arrays"] and "tombstones" not in meta["arrays"]
    assert meta["arrays"]["codes"]["shape"] == [2000, 16]
    # And it costs real bytes: v3 file strictly smaller than a pinned v2.
    idx2 = TQEIndex.create(corpus, output_dim=32, bits=4, keep_originals=False)
    idx2._format_version = 2
    p2 = tmp_path / "v2.tqe"
    idx2.save(str(p2))
    assert p3.stat().st_size < 0.6 * p2.stat().st_size


def test_v3_roundtrip_identical_ram_and_mmap(tmp_path):
    corpus = _corpus(800)
    idx = TQEIndex.create(corpus, output_dim=32, bits=3, keep_originals=False)
    p = tmp_path / "v3.tqe"
    idx.save(str(p))
    q = corpus[:40]
    # exact=True on every side: the mmap path has no choice but the numpy
    # scorer, so the others are held to the same one. What is being tested here
    # is that the packed mmap gathers the same codes, not that the compiled
    # kernel and numpy agree (they need not; tests/test_kernel_contract.py).
    a, asc = idx.search(q, k=10, exact=True)
    ram = TQEIndex.open(str(p))
    mm = TQEIndex.open(str(p), mmap=True)
    b, bsc = ram.search(q, k=10, exact=True)
    c, csc = mm.search(q, k=10, exact=True)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)  # packed mmap gathers score identically
    np.testing.assert_allclose(asc, csc, rtol=0, atol=0)


def test_v3_explicit_ids_and_tombstones_survive(tmp_path):
    corpus = _corpus(300)
    ids = np.arange(1000, 1300, dtype=np.int64)[::-1].copy()  # NOT an arange
    idx = TQEIndex.create(corpus, output_dim=16, bits=4, ids=ids)
    idx.delete([1299, 1250])
    p = tmp_path / "x.tqe"
    idx.save(str(p))
    re = TQEIndex.open(str(p))
    np.testing.assert_array_equal(re._ids, ids)
    assert re.n_live == 298
    got, _ = re.search(corpus[:10], k=5)
    assert not ({1299, 1250} & set(got.ravel().tolist()))


def test_v3_arange_with_offset_elides_and_restores(tmp_path):
    corpus = _corpus(200)
    ids = np.arange(5000, 5200, dtype=np.int64)  # shard-style global arange
    idx = TQEIndex.create(corpus, output_dim=16, bits=4, ids=ids)
    p = tmp_path / "o.tqe"
    idx.save(str(p))
    import json

    from turboquant_pro.index_file import read_container

    _, sections = read_container(str(p))
    meta = json.loads(sections["meta"].decode("utf-8"))
    assert meta["ids_arange_start"] == 5000
    re = TQEIndex.open(str(p))
    np.testing.assert_array_equal(re._ids, ids)


def test_migrate_v2_to_v3(tmp_path):
    corpus = _corpus(400)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4)
    idx._format_version = 2
    p2 = tmp_path / "v2.tqe"
    idx.save(str(p2))
    v2 = TQEIndex.open(str(p2))
    assert v2.stats()["format_version"] == 2
    v2.migrate(3)
    p3 = tmp_path / "v3.tqe"
    v2.save(str(p3))
    v3 = TQEIndex.open(str(p3))
    assert v3.stats()["format_version"] == 3
    a, _ = v2.search(corpus[:20], k=10)
    b, _ = v3.search(corpus[:20], k=10)
    np.testing.assert_array_equal(a, b)
    assert p3.stat().st_size < p2.stat().st_size


def test_v2_writer_pin_still_supported(tmp_path):
    # Format stability: a writer may pin v2 for old readers.
    corpus = _corpus(300)
    idx = TQEIndex.create(corpus, output_dim=16, bits=4)
    idx._format_version = 2
    p = tmp_path / "pin.tqe"
    idx.save(str(p))
    re = TQEIndex.open(str(p))
    assert re.stats()["format_version"] == 2
    a, _ = idx.search(corpus[:10], k=5)
    b, _ = re.search(corpus[:10], k=5)
    np.testing.assert_array_equal(a, b)


def test_v3_stats_reports_packed_bytes(tmp_path):
    idx = TQEIndex.create(_corpus(200), output_dim=32, bits=4)
    assert idx.stats()["code_bytes_per_vec"] == 16  # 32 dims, 2 codes/byte


# --------------------------------------------------------------------------- #
# L2 metric: the ADC score must BE the reconstruction distance                 #
# --------------------------------------------------------------------------- #


def test_l2_adc_score_equals_true_reconstruction_distance(tmp_path):
    """The strong test: under metric='l2' the ADC ranking must match ranking by
    the actual ||q - recon||^2 computed from the stored reconstructions, not
    merely correlate with it. Anything less means the scorer is approximating
    something it claims to compute exactly."""
    corpus = _corpus(600, dim=48)
    idx = TQEIndex.create(corpus, output_dim=24, bits=4, metric="l2", seed=3)
    q = corpus[:12] + 0.05 * np.random.default_rng(0).standard_normal((12, 48))
    q = q.astype(np.float32)

    recon = idx._reconstruct_all()
    true_sq = ((q[:, None, :] - recon[None, :, :]) ** 2).sum(-1)  # (nq, N)

    q_rot, qbias = idx._adc._query_terms(q)
    got = idx._adc._search_numpy(q_rot, qbias, kk=10)[0]
    want = np.argsort(true_sq, axis=1)[:, :10]
    np.testing.assert_array_equal(got, want)


def test_l2_beats_cosine_on_an_l2_task(tmp_path):
    """On a corpus with informative norms, an l2 index must recover the true L2
    neighbours better than a cosine index — otherwise the metric flag is
    cosmetic."""
    rng = np.random.default_rng(7)
    base = _corpus(1500, dim=48)
    base = (base * rng.uniform(0.2, 3.0, size=(len(base), 1))).astype(np.float32)
    q = base[:40] + 0.02 * rng.standard_normal((40, 48)).astype(np.float32)
    truth = np.argsort(((q[:, None, :] - base[None, :, :]) ** 2).sum(-1), 1)[:, :10]

    def recall(metric):
        ix = TQEIndex.create(base, output_dim=32, bits=4, metric=metric, seed=1)
        got, _ = ix.search(q, k=10)
        return float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, truth)]))

    assert recall("l2") > recall("cosine")


def test_l2_paths_agree_within_an_index(tmp_path):
    """Every scan path over the SAME index must produce the same l2 ranking —
    they share score_block precisely so they cannot drift apart.

    Note the comparison is deliberately within one index: a flat index fits its
    PCA basis on the whole corpus while a streamed/sharded one fits on its first
    block, so those two are different quantizations and are not required to
    agree. Comparing across them would test the fixture, not the scorer.
    """
    from turboquant_pro import ShardedIndex

    corpus = _corpus(3000, dim=48)
    q = corpus[:25]

    flat = TQEIndex.create(corpus, output_dim=24, bits=4, metric="l2", seed=5)
    a, _ = flat.search(q, k=10)
    b, _ = flat.search(q, k=10, block=512)  # blocked / memmap-style path
    np.testing.assert_array_equal(a, b)

    d = tmp_path / "sh"
    sh = ShardedIndex.create(
        corpus, str(d), shard_size=1000, output_dim=24, bits=4, metric="l2", seed=5
    )
    full, _ = sh.search(q, k=10)  # exhaustive fan-out
    sh.build_ivf(nlist=32)
    probed, _ = sh.search(q, k=10, nprobe=32)  # full-coverage probe
    np.testing.assert_array_equal(full, probed)


def test_cosine_unchanged_by_the_l2_refactor(tmp_path):
    """Regression guard: routing every path through score_block must not move a
    single cosine result."""
    corpus = _corpus(800, dim=48)
    idx = TQEIndex.create(corpus, output_dim=32, bits=4, seed=11)
    # Both sides on the exact scorer. Blocking changes only how many rows are
    # held at once, so it must change nothing at all; a blocked search already
    # implies numpy, and exact=True puts the unblocked side there too.
    got, sc = idx.search(corpus[:20], k=10, exact=True)
    blocked, sc_b = idx.search(corpus[:20], k=10, block=256)
    np.testing.assert_array_equal(got, blocked)
    np.testing.assert_allclose(sc, sc_b, rtol=1e-5, atol=1e-6)


# add(): ids are distinct, non-negative integers; small adds stay cheap (issue #352).


def _ix(n=500, d=24):
    X = np.random.default_rng(5).standard_normal((n, d)).astype(np.float32)
    return X, TQEIndex.create(X, output_dim=12, bits=4)


def test_add_refuses_ids_repeated_within_one_batch():
    X, idx = _ix()
    with pytest.raises(ValueError, match="repeat within the batch: \\[7777\\]"):
        idx.add(X[:2], ids=np.array([7777, 7777]))
    assert idx.n_rows == 500 and 7777 not in idx._id_pos


def test_add_refuses_negative_and_fractional_ids():
    X, idx = _ix()
    with pytest.raises(ValueError, match="non-negative"):
        idx.add(X[:1], ids=np.array([-1]))
    with pytest.raises(ValueError, match="integers"):
        idx.add(X[:1], ids=np.array([1.5]))
    with pytest.raises(ValueError, match="NaN"):
        idx.add(np.full((1, 24), np.nan, np.float32))


def test_delete_after_add_removes_the_id():
    X, idx = _ix()
    new = idx.add(X[:3], ids=np.array([9001, 9002, 9003]))
    assert idx.delete([9002]) == 1
    ids, _ = idx.search(X[:3], k=10)
    assert 9002 not in ids
    assert set(new.tolist()) - {9002} <= set(ids.ravel().tolist())


def test_many_small_adds_keep_few_chunks_and_correct_ids():
    X, idx = _ix(n=64)
    rng = np.random.default_rng(6)
    extra = rng.standard_normal((600, 24)).astype(np.float32)
    for i in range(600):
        idx.add(extra[i : i + 1])
    assert idx.n_rows == 664
    assert len(idx._adc._chunks) <= 12  # logarithmic, not one per add
    assert idx._id_pos == {int(v): p for p, v in enumerate(idx._ids)}
    ids, _ = idx.search(extra[[5, 300, 599]], k=1, rerank=4)
    np.testing.assert_array_equal(ids[:, 0], [64 + 5, 64 + 300, 64 + 599])
    np.testing.assert_array_equal(idx._originals[64:], extra)


def test_small_adds_survive_save_and_reopen(tmp_path):
    X, idx = _ix(n=64)
    for i in range(50):
        idx.add(X[i : i + 1] + 1.0)
    path = str(tmp_path / "a.tqe")
    idx.save(path)
    back = TQEIndex.open(path)
    np.testing.assert_array_equal(back._ids, idx._ids)
    a = idx.search(X[:5] + 1.0, k=3)[0]
    b = back.search(X[:5] + 1.0, k=3)[0]
    np.testing.assert_array_equal(a, b)
