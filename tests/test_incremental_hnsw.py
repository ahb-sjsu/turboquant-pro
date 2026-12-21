# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""
Tests for incremental persistence of the CompressedHNSW index.

Usage:
    pytest tests/test_incremental_hnsw.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro.hnsw import CompressedHNSW
from turboquant_pro.pgvector import TurboQuantPGVector

# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #


def _brute_force_knn(
    query: np.ndarray,
    corpus: np.ndarray,
    k: int,
) -> list[int]:
    """Return indices of top-k nearest by cosine similarity."""
    q_norm = np.linalg.norm(query)
    sims = corpus @ query / (np.linalg.norm(corpus, axis=1) * q_norm + 1e-30)
    top_k = np.argsort(-sims)[:k]
    return top_k.tolist()


@pytest.fixture()
def tq() -> TurboQuantPGVector:
    return TurboQuantPGVector(dim=64, bits=3, seed=0)


# ------------------------------------------------------------------ #
# Incremental persistence tests                                        #
# ------------------------------------------------------------------ #


class TestIncrementalHNSW:
    """Tests for open / append / sync incremental persistence."""

    def test_open_loads_existing(
        self, tq: TurboQuantPGVector, tmp_path: object
    ) -> None:
        """save(), then open() — n_vectors should match."""
        index = CompressedHNSW(tq, M=8, ef_construction=50, seed=42)
        rng = np.random.default_rng(42)
        corpus = rng.standard_normal((100, 64)).astype(np.float32)

        for i, emb in enumerate(corpus):
            index.insert(i, emb)

        path = str(tmp_path / "index.tqhnsw")  # type: ignore[operator]
        index.save(path)

        loaded = CompressedHNSW.open(path, tq)
        assert loaded.n_vectors == 100
        assert loaded._persist_path == path
        assert loaded._last_saved_count == 100

    def test_insert_after_open(self, tq: TurboQuantPGVector, tmp_path: object) -> None:
        """open(), insert new vectors, search finds them."""
        index = CompressedHNSW(tq, M=8, ef_construction=50, seed=42)
        rng = np.random.default_rng(42)
        corpus = rng.standard_normal((50, 64)).astype(np.float32)

        for i, emb in enumerate(corpus):
            index.insert(i, emb)

        path = str(tmp_path / "index.tqhnsw")  # type: ignore[operator]
        index.save(path)

        loaded = CompressedHNSW.open(path, tq)
        # Insert new vectors after opening.
        extra = rng.standard_normal((10, 64)).astype(np.float32)
        for i, emb in enumerate(extra):
            loaded.insert(50 + i, emb)

        assert loaded.n_vectors == 60

        # Search should find at least one of the newly inserted vectors
        # when querying with one of them.
        results = loaded.search(extra[0], k=5, rerank=True)
        result_ids = [r[0] for r in results]
        assert 50 in result_ids

    def test_sync_persists_new(self, tq: TurboQuantPGVector, tmp_path: object) -> None:
        """open(), insert, sync(), open() again — all vectors present."""
        index = CompressedHNSW(tq, M=8, ef_construction=50, seed=42)
        rng = np.random.default_rng(42)
        corpus = rng.standard_normal((50, 64)).astype(np.float32)

        for i, emb in enumerate(corpus):
            index.insert(i, emb)

        path = str(tmp_path / "index.tqhnsw")  # type: ignore[operator]
        index.save(path)

        # Open, insert more, sync.
        loaded = CompressedHNSW.open(path, tq)
        extra = rng.standard_normal((20, 64)).astype(np.float32)
        for i, emb in enumerate(extra):
            loaded.insert(50 + i, emb)

        loaded.sync()

        # Re-open and verify all 70 vectors are present.
        reloaded = CompressedHNSW.open(path, tq)
        assert reloaded.n_vectors == 70

        # Verify that both original and new node IDs are present.
        all_ids = set(reloaded._nodes.keys())
        for i in range(70):
            assert i in all_ids, f"Node {i} missing after sync + open"

    def test_sync_on_new_file(self, tq: TurboQuantPGVector, tmp_path: object) -> None:
        """sync() creates a new file if none exists."""
        index = CompressedHNSW(tq, M=8, ef_construction=50, seed=42)
        rng = np.random.default_rng(42)
        corpus = rng.standard_normal((30, 64)).astype(np.float32)

        for i, emb in enumerate(corpus):
            index.insert(i, emb)

        path = str(tmp_path / "new_index.tqhnsw")  # type: ignore[operator]
        index.sync(path)

        # File should exist and be loadable.
        loaded = CompressedHNSW.open(path, tq)
        assert loaded.n_vectors == 30

    def test_multiple_syncs(self, tq: TurboQuantPGVector, tmp_path: object) -> None:
        """Insert batch, sync, insert more, sync again — all present."""
        index = CompressedHNSW(tq, M=8, ef_construction=50, seed=42)
        rng = np.random.default_rng(42)

        path = str(tmp_path / "index.tqhnsw")  # type: ignore[operator]

        # First batch.
        batch1 = rng.standard_normal((40, 64)).astype(np.float32)
        for i, emb in enumerate(batch1):
            index.insert(i, emb)
        index.sync(path)  # Full save (new file).

        # Second batch.
        batch2 = rng.standard_normal((30, 64)).astype(np.float32)
        for i, emb in enumerate(batch2):
            index.insert(40 + i, emb)
        index.sync()  # Incremental append.

        # Third batch.
        batch3 = rng.standard_normal((20, 64)).astype(np.float32)
        for i, emb in enumerate(batch3):
            index.insert(70 + i, emb)
        index.sync()  # Incremental append.

        # Reload and verify everything.
        reloaded = CompressedHNSW.open(path, tq)
        assert reloaded.n_vectors == 90

        all_ids = set(reloaded._nodes.keys())
        for i in range(90):
            assert i in all_ids, f"Node {i} missing after multiple syncs"

    def test_search_after_incremental(
        self, tq: TurboQuantPGVector, tmp_path: object
    ) -> None:
        """An incremental persist + reload keeps the graph it had in memory.

        append() used to write only new nodes, so the backward edges that
        inserts add to saved nodes were lost on disk and new nodes became
        unreachable after a reopen (issue #346). It now rewrites the changed
        nodes, so the reloaded graph equals the in-memory one exactly.
        """
        rng = np.random.default_rng(42)
        corpus = rng.standard_normal((200, 64)).astype(np.float32)

        # --- Full-save round-trip (reference) ---
        full_index = CompressedHNSW(tq, M=8, ef_construction=100, seed=42)
        for i, emb in enumerate(corpus):
            full_index.insert(i, emb)

        full_path = str(tmp_path / "full.tqhnsw")  # type: ignore[operator]
        full_index.save(full_path)
        full_reloaded = CompressedHNSW.open(full_path, tq)

        # --- Incremental round-trip ---
        split = 100
        inc_index = CompressedHNSW(tq, M=8, ef_construction=100, seed=42)
        for i, emb in enumerate(corpus[:split]):
            inc_index.insert(i, emb)

        inc_path = str(tmp_path / "inc.tqhnsw")  # type: ignore[operator]
        inc_index.save(inc_path)

        inc_index = CompressedHNSW.open(inc_path, tq)
        for i, emb in enumerate(corpus[split:]):
            inc_index.insert(split + i, emb)
        inc_index.sync()

        inc_reloaded = CompressedHNSW.open(inc_path, tq)

        # Compare both against brute force.
        k = 10
        queries = rng.standard_normal((20, 64)).astype(np.float32)

        recall_full = 0.0
        recall_inc = 0.0
        for q in queries:
            exact_ids = set(_brute_force_knn(q, corpus, k))

            full_results = full_reloaded.search(q, k=k, rerank=True)
            full_ids = {r[0] for r in full_results}
            recall_full += len(exact_ids & full_ids) / k

            inc_results = inc_reloaded.search(q, k=k, rerank=True)
            inc_ids = {r[0] for r in inc_results}
            recall_inc += len(exact_ids & inc_ids) / k

        avg_recall_full = recall_full / len(queries)
        avg_recall_inc = recall_inc / len(queries)

        # Full-save round-trip should preserve good recall.
        assert (
            avg_recall_full > 0.60
        ), f"Full-save recall ({avg_recall_full:.3f}) too low"

        # The reloaded incremental graph is the in-memory graph, edge for edge.
        assert (
            avg_recall_inc > 0.60
        ), f"Incremental recall ({avg_recall_inc:.3f}) too low"

        # (The codec stores each list sorted by id, distances as float32.)
        def edges(n):
            return [sorted(i for i, _ in layer) for layer in n.neighbors]

        for nid, node in inc_index._nodes.items():
            assert edges(inc_reloaded._nodes[nid]) == edges(node), nid


def test_new_nodes_are_reachable_after_sync_and_reopen(tmp_path):
    """The red-team repro: 2,000 nodes saved, 2,000 inserted after a reopen,
    sync(), reopen. New nodes were found 100% in memory and 0% after."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((1200, 64)).astype(np.float32)
    tq = TurboQuantPGVector(dim=64, bits=3, seed=42)
    h = CompressedHNSW(tq, M=8, ef_construction=60)
    for i in range(600):
        h.insert(i, X[i])
    path = str(tmp_path / "a.tqhnsw")
    h.save(path)
    h = CompressedHNSW.open(path, tq)
    for i in range(600, 1200):
        h.insert(i, X[i])

    def hit(ix):
        return np.mean(
            [ix.search(X[r], k=1, rerank=True)[0][0] == r for r in range(600, 700)]
        )

    before = hit(h)
    h.sync()
    after = hit(CompressedHNSW.open(path, tq))
    assert before > 0.9 and after == before


def test_m_below_two_is_refused():
    with pytest.raises(ValueError, match="M must be at least 2"):
        CompressedHNSW(TurboQuantPGVector(dim=16, bits=3), M=1)


def _small(tq, n=40, seed=0):
    h = CompressedHNSW(tq, M=4, ef_construction=20)
    X = np.random.default_rng(seed).standard_normal((n, tq.dim)).astype(np.float32)
    for i in range(n):
        h.insert(i, X[i])
    return h


def test_header_records_rotation_and_codebook(tmp_path):
    """TQHNSW02 names the rotation and codebook; a quantizer that differs in
    either is refused instead of decoding every node wrongly (#346, #348)."""
    path = str(tmp_path / "h.tqhnsw")
    _small(TurboQuantPGVector(dim=64, bits=3, seed=5)).save(path)
    assert open(path, "rb").read(8) == b"TQHNSW02"
    assert CompressedHNSW.open(path, TurboQuantPGVector(dim=64, bits=3, seed=5))
    other = TurboQuantPGVector(dim=64, bits=3, seed=5, rotation="hadamard")
    with pytest.raises(ValueError, match="rotation='qr'"):
        CompressedHNSW.load(path, other)


def test_version_1_files_still_load(tmp_path):
    tq = TurboQuantPGVector(dim=32, bits=3, seed=5)
    h = _small(tq)
    path = tmp_path / "h.tqhnsw"
    h.save(str(path))
    raw = path.read_bytes()
    names = 1 + len(b"qr") + 1 + len(tq.codebook.encode())
    v1 = b"TQHNSW01" + raw[8:31] + raw[31 + names :]
    path.write_bytes(v1)
    back = CompressedHNSW.load(str(path), tq)
    assert back.n_vectors == h.n_vectors
    for nid, node in h._nodes.items():
        assert back._nodes[nid].compressed.packed_bytes == node.compressed.packed_bytes


def test_a_record_with_the_wrong_code_length_is_refused(tmp_path):
    tq = TurboQuantPGVector(dim=32, bits=3, seed=5)
    path = tmp_path / "h.tqhnsw"
    _small(tq).save(str(path))
    raw = bytearray(path.read_bytes())
    head = 31 + 1 + 2 + 1 + len(tq.codebook.encode())
    raw[head + 8 : head + 10] = (5).to_bytes(2, "little")  # first node's code length
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="code bytes"):
        CompressedHNSW.load(str(path), tq)


@pytest.mark.parametrize("bad", [-1, 2**31, 1.5, True, "3"])
def test_ids_must_be_non_negative_int32(bad):
    h = CompressedHNSW(TurboQuantPGVector(dim=16, bits=3), M=4)
    with pytest.raises((TypeError, ValueError)):
        h.insert(bad, np.ones(16, np.float32))


def test_a_repeated_id_is_refused():
    h = CompressedHNSW(TurboQuantPGVector(dim=16, bits=3), M=4)
    h.insert(7, np.ones(16, np.float32))
    with pytest.raises(ValueError, match="already in the index"):
        h.insert(7, np.ones(16, np.float32))
