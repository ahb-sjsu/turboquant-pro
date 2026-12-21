"""
Unit tests for TurboQuant pgvector embedding compression.

Tests the TurboQuantPGVector compressor on CPU (NumPy) to validate:
- Single embedding compress/decompress round-trip
- Batch compress/decompress round-trip
- Cosine similarity preservation
- Compression ratio calculations
- PostgreSQL bytea serialization round-trip
- Storage estimation
- Edge cases (zero vector, large dim, dimension mismatch)
- Compressed cosine similarity search

Usage:
    pytest tests/test_pgvector.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro.pgvector import (
    CompressedEmbedding,
    TurboQuantPGVector,
)

# ------------------------------------------------------------------ #
# Helpers                                                             #
# ------------------------------------------------------------------ #


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-30 or norm_b < 1e-30:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _random_embeddings(
    n: int = 10,
    dim: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Generate random embeddings."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim)).astype(np.float32)


# ------------------------------------------------------------------ #
# Single embedding tests                                              #
# ------------------------------------------------------------------ #


class TestSingleEmbedding:
    """Compress and decompress single embeddings."""

    @pytest.mark.parametrize("bits", [2, 3, 4])
    def test_round_trip_shape(self, bits: int) -> None:
        """Decompressed embedding has the same shape as original."""
        tq = TurboQuantPGVector(dim=128, bits=bits, seed=42)
        emb = _random_embeddings(1, 128, seed=0)[0]
        comp = tq.compress_embedding(emb)
        recon = tq.decompress_embedding(comp)
        assert recon.shape == emb.shape

    @pytest.mark.parametrize("bits", [2, 3, 4])
    def test_round_trip_dtype(self, bits: int) -> None:
        """Decompressed embedding is float32."""
        tq = TurboQuantPGVector(dim=128, bits=bits, seed=42)
        emb = _random_embeddings(1, 128, seed=0)[0]
        comp = tq.compress_embedding(emb)
        recon = tq.decompress_embedding(comp)
        assert recon.dtype == np.float32

    def test_3bit_cosine_similarity(self) -> None:
        """3-bit compression preserves cosine similarity > 0.95."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=42)
        emb = _random_embeddings(1, 256, seed=123)[0]
        comp = tq.compress_embedding(emb)
        recon = tq.decompress_embedding(comp)
        sim = _cosine_similarity(emb, recon)
        assert sim > 0.95, f"Cosine similarity {sim:.4f} too low"

    def test_4bit_cosine_similarity(self) -> None:
        """4-bit compression preserves cosine similarity > 0.98."""
        tq = TurboQuantPGVector(dim=256, bits=4, seed=42)
        emb = _random_embeddings(1, 256, seed=456)[0]
        comp = tq.compress_embedding(emb)
        recon = tq.decompress_embedding(comp)
        sim = _cosine_similarity(emb, recon)
        assert sim > 0.98, f"Cosine similarity {sim:.4f} too low"

    def test_norm_preserved(self) -> None:
        """Compressed embedding stores correct norm."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        emb = _random_embeddings(1, 128, seed=0)[0]
        comp = tq.compress_embedding(emb)
        expected_norm = float(np.linalg.norm(emb))
        assert abs(comp.norm - expected_norm) < 1e-5

    def test_compression_ratio_positive(self) -> None:
        """Compression ratio is > 1."""
        tq = TurboQuantPGVector(dim=1024, bits=3, seed=42)
        emb = _random_embeddings(1, 1024, seed=0)[0]
        comp = tq.compress_embedding(emb)
        assert comp.compression_ratio > 1.0

    def test_3bit_1024dim_ratio(self) -> None:
        """1024-dim at 3-bit should achieve > 8x compression vs float32."""
        tq = TurboQuantPGVector(dim=1024, bits=3, seed=42)
        emb = _random_embeddings(1, 1024, seed=0)[0]
        comp = tq.compress_embedding(emb)
        # float32: 4096 bytes, 3-bit packed: 384 bytes + 4 norm = 388
        assert (
            comp.compression_ratio > 8.0
        ), f"Expected ratio > 8.0, got {comp.compression_ratio:.2f}"


# ------------------------------------------------------------------ #
# Batch tests                                                         #
# ------------------------------------------------------------------ #


class TestBatchOperations:
    """Compress and decompress batches of embeddings."""

    def test_batch_count(self) -> None:
        """Batch compress returns correct number of results."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        embs = _random_embeddings(10, 128, seed=0)
        results = tq.compress_batch(embs)
        assert len(results) == 10

    def test_batch_matches_single(self) -> None:
        """Batch compress gives same result as single compress."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        embs = _random_embeddings(5, 128, seed=0)

        batch_results = tq.compress_batch(embs)
        for i in range(5):
            single_result = tq.compress_embedding(embs[i])
            assert batch_results[i].packed_bytes == single_result.packed_bytes
            assert abs(batch_results[i].norm - single_result.norm) < 1e-5

    def test_batch_decompress_shape(self) -> None:
        """Batch decompress returns correct shape."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        embs = _random_embeddings(10, 128, seed=0)
        compressed = tq.compress_batch(embs)
        decompressed = tq.decompress_batch(compressed)
        assert decompressed.shape == (10, 128)

    def test_batch_quality(self) -> None:
        """Batch round-trip preserves cosine similarity."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=42)
        embs = _random_embeddings(20, 256, seed=0)
        compressed = tq.compress_batch(embs)
        decompressed = tq.decompress_batch(compressed)

        for i in range(20):
            sim = _cosine_similarity(embs[i], decompressed[i])
            assert sim > 0.93, f"Embedding {i}: cos_sim {sim:.4f} too low"


# ------------------------------------------------------------------ #
# PostgreSQL bytea serialization                                      #
# ------------------------------------------------------------------ #


class TestByteaSerialization:
    """Test serialize/deserialize for PostgreSQL bytea storage."""

    def test_bytea_round_trip(self) -> None:
        """Serialize to bytea and back preserves data."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        emb = _random_embeddings(1, 128, seed=0)[0]
        comp = tq.compress_embedding(emb)

        bytea = comp.to_pgbytea()
        restored = CompressedEmbedding.from_pgbytea(bytea, 128, 3)

        assert restored.packed_bytes == comp.packed_bytes
        assert abs(restored.norm - comp.norm) < 1e-6

    def test_bytea_size(self) -> None:
        """Bytea payload is much smaller than float32."""
        tq = TurboQuantPGVector(dim=1024, bits=3, seed=42)
        emb = _random_embeddings(1, 1024, seed=0)[0]
        comp = tq.compress_embedding(emb)

        bytea = comp.to_pgbytea()
        float32_size = 1024 * 4  # 4096 bytes

        # bytea should be < 500 bytes (384 packed + 4 norm = 388)
        assert len(bytea) < 500
        assert len(bytea) < float32_size / 5

    def test_bytea_decompress_matches(self) -> None:
        """Decompressing from bytea gives same result as original."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=42)
        emb = _random_embeddings(1, 256, seed=0)[0]
        comp = tq.compress_embedding(emb)
        recon_direct = tq.decompress_embedding(comp)

        bytea = comp.to_pgbytea()
        restored = CompressedEmbedding.from_pgbytea(bytea, 256, 3)
        recon_from_bytea = tq.decompress_embedding(restored)

        np.testing.assert_array_equal(recon_direct, recon_from_bytea)


# ------------------------------------------------------------------ #
# Compressed search                                                   #
# ------------------------------------------------------------------ #


class TestCompressedSearch:
    """Test cosine similarity search on compressed embeddings."""

    def test_self_similarity_highest(self) -> None:
        """A vector's own compressed representation is most similar."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=42)
        embs = _random_embeddings(20, 256, seed=0)
        compressed = tq.compress_batch(embs)

        # Query with the first embedding
        scores = tq.compressed_cosine_similarity(embs[0], compressed)
        assert np.argmax(scores) == 0

    def test_search_ranking_preserved(self) -> None:
        """Compressed search preserves approximate ranking."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=42)
        rng = np.random.default_rng(42)

        # Create a query and some embeddings with known similarity
        query = rng.standard_normal(256).astype(np.float32)
        # Make a near-duplicate of the query
        near_dup = query + rng.standard_normal(256).astype(np.float32) * 0.1
        # And some random ones
        random_embs = rng.standard_normal((18, 256)).astype(np.float32)

        all_embs = np.vstack([near_dup[np.newaxis], random_embs])
        compressed = tq.compress_batch(all_embs)

        scores = tq.compressed_cosine_similarity(query, compressed)
        # The near-duplicate should be in top-3
        top_3 = np.argsort(-scores)[:3]
        assert 0 in top_3, "Near-duplicate not in top-3 results"


class TestCompressedL2Distance:
    """Test L2 (Euclidean) distance on compressed embeddings."""

    def test_self_distance_smallest(self) -> None:
        """A vector's own compressed representation has smallest L2 distance."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=42)
        embs = _random_embeddings(20, 256, seed=0)
        compressed = tq.compress_batch(embs)

        dists = tq.compressed_l2_distance(embs[0], compressed)
        assert np.argmin(dists) == 0

    def test_distances_non_negative(self) -> None:
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        embs = _random_embeddings(10, 128, seed=1)
        compressed = tq.compress_batch(embs)

        dists = tq.compressed_l2_distance(embs[0], compressed)
        assert (dists >= 0).all()

    def test_l2_ranking_matches_exact(self) -> None:
        """Compressed L2 ranking approximates exact L2 ranking."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=42)
        rng = np.random.default_rng(7)

        query = rng.standard_normal(256).astype(np.float32)
        near_dup = query + rng.standard_normal(256).astype(np.float32) * 0.05
        random_embs = rng.standard_normal((18, 256)).astype(np.float32)
        all_embs = np.vstack([near_dup[np.newaxis], random_embs])

        compressed = tq.compress_batch(all_embs)
        dists = tq.compressed_l2_distance(query, compressed)
        # The near-duplicate should be the closest
        assert np.argmin(dists) == 0

    def test_l2_zero_for_zero_difference(self) -> None:
        """L2 distance to a vector reconstructed from itself is small."""
        tq = TurboQuantPGVector(dim=128, bits=4, seed=42)
        emb = _random_embeddings(1, 128, seed=2)[0]
        compressed = tq.compress_batch(emb[np.newaxis])
        # The reconstruction is lossy, but L2 to *the reconstruction*
        # using the same query should be small relative to typical norms.
        decompressed = tq.decompress_embedding(compressed[0])
        dists = tq.compressed_l2_distance(decompressed, compressed)
        # Distance from a vector to its own reconstruction (already exact).
        assert dists[0] < 1e-4


# ------------------------------------------------------------------ #
# Storage estimation                                                  #
# ------------------------------------------------------------------ #


class TestStorageEstimation:
    """Test static storage estimation utility."""

    def test_rag_chunks(self) -> None:
        """112K RAG chunks at 1024-dim, 3-bit."""
        est = TurboQuantPGVector.estimate_storage(
            n_embeddings=112_000, dim=1024, bits=3
        )
        assert est["compressed_mb"] < est["original_mb"]
        assert est["ratio"] > 5.0
        assert est["original_mb"] > 400  # ~437 MB

    def test_ethics_chunks(self) -> None:
        """2.4M ethics chunks at 1024-dim, 3-bit."""
        est = TurboQuantPGVector.estimate_storage(
            n_embeddings=2_400_000, dim=1024, bits=3
        )
        assert est["compressed_mb"] < est["original_mb"]
        assert est["ratio"] > 5.0
        assert est["original_mb"] > 9000  # ~9375 MB

    def test_ratio_increases_with_dim(self) -> None:
        """Higher dimensions give better compression ratio."""
        est_256 = TurboQuantPGVector.estimate_storage(
            n_embeddings=1000, dim=256, bits=3
        )
        est_1024 = TurboQuantPGVector.estimate_storage(
            n_embeddings=1000, dim=1024, bits=3
        )
        assert est_1024["ratio"] > est_256["ratio"]


# ------------------------------------------------------------------ #
# Edge cases                                                          #
# ------------------------------------------------------------------ #


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_zero_vector(self) -> None:
        """Zero vector compresses without error."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        emb = np.zeros(128, dtype=np.float32)
        comp = tq.compress_embedding(emb)
        recon = tq.decompress_embedding(comp)
        assert np.allclose(recon, 0.0, atol=1e-6)

    def test_wrong_dim_raises(self) -> None:
        """Wrong embedding dimension raises ValueError."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        emb = np.ones(256, dtype=np.float32)
        with pytest.raises(ValueError, match="Expected dim=128"):
            tq.compress_embedding(emb)

    def test_invalid_bits_raises(self) -> None:
        """Unsupported bit width raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported bits=5"):
            TurboQuantPGVector(dim=128, bits=5, seed=42)

    def test_reproducibility(self) -> None:
        """Same seed produces identical results."""
        tq1 = TurboQuantPGVector(dim=128, bits=3, seed=42)
        tq2 = TurboQuantPGVector(dim=128, bits=3, seed=42)
        emb = _random_embeddings(1, 128, seed=0)[0]
        c1 = tq1.compress_embedding(emb)
        c2 = tq2.compress_embedding(emb)
        assert c1.packed_bytes == c2.packed_bytes
        assert c1.norm == c2.norm

    def test_different_seeds_different_results(self) -> None:
        """Different seeds produce different compressions."""
        tq1 = TurboQuantPGVector(dim=128, bits=3, seed=42)
        tq2 = TurboQuantPGVector(dim=128, bits=3, seed=99)
        emb = _random_embeddings(1, 128, seed=0)[0]
        c1 = tq1.compress_embedding(emb)
        c2 = tq2.compress_embedding(emb)
        assert c1.packed_bytes != c2.packed_bytes

    def test_1d_input_to_batch(self) -> None:
        """1D input to compress_batch is handled correctly."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=42)
        emb = _random_embeddings(1, 128, seed=0)[0]
        results = tq.compress_batch(emb)
        assert len(results) == 1


# ------------------------------------------------------------------ #
# Hadamard rotation (opt-in)                                          #
# ------------------------------------------------------------------ #


class TestHadamardRotation:
    """The opt-in randomized Fast Walsh-Hadamard rotation."""

    def test_orthogonal_roundtrip(self) -> None:
        """rotation is orthogonal: unrotate(rotate(x)) == x and norm preserved."""
        tq = TurboQuantPGVector(dim=256, bits=3, seed=7, rotation="hadamard")
        rng = np.random.default_rng(0)
        x = rng.standard_normal((10, 256)).astype(np.float32)
        np.testing.assert_allclose(tq._unrotate(tq._rotate(x)), x, atol=1e-3)
        np.testing.assert_allclose(
            np.linalg.norm(tq._rotate(x), axis=1),
            np.linalg.norm(x, axis=1),
            atol=1e-3,
        )

    def test_requires_power_of_two_dim(self) -> None:
        """A non-power-of-two dim is rejected with a clear error."""
        with pytest.raises(ValueError, match="power-of-two"):
            TurboQuantPGVector(dim=300, bits=3, rotation="hadamard")

    def test_unknown_rotation_rejected(self) -> None:
        with pytest.raises(ValueError, match="rotation"):
            TurboQuantPGVector(dim=256, bits=3, rotation="nope")

    def test_compress_decompress_roundtrip(self) -> None:
        """Hadamard compress/decompress preserves cosine like the qr path."""
        tq = TurboQuantPGVector(dim=256, bits=4, seed=1, rotation="hadamard")
        rng = np.random.default_rng(2)
        emb = rng.standard_normal((16, 256)).astype(np.float32)
        rec = tq.decompress_batch(tq.compress_batch(emb))
        cos = np.mean([_cosine_similarity(emb[i], rec[i]) for i in range(len(emb))])
        assert cos > 0.9

    def test_single_matches_batch(self) -> None:
        tq = TurboQuantPGVector(dim=128, bits=3, seed=3, rotation="hadamard")
        emb = _random_embeddings(1, 128, seed=0)[0]
        assert (
            tq.compress_embedding(emb).packed_bytes
            == tq.compress_batch(emb)[0].packed_bytes
        )

    def test_carries_rotation_on_embedding(self) -> None:
        tq = TurboQuantPGVector(dim=128, bits=3, seed=3, rotation="hadamard")
        ce = tq.compress_embedding(_random_embeddings(1, 128, seed=0)[0])
        assert ce.rotation == "hadamard"

    def test_rotation_mismatch_guard(self) -> None:
        """Decoding a hadamard embedding with a qr quantizer is refused."""
        emb = _random_embeddings(1, 128, seed=0)[0]
        tq_h = TurboQuantPGVector(dim=128, bits=3, seed=3, rotation="hadamard")
        tq_q = TurboQuantPGVector(dim=128, bits=3, seed=3, rotation="qr")
        ce = tq_h.compress_embedding(emb)
        with pytest.raises(ValueError, match="rotation mismatch"):
            tq_q.decompress_embedding(ce)

    def test_qr_default_unchanged(self) -> None:
        """The default rotation is 'qr' and carries that label."""
        tq = TurboQuantPGVector(dim=128, bits=3, seed=3)
        assert tq.rotation == "qr"
        ce = tq.compress_embedding(_random_embeddings(1, 128, seed=0)[0])
        assert ce.rotation == "qr"


# The decoder refuses records it would decode wrongly (issue #348).


class TestRecordChecks:
    def _x(self, d=256):
        return np.random.default_rng(0).standard_normal(d).astype(np.float32)

    def test_seed_mismatch_is_refused(self):
        from turboquant_pro import format as tqf

        x = self._x()
        ce, _ = tqf.unpack(
            tqf.pack(TurboQuantPGVector(256, 4, seed=7).compress_embedding(x))
        )
        assert TurboQuantPGVector(256, 4, seed=7).decompress_embedding(ce).shape == (
            256,
        )
        with pytest.raises(ValueError, match="seed mismatch"):
            TurboQuantPGVector(256, 4, seed=42).decompress_embedding(ce)

    def test_bits_and_dim_mismatch_are_refused(self):
        x = self._x()
        ce = TurboQuantPGVector(256, 4, seed=7).compress_embedding(x)
        with pytest.raises(ValueError, match="bits=4"):
            TurboQuantPGVector(256, 2, seed=7).decompress_embedding(ce)
        with pytest.raises(ValueError, match="dim=256"):
            TurboQuantPGVector(128, 4, seed=7).decompress_embedding(ce)

    def test_short_codes_are_refused(self):
        x = self._x()
        tq = TurboQuantPGVector(256, 3, seed=42)
        ce = tq.compress_embedding(x)
        ce.packed_bytes = ce.packed_bytes[:-3]
        with pytest.raises(ValueError, match="code bytes"):
            tq.decompress_embedding(ce)

    def test_bytea_round_trip_for_hadamard_and_another_seed(self):
        x = self._x()
        for tq in (
            TurboQuantPGVector(256, 3, rotation="hadamard"),
            TurboQuantPGVector(256, 3, seed=7),
        ):
            row = tq.compress_embedding(x).to_pgbytea()
            back = CompressedEmbedding.from_pgbytea(
                row, 256, 3, seed=tq.seed, rotation=tq.rotation, codebook=tq.codebook
            )
            np.testing.assert_array_equal(
                tq.decompress_embedding(back),
                tq.decompress_embedding(tq.compress_embedding(x)),
            )

    def test_self_describing_bytea_carries_its_parameters(self):
        x = self._x()
        tq = TurboQuantPGVector(256, 3, seed=7, rotation="hadamard")
        row = tq.compress_embedding(x).to_pgbytea(self_describing=True)
        assert row[:4] == b"TQE1"
        back = CompressedEmbedding.from_pgbytea(row, 256, 3)
        assert (back.seed, back.rotation) == (7, "hadamard")
        with pytest.raises(ValueError, match="seed mismatch"):
            TurboQuantPGVector(
                256, 3, seed=42, rotation="hadamard"
            ).decompress_embedding(back)

    def test_compact_row_of_the_wrong_length_is_refused(self):
        row = TurboQuantPGVector(256, 3).compress_embedding(self._x()).to_pgbytea()
        with pytest.raises(ValueError, match="bytea row is"):
            CompressedEmbedding.from_pgbytea(row, 256, 4)
