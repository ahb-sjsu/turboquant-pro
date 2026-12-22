"""Tests for CUDA search kernels (ADC and Hamming)."""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro.cuda_search import pack_binary

# GPU tests are skipped if CuPy unavailable
try:
    import importlib.util

    HAS_CUPY = importlib.util.find_spec("cupy") is not None
except Exception:
    HAS_CUPY = False


class TestPackBinary:
    def test_basic_packing(self) -> None:
        # 2 vectors, 8 dims
        vecs = np.array(
            [[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8
        )
        packed = pack_binary(vecs)
        assert packed.shape == (2, 1)  # ceil(8/64) = 1 word
        assert packed.dtype == np.uint64
        # First vec: bits 0,2,4,6 set = 0b01010101 = 85
        assert packed[0, 0] == 85
        # Second vec: bits 1,3,5,7 set = 0b10101010 = 170
        assert packed[1, 0] == 170

    def test_384_dims(self) -> None:
        rng = np.random.default_rng(42)
        vecs = rng.integers(0, 2, size=(100, 384), dtype=np.uint8)
        packed = pack_binary(vecs)
        assert packed.shape == (100, 6)  # ceil(384/64) = 6 words
        assert packed.dtype == np.uint64

    def test_round_trip(self) -> None:
        rng = np.random.default_rng(42)
        original = rng.integers(0, 2, size=(10, 64), dtype=np.uint8)
        packed = pack_binary(original)
        # Unpack to verify. `word` is converted to a Python int first, and that
        # is not cosmetic: under numpy 1.x's value-based promotion a np.uint64
        # scalar shifted by a Python int has no safe common type (uint64 and
        # int64 promote to float64), so `word >> b` raises
        #   TypeError: ufunc 'right_shift' not supported for the input types
        # NumPy 2's NEP 50 treats the Python int as weak and the same
        # expression works, which is why this passed on some machines and not
        # others and got mistaken for a GPU-related failure (issue #123).
        for i in range(10):
            word = int(packed[i, 0])
            for b in range(64):
                bit = (word >> b) & 1
                assert bit == original[i, b], f"Mismatch at vec={i}, bit={b}"

    def test_packed_words_unpack_under_either_numpy_promotion(self) -> None:
        """The documented way to read a packed word must work on every numpy
        this project supports (>=1.21), not only on the one that happens to be
        installed. Guards the regression in issue #123, which was a test that
        only worked under NEP 50."""
        original = np.array([[1, 0, 1, 1] + [0] * 60], dtype=np.uint8)
        word = pack_binary(original)[0, 0]
        assert word.dtype == np.uint64
        # int() first: correct under both promotion regimes
        as_int = int(word)
        assert [(as_int >> b) & 1 for b in range(4)] == [1, 0, 1, 1]
        # shifting by a numpy scalar of the same dtype also avoids the mixed
        # signed/unsigned promotion, and is the idiom to use when staying in
        # numpy types
        assert int((word >> np.uint64(2)) & np.uint64(1)) == 1


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy not available")
class TestGPUHammingSearch:
    def test_self_is_nearest(self) -> None:
        from turboquant_pro.cuda_search import gpu_hamming_search

        rng = np.random.default_rng(42)
        vecs = rng.integers(0, 2, size=(1000, 384), dtype=np.uint8)
        packed = pack_binary(vecs)

        # Query = first vector, should be distance 0 to itself
        top_idx, top_dist = gpu_hamming_search(packed[0], packed, top_k=1)
        assert top_idx[0] == 0
        assert top_dist[0] == 0

    def test_top_k_ordering(self) -> None:
        from turboquant_pro.cuda_search import gpu_hamming_search

        rng = np.random.default_rng(42)
        vecs = rng.integers(0, 2, size=(500, 128), dtype=np.uint8)
        packed = pack_binary(vecs)

        top_idx, top_dist = gpu_hamming_search(packed[0], packed, top_k=10)
        # Distances should be non-decreasing
        for i in range(len(top_dist) - 1):
            assert top_dist[i] <= top_dist[i + 1]


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy not available")
class TestGPUADCSearch:
    def test_basic_search(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import gpu_adc_search

        rng = np.random.default_rng(42)
        dim = 384
        n = 500
        corpus = rng.standard_normal((n, dim)).astype(np.float32)
        # Normalize
        corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)

        tq = TurboQuantPGVector(dim=dim, bits=3, seed=42)
        compressed = tq.compress_batch(corpus)

        query = corpus[0]
        top_idx, top_scores = gpu_adc_search(query, compressed, tq, top_k=10)

        assert len(top_idx) == 10
        # Self should be in top results (not necessarily #1 due to quantization)
        assert 0 in top_idx[:5], f"Self not in top-5: {top_idx}"


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy not available")
class TestGPUL2Search:
    def test_self_is_nearest(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import gpu_l2_search

        rng = np.random.default_rng(42)
        dim = 384
        n = 500
        corpus = rng.standard_normal((n, dim)).astype(np.float32)

        tq = TurboQuantPGVector(dim=dim, bits=3, seed=42)
        compressed = tq.compress_batch(corpus)

        query = corpus[0]
        top_idx, top_dists = gpu_l2_search(query, compressed, tq, top_k=5)
        # Self should be in top results (lossy reconstruction)
        assert 0 in top_idx, f"Self not in top-5: {top_idx}"

    def test_distances_non_decreasing(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import gpu_l2_search

        rng = np.random.default_rng(0)
        dim = 256
        corpus = rng.standard_normal((200, dim)).astype(np.float32)

        tq = TurboQuantPGVector(dim=dim, bits=3, seed=42)
        compressed = tq.compress_batch(corpus)

        query = corpus[0]
        _, top_dists = gpu_l2_search(query, compressed, tq, top_k=20)
        for i in range(len(top_dists) - 1):
            assert top_dists[i] <= top_dists[i + 1] + 1e-5

    def test_squared_matches_sqrt(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import gpu_l2_search

        rng = np.random.default_rng(1)
        dim = 192
        corpus = rng.standard_normal((100, dim)).astype(np.float32)

        tq = TurboQuantPGVector(dim=dim, bits=3, seed=42)
        compressed = tq.compress_batch(corpus)

        query = corpus[0]
        idx_sq, dists_sq = gpu_l2_search(
            query, compressed, tq, top_k=10, return_squared=True
        )
        idx, dists = gpu_l2_search(query, compressed, tq, top_k=10)
        np.testing.assert_array_equal(idx_sq, idx)
        np.testing.assert_allclose(np.sqrt(dists_sq), dists, rtol=1e-5)

    def test_rejects_non_3bit(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import gpu_l2_search

        tq = TurboQuantPGVector(dim=64, bits=4, seed=42)
        rng = np.random.default_rng(0)
        corpus = rng.standard_normal((10, 64)).astype(np.float32)
        compressed = tq.compress_batch(corpus)
        with pytest.raises(ValueError, match="3-bit"):
            gpu_l2_search(corpus[0], compressed, tq, top_k=5)


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy not available")
class TestGPUADCContract:
    """Issue #357: refuse what the 3-bit kernel cannot read; keep the corpus."""

    def test_non_3bit_is_refused(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import gpu_adc_search

        tq = TurboQuantPGVector(dim=64, bits=2, seed=1)
        x = np.random.default_rng(0).standard_normal((8, 64)).astype(np.float32)
        with pytest.raises(ValueError, match="3-bit"):
            gpu_adc_search(x[0], tq.compress_batch(x), tq)

    def test_records_from_another_quantizer_are_refused(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import gpu_adc_search

        x = np.random.default_rng(0).standard_normal((8, 64)).astype(np.float32)
        a = TurboQuantPGVector(dim=64, bits=3, seed=1)
        b = TurboQuantPGVector(dim=64, bits=3, seed=2)
        with pytest.raises(ValueError, match="seed|record"):
            gpu_adc_search(x[0], b.compress_batch(x), a)

    def test_corpus_matches_the_one_shot_search(self) -> None:
        from turboquant_pro import TurboQuantPGVector
        from turboquant_pro.cuda_search import GPUADCCorpus, gpu_adc_search

        rng = np.random.default_rng(3)
        x = rng.standard_normal((300, 96)).astype(np.float32)
        tq = TurboQuantPGVector(dim=96, bits=3, seed=5)
        comp = tq.compress_batch(x)
        corpus = GPUADCCorpus(comp, tq)
        for q in x[:5]:
            i1, s1 = corpus.search(q, top_k=7)
            i2, s2 = gpu_adc_search(q, comp, tq, top_k=7)
            np.testing.assert_array_equal(i1, i2)
            np.testing.assert_allclose(s1, s2)


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy not available")
def test_rotate_quantize_past_the_grid_y_limit() -> None:
    """65,536 rows used to fail with CUDA_ERROR_INVALID_VALUE (issue #357):
    one call over them must equal two calls under the grid limit."""
    import cupy as cp

    from turboquant_pro import TurboQuantKV

    x = np.random.default_rng(0).standard_normal((1, 8, 8192, 64)).astype(np.float32)
    kv = TurboQuantKV(head_dim=64, n_heads=8, bits=3, use_gpu=True, seed=0)

    def dec(a):
        out = kv.decompress(kv.compress(a))
        return cp.asnumpy(out) if hasattr(out, "get") else np.asarray(out)

    whole = dec(x)  # 8 heads x 8192 tokens = 65,536 rows in one launch set
    halves = np.concatenate([dec(x[:, :, :4096]), dec(x[:, :, 4096:])], axis=2)
    np.testing.assert_allclose(whole, halves, rtol=0, atol=1e-6)
