"""Issue #363: key outliers narrow the dense range; estimates count them."""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro import AutoConfig
from turboquant_pro.per_channel_kv import PerChannelKV


def _heavy_tailed(seed=0, shape=(1, 8, 2048, 128)):
    rng = np.random.default_rng(seed)
    return (
        rng.standard_t(3, shape) + rng.normal(0, 2, (shape[0], shape[1], 1, shape[3]))
    ).astype(np.float32)


@pytest.mark.parametrize(
    "kw",
    [
        dict(nf4_asym=True),  # the robust default
        dict(nf4=True),
        dict(),  # uniform
        dict(nuq=True),  # per-block quantiles
    ],
)
def test_outliers_reduce_the_error_on_everything_else(kw):
    """The issue's repro: inliers used to get exactly the codes they got
    without outlier handling, so the 2% cost bits and bought nothing."""
    x = _heavy_tailed(shape=(1, 4, 1024, 64))
    rec = {}
    for f in (0.0, 0.02):
        q = PerChannelKV(head_dim=64, n_heads=4, bits=4, outlier_frac=f, **kw)
        c = q.compress(x, packed=True)
        rec[f] = (q.decompress(c), c)
    keep = np.ones(x.size, bool)
    keep[rec[0.02][1].outlier_idx] = False
    err = {
        f: float(np.mean((r.ravel()[keep] - x.ravel()[keep]) ** 2))
        for f, (r, _) in rec.items()
    }
    assert err[0.02] < 0.8 * err[0.0], err


def test_outliers_are_stored_exactly_up_to_fp16():
    x = _heavy_tailed(shape=(1, 2, 512, 32))
    q = PerChannelKV(head_dim=32, n_heads=2, nf4_asym=True, outlier_frac=0.02)
    c = q.compress(x)
    r = q.decompress(c).ravel()
    np.testing.assert_allclose(
        r[c.outlier_idx], x.ravel()[c.outlier_idx], rtol=1e-3, atol=1e-3
    )
    assert c.outlier_idx.dtype == np.int32


@pytest.mark.parametrize("outlier_frac", [0.0, 0.02])
def test_the_estimate_matches_what_the_cache_stores(outlier_frac):
    cfg = AutoConfig(head_dim=64, n_kv_heads=2, n_layers=1, key_bits=4, value_bits=4)
    cache = cfg.build_cache(hot_window=64, outlier_frac=outlier_frac)
    rng = np.random.default_rng(0)
    n = 1000
    for _ in range(n):
        cache.append(
            rng.standard_normal((2, 64)).astype(np.float32),
            rng.standard_normal((2, 64)).astype(np.float32),
        )
    actual = cache.memory_stats()["total_bytes"]
    est = cfg.estimate_memory(
        seq_len=n, original_dtype="float32", hot_window=64, outlier_frac=outlier_frac
    )["compressed_bytes"]
    assert abs(est - actual) / actual < 0.1, (est, actual)


def test_summary_counts_outliers():
    """The robust cache's 2% outliers cost about one bit per key element."""
    cfg = AutoConfig.from_pretrained("llama-3-8b")
    lean = cfg.estimate_memory(outlier_frac=0.0)["compressed_bytes"]
    full = cfg.estimate_memory()["compressed_bytes"]
    assert full > lean
    assert (
        cfg.summary()["estimated_kv_cache_gb"] == cfg.estimate_memory()["compressed_gb"]
    )
