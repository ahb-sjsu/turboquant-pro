"""One argument and result contract across the flat, IVF, sharded and HNSW
searches (issues #345, #351, #353). k below 1 reached the compiled kernel and
segfaulted; each path padded short results its own way."""

import numpy as np
import pytest

from turboquant_pro import TurboQuantPGVector
from turboquant_pro.hnsw import CompressedHNSW
from turboquant_pro.index import TQEIndex
from turboquant_pro.ivf import IVFIndex
from turboquant_pro.sharded_index import ShardedIndex

RNG = np.random.default_rng(3)
X = RNG.standard_normal((2000, 32)).astype(np.float32)


@pytest.fixture(scope="module")
def tqe():
    return TQEIndex.create(X, output_dim=16, bits=4)


@pytest.fixture(scope="module")
def ivf():
    return IVFIndex.create(X, output_dim=16, bits=4, nlist=16)


@pytest.fixture(scope="module")
def sharded(tmp_path_factory):
    out = tmp_path_factory.mktemp("shards")
    return ShardedIndex.create(X, str(out), shard_size=700, output_dim=16, bits=4)


@pytest.mark.parametrize("k", [0, -3])
def test_tqe_refuses_k_below_one(tqe, k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        tqe.search(X[:2], k=k)


@pytest.mark.parametrize("k", [0, -3])
def test_ivf_refuses_k_below_one(ivf, k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        ivf.search(X[:2], k=k, nprobe=4)
    with pytest.raises(ValueError, match="nprobe must be at least 1"):
        ivf.search(X[:2], k=3, nprobe=k)


@pytest.mark.parametrize("k", [0, -3])
def test_sharded_refuses_k_below_one(sharded, k):
    with pytest.raises(ValueError, match="k must be at least 1"):
        sharded.search(X[:2], k=k)


def test_hnsw_refuses_k_below_one():
    tq = TurboQuantPGVector(dim=32, bits=3, seed=42)
    h = CompressedHNSW(tq, M=8, ef_construction=40)
    for i in range(50):
        h.insert(i, X[i])
    with pytest.raises(ValueError, match="k must be at least 1"):
        h.search(X[0], k=0)


def test_tqe_and_ivf_refuse_a_query_of_the_wrong_width(tqe, ivf):
    with pytest.raises(ValueError, match="dimension 31"):
        tqe.search(X[:2, :31], k=3)
    with pytest.raises(ValueError, match="dimension 31"):
        ivf.search(X[:2, :31], k=3, nprobe=4)


def test_ivf_rerank_returns_exact_scores_not_nan(ivf):
    from turboquant_pro.metrics import exact_scores

    ids, sc = ivf.search(X[:3], k=5, nprobe=16, rerank=4)
    assert ids.shape == sc.shape == (3, 5)
    assert np.isfinite(sc).all()
    for i in range(3):
        want = exact_scores(X[i : i + 1], X[ids[i]], ivf._adc._metric)[0]
        np.testing.assert_allclose(sc[i], want, rtol=1e-5)


def test_short_results_pad_the_same_way(tqe, ivf):
    small = TQEIndex.create(X[:20], output_dim=16, bits=4)
    for ids, sc in (small.search(X[:2], k=30), ivf.search(X[:2], k=30, nprobe=1)):
        assert ids.shape == sc.shape == (2, 30)
        assert np.array_equal(ids < 0, np.isnan(sc))
