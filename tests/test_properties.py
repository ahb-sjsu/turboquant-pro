"""Property-based tests (Hypothesis) for the byte layouts and the search
contract (issue #376). Each property is checked on many generated inputs,
including the edge sizes that hand-written cases skip: empty, one row, a
length one short of a packing group, a tail block."""

from __future__ import annotations

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from turboquant_pro import packed_codes as P  # noqa: E402
from turboquant_pro.metrics import exact_scores  # noqa: E402

SETTINGS = settings(max_examples=150, deadline=None)


@st.composite
def codes_at_width(draw, max_len=300):
    bits = draw(st.integers(1, 8))
    n = draw(st.integers(0, max_len))
    seed = draw(st.integers(0, 2**32 - 1))
    vals = np.random.default_rng(seed).integers(0, 2**bits, n, dtype=np.int64)
    return bits, vals


@SETTINGS
@given(codes_at_width())
def test_pack_bits_round_trips_at_every_width_and_length(case):
    bits, vals = case
    packed = P.pack_bits(vals, bits)
    assert packed.dtype == np.uint8
    assert packed.size == P.packed_nbytes(vals.size, bits)
    np.testing.assert_array_equal(P.unpack_bits(packed, vals.size, bits), vals)


@SETTINGS
@given(codes_at_width())
def test_pack_bits_is_the_lsb_first_bit_stream(case):
    """The stream is the codes' bits, least significant first, concatenated:
    the layout the TQPW spec and the Rust reader assume."""
    bits, vals = case
    packed = P.pack_bits(vals, bits)
    stream = np.unpackbits(packed, bitorder="little")
    want = ((vals[:, None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(-1)
    np.testing.assert_array_equal(stream[: want.size], want)
    assert not stream[want.size :].any()  # zero padding


@SETTINGS
@given(
    st.sampled_from([1, 2, 4, 8]),
    st.integers(0, 40),
    st.integers(1, 70),
    st.integers(0, 2**32 - 1),
)
def test_pack_rows_round_trips_and_keeps_rows_byte_aligned(slot_bits, n, dim, seed):
    top = 2 ** min(slot_bits, 8)
    codes = np.random.default_rng(seed).integers(0, top, (n, dim), dtype=np.uint8)
    packed = P.pack_rows(codes, slot_bits)
    assert packed.shape == (n, P.packed_cols(dim, slot_bits))
    np.testing.assert_array_equal(P.unpack_rows(packed, dim, slot_bits), codes)
    if n:  # a row packs the same alone as among others
        np.testing.assert_array_equal(P.pack_rows(codes[-1:], slot_bits), packed[-1:])


@SETTINGS
@given(st.integers(0, 100), st.integers(1, 40), st.integers(0, 2**32 - 1))
def test_blocked_layout_round_trips_whole_and_by_row(n, dim, seed):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, (n, dim), dtype=np.uint8)
    blocked = P.pack_blocks(codes)
    assert blocked.size == P.blocked_nbytes(n, dim)
    np.testing.assert_array_equal(P.unpack_blocks(blocked, n, dim), codes)
    if n:
        rows = rng.integers(0, n, min(n, 17))
        np.testing.assert_array_equal(
            P.unpack_blocks(blocked, n, dim, rows=rows), codes[rows]
        )


DIM = 16


@settings(max_examples=40, deadline=None)
@given(
    st.integers(DIM, 120),
    st.integers(1, 15),
    st.sampled_from(["cosine", "inner_product", "l2"]),
    st.integers(0, 2**32 - 1),
)
def test_exact_search_returns_the_exact_top_k(n, k, metric, seed):
    """Search contract: ``k`` is clipped to the corpus, ids are distinct and
    valid, scores are non-increasing, and with every row reranked against the
    originals the result is the exact top-k in the index's metric."""
    from turboquant_pro.index import TQEIndex

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, DIM)).astype(np.float32)
    x *= rng.uniform(0.5, 2.0, (n, 1)).astype(np.float32)
    q = rng.standard_normal((3, DIM)).astype(np.float32)
    idx = TQEIndex.create(x, bits=4, keep_originals=True, metric=metric)
    ids, scores = idx.search(q, k=k, rerank=n, mode="exact")
    kk = min(k, n)
    assert ids.shape[1] >= kk
    exact = exact_scores(q, x, metric)
    for r in range(len(q)):
        got = ids[r][ids[r] >= 0]
        assert len(got) == kk and len(set(got.tolist())) == kk
        assert np.all(np.diff(scores[r][:kk]) <= 1e-6)
        # the k-th exact score is reached (ties may pick either row)
        kth = np.sort(exact[r])[::-1][kk - 1]
        assert np.all(exact[r][got] >= kth - 1e-4 * max(1.0, abs(kth)))


@settings(max_examples=20, deadline=None)
@given(st.integers(1, DIM - 1))
def test_a_corpus_smaller_than_its_dimension_is_refused_by_name(n):
    """The PCA basis needs at least as many rows as dimensions; fewer is a
    clear ValueError, never a degenerate index (found by the property above)."""
    from turboquant_pro.index import TQEIndex

    x = np.random.default_rng(n).standard_normal((n, DIM)).astype(np.float32)
    with pytest.raises(ValueError, match="samples"):
        TQEIndex.create(x, bits=4)
