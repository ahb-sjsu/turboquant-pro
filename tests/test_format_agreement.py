"""The readers agree on the points the spec left open (issue #368): trailers,
non-finite norms, repeated meta keys, array byte order."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import struct
import sys

import numpy as np
import pytest

from turboquant_pro import format as tqf
from turboquant_pro.index import TQEIndex
from turboquant_pro.index_file import IndexCorruptionError, load_meta
from turboquant_pro.pgvector import TurboQuantPGVector
from turboquant_pro.strata_remedies import pack_hubness_trailer, unpack_hubness_trailer

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "tqe1_reader_agree", ROOT / "contrib" / "tqe1_reader.py"
)
reader = importlib.util.module_from_spec(_spec)
sys.modules["tqe1_reader_agree"] = reader
_spec.loader.exec_module(reader)


def _ce(dim=64, bits=3):
    q = TurboQuantPGVector(dim=dim, bits=bits, seed=7)
    v = np.random.default_rng(0).standard_normal(dim).astype(np.float32)
    return q, q.compress_embedding(v)


def test_a_record_with_a_trailer_decodes_as_without_it():
    q, ce = _ce()
    trailer = pack_hubness_trailer(np.array([1.25, 0.5]), k=10)
    plain, tagged = tqf.pack(ce), tqf.pack(ce, trailers=[trailer])
    assert len(tagged) == len(plain) + len(trailer)
    a, _ = tqf.unpack(plain)
    b, _ = tqf.unpack(tagged)
    assert a == b
    np.testing.assert_array_equal(
        reader.decode(reader.read_records(tagged)[0]),
        reader.decode(reader.read_records(plain)[0]),
    )
    ((tid, payload),) = tqf.read_trailers(tagged)
    assert tid == 0x10
    assert payload == trailer[5:-8]
    np.testing.assert_allclose(unpack_hubness_trailer(trailer)["r_k"], [1.25, 0.5])
    assert len(tqf.unpack_batch(tagged + plain)) == 2


@pytest.mark.parametrize(
    "extra", [b"\x00", bytes(12), b"\x10\xff\xff\x00\x00" + bytes(8)]
)
def test_stray_bytes_after_the_codes_are_refused(extra):
    _, ce = _ce()
    rec = bytearray(tqf.pack(ce))
    (codelen,) = struct.unpack_from("<I", rec, 16)
    struct.pack_into("<I", rec, 16, codelen + len(extra))
    bad = bytes(rec) + extra
    with pytest.raises(ValueError, match="trailer"):
        tqf.unpack(bad)
    with pytest.raises(ValueError, match="trailer"):
        reader.read_records(bad)


@pytest.mark.parametrize("norm", [float("nan"), float("inf"), -float("inf"), 1e39])
def test_a_non_finite_norm_is_refused_by_writer_and_readers(norm):
    _, ce = _ce()
    bad_ce = type(ce)(**{**ce.__dict__, "norm": norm})
    with pytest.raises(ValueError, match="norm"):
        tqf.pack(bad_ce)
    if np.isfinite(norm):
        return  # finite in float64 but not in float32: cannot be written to a header
    rec = bytearray(tqf.pack(ce))
    struct.pack_into("<f", rec, 12, norm)
    with pytest.raises(ValueError, match="finite"):
        tqf.unpack(bytes(rec))
    with pytest.raises(ValueError, match="finite"):
        reader.read_records(bytes(rec))


def test_pack_refuses_codes_of_the_wrong_length():
    _, ce = _ce()
    for codes in (ce.packed_bytes[:-1], ce.packed_bytes + b"\x00"):
        with pytest.raises(ValueError, match="packs"):
            tqf.pack(type(ce)(**{**ce.__dict__, "packed_bytes": codes}))


def test_repeated_meta_keys_are_corruption():
    with pytest.raises(IndexCorruptionError, match="repeats"):
        load_meta(b'{"ids_arange_start": 500000, "x": 1, "ids_arange_start": 0}')
    with pytest.raises(IndexCorruptionError, match="repeats"):
        load_meta(b'{"a": {"k": 1, "k": 2}}')
    assert load_meta(b'{"l": [{"k": 1}, {"k": 2}]}')  # same key, different objects


def test_arrays_are_little_endian_on_disk(tmp_path):
    x = np.random.default_rng(0).standard_normal((50, 16)).astype(">f4")
    idx = TQEIndex.create(x, output_dim=8, bits=3)
    p = str(tmp_path / "be.tqe")
    idx.save(p)
    from turboquant_pro.index_file import read_container

    _, sec = read_container(p)
    dtypes = {a["dtype"] for a in json.loads(sec["meta"])["arrays"].values()}
    assert not any(d.startswith(">") for d in dtypes), dtypes
    assert TQEIndex.open(p).n_rows == 50
