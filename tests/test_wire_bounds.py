"""Requests and blobs off the wire are bounded before anything is allocated
or decompressed (issue #371)."""

from __future__ import annotations

import io
import json
import struct
import zipfile

import numpy as np
import pytest

from turboquant_pro import _wire
from turboquant_pro.distributed import decode_request, encode_request


def _npy_header_only(shape, dtype="<f4"):
    """A .npy header claiming ``shape`` with no data after it."""
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf, {"descr": dtype, "fortran_order": False, "shape": shape}
    )
    return buf.getvalue()  # the writer emits the magic itself


def test_a_valid_request_round_trips():
    q = np.ones((3, 8), np.float32)
    h, got = decode_request(encode_request(q, 5, nprobe=4, workers=2, rerank=3))
    assert h["k"] == 5 and h["nprobe"] == 4 and h["workers"] == 2
    np.testing.assert_array_equal(got, q)


@pytest.mark.parametrize(
    "over",
    [
        {"k": 0},
        {"k": 10**9},
        {"k": "10"},
        {"k": True},
        {"workers": 10**6},
        {"nprobe": -1},
        {"rerank": 10**7},
        {"radius_scale": float("inf")},
    ],
)
def test_parameters_out_of_bounds_are_refused(over):
    blob = encode_request(np.ones((1, 4), np.float32), 5)
    hlen = struct.unpack("<I", blob[:4])[0]
    h = {**json.loads(blob[4 : 4 + hlen]), **over}
    hb = json.dumps(h).encode()
    with pytest.raises(ValueError):
        decode_request(struct.pack("<I", len(hb)) + hb + blob[4 + hlen :])


def test_a_huge_declared_query_array_is_refused_before_allocation():
    hb = json.dumps({"k": 5}).encode()
    bomb = _npy_header_only((1 << 30, 1 << 10))
    with pytest.raises(ValueError, match="exceeds the limit"):
        decode_request(struct.pack("<I", len(hb)) + hb + bomb)


def test_a_header_claiming_more_than_is_present_is_refused():
    with pytest.raises(ValueError, match="present"):
        _wire.load_npy(_npy_header_only((1000, 8)), max_bytes=1 << 20)


def test_header_length_beyond_the_blob_is_refused():
    with pytest.raises(ValueError, match="out of bounds"):
        decode_request(struct.pack("<I", 1 << 30) + b"{}")


def test_npz_sizes_come_from_headers_without_decompressing():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.npy", _npy_header_only((1 << 20, 1 << 10)))
    with np.load(io.BytesIO(buf.getvalue()), allow_pickle=False) as z:
        with pytest.raises(ValueError, match="over the limit"):
            _wire.check_npz(z, max_bytes=1 << 20)


def test_vllm_blob_bomb_is_refused_before_decompression():
    pytest.importorskip("turboquant_pro.connectors.vllm_v1")
    from turboquant_pro.connectors.vllm_v1 import _rec_from_blob

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("__header__.npy", _npy_header_only((4,), "|u1") + b"{}  ")
        # 1 GiB of zeros declared; a few KiB compressed.
        zf.writestr("k.codes.npy", _npy_header_only((1 << 30,), "|u1"))
    with pytest.raises(ValueError, match="over the limit"):
        _rec_from_blob(buf.getvalue(), max_bytes=1 << 20)


def test_autotune_sampler_raises_instead_of_exiting(monkeypatch):
    import builtins

    from turboquant_pro import autotune

    real = builtins.__import__

    def no_psycopg2(name, *a, **k):
        if name == "psycopg2":
            raise ImportError("no psycopg2")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_psycopg2)
    with pytest.raises(ImportError, match="psycopg2"):
        autotune.sample_embeddings("postgresql://x", "t", "embedding", 10)


def test_autotune_refuses_injected_names():
    pytest.importorskip("psycopg2")
    from turboquant_pro import autotune

    with pytest.raises(ValueError):
        autotune.sample_embeddings("postgresql://x", "t; DROP TABLE x", "e", 10)


def test_replay_help_warns_that_it_runs_shell_commands(capsys):
    from turboquant_pro.cli import main

    with pytest.raises(SystemExit):
        main(["replay", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "runs its author's code" in out
