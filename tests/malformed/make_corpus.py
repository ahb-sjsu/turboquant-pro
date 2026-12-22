"""Malformed turboquant-pro files: every reader must refuse each one, cleanly.

    python tests/malformed/make_corpus.py OUT_DIR

writes the files and ``OUT_DIR/manifest.json``: ``{name: {"kind", "stage",
"why"}}``. ``kind`` is ``tqe``, ``tqix`` or ``tqhnsw``. ``stage`` says where the
file must be refused: ``parse`` (every reader, before decoding anything) or
``decode`` (a parser may accept it; decoding must refuse it).

"Cleanly" means a format error: ``ValueError`` (``IndexCorruptionError`` is
one) in Python, an ``Err`` and exit status 1 in Rust; never a crash, a huge
allocation, a recursion error or minutes of work. Read by
``tests/test_malformed_corpus.py`` (the Python readers) and
``rust/tqformat/tests/malformed.rs`` (the Rust reader, from the rust-reader
workflow). Issue #367; FORMAT_SPEC "Conformance".
"""

from __future__ import annotations

import json
import os
import struct
import sys
import zlib

import numpy as np

V3 = struct.Struct(
    "<4sBBHIfBBI"
)  # magic, version, bits, dim, seed, norm, rot, cb, codelen


def _tqe(dim, bits=3, seed=1, rot=0, cb=0, codelen=None, version=3, magic=b"TQE1"):
    g = 8 // np.gcd(8, bits)
    need = -(-dim // g) * (g * bits // 8)
    n = need if codelen is None else codelen
    return V3.pack(magic, version, bits, dim, seed, 1.0, rot, cb, n) + bytes(need)[:n]


def _container(sections, magic=b"TQIX", version=3):
    """A TQIX container, laid out as index_file.write_container lays it out."""
    head = 12 + 56 * len(sections)
    out, off, body = [struct.pack("<4sHHI", magic, version, len(sections), 0)], head, []
    for name, blob in sections:
        out.append(
            struct.pack("<32sQQII", name.encode(), off, len(blob), zlib.crc32(blob), 0)
        )
        body.append(blob)
        off += len(blob)
    return b"".join(out + body)


def _real_index(tmp):
    from turboquant_pro.index import TQEIndex
    from turboquant_pro.index_file import read_container

    x = np.random.default_rng(0).standard_normal((64, 32)).astype(np.float32)
    path = os.path.join(tmp, "_valid.tqix")
    TQEIndex.create(x, output_dim=16, bits=3, seed=5, keep_originals=False).save(path)
    _, sections = read_container(path)
    os.remove(path)
    return list(sections.items())


def _with_meta(sections, meta: bytes):
    return _container([(n, meta if n == "meta" else b) for n, b in sections])


def _meta_edit(sections, **over):
    meta = json.loads(dict(sections)["meta"])
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(meta.get(k), dict):
            meta[k] = {**meta[k], **v}
        else:
            meta[k] = v
    return _with_meta(sections, json.dumps(meta).encode())


def _hnsw(tmp):
    from turboquant_pro.hnsw import CompressedHNSW
    from turboquant_pro.pgvector import TurboQuantPGVector

    tq = TurboQuantPGVector(dim=32, bits=3, seed=5)
    h = CompressedHNSW(tq, M=4, ef_construction=20)
    for i, v in enumerate(np.random.default_rng(1).standard_normal((30, 32))):
        h.insert(i, v.astype(np.float32))
    path = os.path.join(tmp, "_valid.tqhnsw")
    h.save(path)
    with open(path, "rb") as f:
        raw = f.read()
    os.remove(path)
    return raw


def build(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    files: dict[str, tuple[bytes, str, str, str]] = {}

    def add(name, blob, kind, stage, why):
        files[name] = (blob, kind, stage, why)

    good = _tqe(64)
    add("tqe_bad_magic.tqe", b"TQE9" + good[4:], "tqe", "parse", "magic")
    add("tqe_bad_version.tqe", _tqe(64, version=9), "tqe", "parse", "unknown version")
    add(
        "tqe_bad_bits.tqe",
        V3.pack(b"TQE1", 3, 7, 64, 1, 1.0, 0, 0, 56) + bytes(56),
        "tqe",
        "parse",
        "bits 7",
    )
    add("tqe_unknown_rotation.tqe", _tqe(64, rot=9), "tqe", "parse", "rotation code 9")
    add("tqe_unknown_codebook.tqe", _tqe(64, cb=9), "tqe", "parse", "codebook code 9")
    add("tqe_truncated.tqe", good[:-1], "tqe", "parse", "codes shorter than codelen")
    add("tqe_header_only.tqe", good[:10], "tqe", "parse", "header cut short")
    add("tqe_dim0.tqe", _tqe(0), "tqe", "parse", "dim 0")
    add(
        "tqe_short_codes_d4096.tqe",
        _tqe(4096, codelen=0),
        "tqe",
        "parse",
        "a 4096-dim record with no codes: refused before any rotation is derived",
    )
    nan = bytearray(good)
    nan[12:16] = struct.pack("<f", float("nan"))
    add("tqe_nan_norm.tqe", bytes(nan), "tqe", "parse", "norm is NaN (#368)")
    stray = bytearray(good)
    stray[18:22] = struct.pack("<I", len(good) - 22 + 5)  # codelen covers 5 more
    add(
        "tqe_stray_trailer_bytes.tqe",
        bytes(stray) + bytes(5),
        "tqe",
        "parse",
        "5 bytes after the codes that are not a whole trailer (#368)",
    )
    add(
        "tqe_many_seeds_d4096.tqe",
        b"".join(_tqe(4096, seed=s) for s in range(10)),
        "tqe",
        "decode",
        "ten 4096-dim dense QR rotations: over the rotation budget",
    )

    secs = _real_index(out_dir)
    region = bytes(64 << 10)
    n = 2000
    head = 12 + 56 * n
    bomb = [struct.pack("<4sHHI", b"TQIX", 3, n, 0)]
    bomb += [
        struct.pack(
            "<32sQQII", f"s{i}".encode(), head, len(region), zlib.crc32(region), 0
        )
        for i in range(n)
    ]
    add(
        "tqix_overlap_bomb.tqix",
        b"".join(bomb) + region,
        "tqix",
        "parse",
        "2,000 sections naming one region (the red-team bomb at 1/30 scale)",
    )
    inside = bytearray(_container(secs))
    inside[12 + 32 : 12 + 40] = struct.pack("<Q", 4)
    add(
        "tqix_section_in_directory.tqix",
        bytes(inside),
        "tqix",
        "parse",
        "a section starting inside the header",
    )
    full = _container(secs)
    add(
        "tqix_truncated.tqix",
        full[: len(full) - 7],
        "tqix",
        "parse",
        "past end of file",
    )
    add(
        "tqix_meta_deep_json.tqix",
        _with_meta(secs, b"[" * 100_000 + b"]" * 100_000),
        "tqix",
        "parse",
        "CRC-valid meta nested 100,000 deep",
    )
    add(
        "tqix_meta_not_object.tqix",
        _with_meta(secs, b"[1, 2]"),
        "tqix",
        "parse",
        "meta is a list",
    )
    add(
        "tqix_meta_bad_utf8.tqix",
        _with_meta(secs, b"\xff\xfe{"),
        "tqix",
        "parse",
        "meta is not UTF-8",
    )
    add(
        "tqix_meta_empty_object.tqix",
        _with_meta(secs, b"{}"),
        "tqix",
        "parse",
        "meta names nothing",
    )
    add(
        "tqix_shape_overflow.tqix",
        _meta_edit(secs, arrays={"codes": {"dtype": "uint8", "shape": [2**40, 2**40]}}),
        "tqix",
        "parse",
        "a declared shape whose byte size overflows 64 bits",
    )
    meta = dict(secs)["meta"]
    dup = b'{"n_rows": 0, ' + meta[1:]
    add(
        "tqix_meta_duplicate_key.tqix",
        _with_meta(secs, dup),
        "tqix",
        "parse",
        "meta repeats n_rows: first-wins and last-wins readers disagree (#368)",
    )
    m = json.loads(meta)
    name = next(n for n, a in m["arrays"].items() if a["dtype"] == "<f4")
    add(
        "tqix_big_endian_dtype.tqix",
        _meta_edit(secs, arrays={name: {**m["arrays"][name], "dtype": ">f4"}}),
        "tqix",
        "parse",
        "a big-endian array dtype (#368)",
    )
    add(
        "tqix_n_rows_lie.tqix",
        _meta_edit(secs, n_rows=2**40),
        "tqix",
        "parse",
        "n_rows far beyond the codes section",
    )

    h = _hnsw(out_dir)
    add("tqhnsw_truncated.tqhnsw", h[: len(h) // 2], "tqhnsw", "parse", "cut in half")
    add("tqhnsw_bad_magic.tqhnsw", b"TQHNSW99" + h[8:], "tqhnsw", "parse", "magic")

    manifest = {}
    for name, (blob, kind, stage, why) in files.items():
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(blob)
        manifest[name] = {"kind": kind, "stage": stage, "why": why}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_corpus.py OUT_DIR")
    print(f"wrote {len(build(sys.argv[1]))} malformed files to {sys.argv[1]}")
