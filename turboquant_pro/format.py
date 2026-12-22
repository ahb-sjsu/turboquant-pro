"""Versioned, self-describing on-disk/wire format for compressed embeddings.

A compressed embedding is only portable if it carries the parameters needed to
decode it. This module defines **TQE1**, a small self-describing container so a
reader can reconstruct a vector with no out-of-band metadata, and so the format is
stable across versions (a prerequisite for an industry-standard tool).

Layout (little-endian). ``version == 1`` (20-byte header) is the original, used
for the default ``"qr"`` rotation and is byte-identical to prior releases::

    offset size field
    0      4    magic   b"TQE1"
    4      1    version uint8  (== 1)
    5      1    bits    uint8  (2, 3, or 4)
    6      2    dim     uint16 (quantized dimension d')
    8      4    seed    uint32 (rotation seed -> reproduces codebook + rotation)
    12     4    norm    float32 (per-vector L2 norm)
    16     4    codelen uint32 (length of packed code bytes)
    20     ..   codes   `codelen` bytes (bit-packed indices)

``version == 2`` (21-byte header) adds a ``rotation`` byte after ``norm`` so a
reader reconstructs the exact rotation family (e.g. the opt-in Hadamard rotation)
with no out-of-band metadata. It is written only when the rotation is not the
default ``"qr"``, keeping v1 the common on-disk case::

    offset size field
    0      4    magic   b"TQE1"
    4      1    version uint8  (== 2)
    5      1    bits    uint8
    6      2    dim     uint16
    8      4    seed    uint32
    12     4    norm    float32
    16     1    rot     uint8  (0 = qr, 1 = hadamard)
    17     4    codelen uint32
    21     ..   codes   `codelen` bytes

``version == 3`` (22-byte header) adds a ``codebook`` byte after ``rot`` so a
reader decodes the indices against the table they were written with. It is
written only when the codebook is not the default ``"legacy"`` table::

    offset size field
    0      4    magic   b"TQE1"
    4      1    version uint8  (== 3)
    5      1    bits    uint8
    6      2    dim     uint16
    8      4    seed    uint32
    12     4    norm    float32
    16     1    rot     uint8  (0 = qr, 1 = hadamard)
    17     1    cb      uint8  (0 = legacy, 1 = lloyd-max)
    18     4    codelen uint32
    22     ..   codes   `codelen` bytes

``pack_batch`` concatenates records length-prefixed. Forward compatibility:
readers must reject an unknown ``version`` and may ignore trailing bytes after
``codes`` within a record.
"""

from __future__ import annotations

import math
import operator
import struct

from .packed_codes import packed_nbytes
from .pgvector import CompressedEmbedding

MAGIC = b"TQE1"
VERSION = 1  # default "qr" rotation; byte-identical to prior releases
VERSION_ROT = 2  # adds a rotation byte (for non-default rotations)
VERSION_CB = 3  # adds a codebook byte (for non-default codebooks)

# Rotation family <-> on-disk code. Keep in sync with pgvector._ROTATIONS.
_ROTATION_CODE = {"qr": 0, "hadamard": 1}
_ROTATION_NAME = {v: k for k, v in _ROTATION_CODE.items()}

# Codebook <-> on-disk code. See turboquant_pro.codebooks.
_CODEBOOK_CODE = {"legacy": 0, "lloyd-max": 1}
_CODEBOOK_NAME = {v: k for k, v in _CODEBOOK_CODE.items()}

# v1: magic, version, bits, dim, seed, norm, codelen
_HEADER = struct.Struct("<4sBBHIfI")
# v2: magic, version, bits, dim, seed, norm, rotation, codelen
_HEADER_V2 = struct.Struct("<4sBBHIfBI")
# v3: magic, version, bits, dim, seed, norm, rotation, codebook, codelen
_HEADER_V3 = struct.Struct("<4sBBHIfBBI")
HEADER_SIZE = _HEADER.size  # 20 (v1)
HEADER_SIZE_V2 = _HEADER_V2.size  # 21 (v2)
HEADER_SIZE_V3 = _HEADER_V3.size  # 22 (v3)

# Smallest header we must read before we can learn the version.
_MIN_HEADER = HEADER_SIZE


def _header_size(version: int) -> int:
    if version == VERSION:
        return HEADER_SIZE
    if version == VERSION_ROT:
        return HEADER_SIZE_V2
    if version == VERSION_CB:
        return HEADER_SIZE_V3
    raise ValueError(f"unsupported TQE format version {version}")


_VALID_BITS = (2, 3, 4)
_F32_MAX = 3.4028234663852886e38

#: A trailer: ``id u8, payload_len u32 LE, payload, first 8 bytes of
#: SHA-256(id || payload)``. Trailers fill a record's code block after the codes
#: (FORMAT_SPEC, "Trailers"); ``strata_remedies.pack_hubness_trailer`` writes one.
_TRAILER_HEAD = struct.Struct("<BI")
TRAILER_OVERHEAD = _TRAILER_HEAD.size + 8


def parse_trailers(area: bytes) -> list[tuple[int, bytes]]:
    """Split a record's trailer area into ``(id, payload)`` pairs.

    The area must be whole trailers back to back; stray or overrunning bytes
    raise ``ValueError``. Digests are checked by whoever interprets a trailer;
    a reader that does not know an id skips it.
    """
    out = []
    off = 0
    area = bytes(area)
    while off < len(area):
        rest = len(area) - off
        if rest < TRAILER_OVERHEAD:
            raise ValueError(f"malformed trailer area: {rest} stray bytes at {off}")
        tid, plen = _TRAILER_HEAD.unpack_from(area, off)
        if TRAILER_OVERHEAD + plen > rest:
            raise ValueError(
                f"malformed trailer area: trailer at {off} declares {plen} payload "
                "bytes; too few remain"
            )
        start = off + _TRAILER_HEAD.size
        out.append((tid, area[start : start + plen]))
        off += TRAILER_OVERHEAD + plen
    return out


def read_trailers(buf: bytes) -> list[tuple[int, bytes]]:
    """The ``(id, payload)`` trailers of the TQE record at the start of ``buf``
    (``unpack`` checks them and drops them)."""
    ce, _ = unpack(buf)
    hsize = _header_size(buf[4])
    start = hsize + packed_nbytes(ce.dim, ce.bits)
    return parse_trailers(buf[start : record_size(buf)])


_MAX_SEED = 0xFFFFFFFF  # the header's seed field is a uint32


def _record_seed(seed: object) -> int:
    """The seed as a record stores it, or ``ValueError`` if it does not fit.

    Truncating it to 32 bits would store a different seed from the one the rotation
    was drawn with, and the record would decode to a different vector, silently.
    """
    s = operator.index(seed)
    if not 0 <= s <= _MAX_SEED:
        raise ValueError(
            f"seed {s} does not fit the record's uint32 seed field (0 to {_MAX_SEED}); "
            "a record written with it would decode against a different rotation. "
            "Build the quantizer with a seed in that range."
        )
    return s


def pack(
    ce: CompressedEmbedding,
    seed: int | None = None,
    trailers: tuple[bytes, ...] | list[bytes] = (),
) -> bytes:
    """Serialize a :class:`CompressedEmbedding` to a self-describing TQE record.

    The decode seed is taken from ``ce.seed`` by default so the stored seed can
    never drift from the record it describes; a wrong seed silently decodes to a
    different vector, so it must travel *with* the object, not out-of-band. Pass
    ``seed`` only to deliberately override the record's own seed.

    Writes the 20-byte v1 header for the default ``"qr"`` rotation (byte-identical
    to prior releases), the 21-byte v2 header (with a rotation byte) for another
    rotation, and the 22-byte v3 header (rotation + codebook bytes) whenever the
    codebook is not ``"legacy"``.

    ``trailers`` are whole trailers (each as ``strata_remedies``
    writes one), appended after the codes inside the record's ``codelen``.
    The norm must be finite and the codes exactly ``packed_nbytes(dim, bits)``
    bytes: anything else would be a record readers must reject (issue #368).
    """
    seed = _record_seed(getattr(ce, "seed", 42) if seed is None else seed)
    if int(ce.bits) not in _VALID_BITS:
        raise ValueError(f"unsupported bits {ce.bits!r}; expected one of {_VALID_BITS}")
    codes = bytes(ce.packed_bytes)
    if not 1 <= int(ce.dim) <= 0xFFFF:
        raise ValueError(f"dim must be 1 to 65535, got {ce.dim}")
    need = packed_nbytes(int(ce.dim), int(ce.bits))
    if len(codes) != need:
        raise ValueError(
            f"codes are {len(codes)} bytes; dim={ce.dim} at {ce.bits} bits packs "
            f"to {need}"
        )
    if not math.isfinite(float(ce.norm)) or abs(float(ce.norm)) > _F32_MAX:
        raise ValueError(f"norm must be a finite float32, got {ce.norm!r}")
    for t in trailers:
        if len(parse_trailers(t)) != 1:
            raise ValueError("each trailer must be exactly one whole trailer")
    codes += b"".join(bytes(t) for t in trailers)
    rotation = getattr(ce, "rotation", "qr")
    if rotation not in _ROTATION_CODE:
        raise ValueError(f"unknown rotation {rotation!r}")
    codebook = getattr(ce, "codebook", "legacy")
    if codebook not in _CODEBOOK_CODE:
        if str(codebook).startswith("learned:"):
            raise ValueError(
                f"codebook {codebook!r} is a learned table, which TQE1 cannot "
                "store; a reader would decode the record with another table. "
                "Keep learned-codebook records in memory, or use the "
                "'lloyd-max' codebook, which TQE1 names."
            )
        raise ValueError(f"unknown codebook {codebook!r}")
    if codebook != "legacy":
        return (
            _HEADER_V3.pack(
                MAGIC,
                VERSION_CB,
                int(ce.bits),
                int(ce.dim),
                seed,
                float(ce.norm),
                _ROTATION_CODE[rotation],
                _CODEBOOK_CODE[codebook],
                len(codes),
            )
            + codes
        )
    if rotation == "qr":
        return (
            _HEADER.pack(
                MAGIC,
                VERSION,
                int(ce.bits),
                int(ce.dim),
                seed,
                float(ce.norm),
                len(codes),
            )
            + codes
        )
    return (
        _HEADER_V2.pack(
            MAGIC,
            VERSION_ROT,
            int(ce.bits),
            int(ce.dim),
            seed,
            float(ce.norm),
            _ROTATION_CODE[rotation],
            len(codes),
        )
        + codes
    )


def unpack(buf: bytes) -> tuple[CompressedEmbedding, int]:
    """Parse one TQE record. Returns ``(CompressedEmbedding, seed)``.

    The returned embedding's ``rotation`` and ``codebook`` fields reflect the
    stored values (``"qr"`` and ``"legacy"`` for v1 records; ``"legacy"`` for v2),
    so decode is fully self-describing.
    Raises ``ValueError`` on bad magic, unsupported version, or truncation.
    """
    if len(buf) < _MIN_HEADER:
        raise ValueError("buffer too small for a TQE header")
    magic = buf[:4]
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}; expected {MAGIC!r}")
    version = buf[4]
    if version == VERSION:
        _, _, bits, dim, seed, norm, codelen = _HEADER.unpack(buf[:HEADER_SIZE])
        rotation = "qr"
        codebook = "legacy"
        hsize = HEADER_SIZE
    elif version == VERSION_ROT:
        if len(buf) < HEADER_SIZE_V2:
            raise ValueError("buffer too small for a TQE v2 header")
        _, _, bits, dim, seed, norm, rot, codelen = _HEADER_V2.unpack(
            buf[:HEADER_SIZE_V2]
        )
        if rot not in _ROTATION_NAME:
            raise ValueError(f"unknown rotation code {rot}")
        rotation = _ROTATION_NAME[rot]
        codebook = "legacy"
        hsize = HEADER_SIZE_V2
    elif version == VERSION_CB:
        if len(buf) < HEADER_SIZE_V3:
            raise ValueError("buffer too small for a TQE v3 header")
        _, _, bits, dim, seed, norm, rot, cb, codelen = _HEADER_V3.unpack(
            buf[:HEADER_SIZE_V3]
        )
        if rot not in _ROTATION_NAME:
            raise ValueError(f"unknown rotation code {rot}")
        if cb not in _CODEBOOK_NAME:
            raise ValueError(f"unknown codebook code {cb}")
        rotation = _ROTATION_NAME[rot]
        codebook = _CODEBOOK_NAME[cb]
        hsize = HEADER_SIZE_V3
    else:
        raise ValueError(f"unsupported TQE format version {version}")
    if bits not in _VALID_BITS:
        raise ValueError(f"unsupported bits {bits}; expected one of {_VALID_BITS}")
    if dim < 1:
        raise ValueError("TQE record has dim 0")
    need = packed_nbytes(dim, bits)
    if codelen < need:
        raise ValueError(
            f"TQE record's code block is {codelen} bytes; dim={dim} at {bits} "
            f"bits needs {need}"
        )
    end = hsize + codelen
    if len(buf) < end:
        raise ValueError("truncated TQE record (codes shorter than codelen)")
    if not math.isfinite(norm):
        raise ValueError(f"TQE record norm is {norm}, not finite (corrupt record)")
    parse_trailers(buf[hsize + need : end])  # whole trailers, or corrupt
    ce = CompressedEmbedding(
        packed_bytes=bytes(buf[hsize : hsize + need]),
        norm=norm,
        dim=dim,
        bits=bits,
        rotation=rotation,
        seed=seed,
        codebook=codebook,
    )
    return ce, seed


def record_size(buf: bytes, offset: int = 0) -> int:
    """Total byte length of the TQE record beginning at ``offset``."""
    if len(buf) < offset + _MIN_HEADER:
        raise ValueError("buffer too small for a TQE header")
    version = buf[offset + 4]
    hsize = _header_size(version)
    if len(buf) < offset + hsize:
        raise ValueError("buffer too small for the TQE header of this version")
    codelen = struct.unpack_from("<I", buf, offset + hsize - 4)[0]
    return hsize + codelen


def pack_batch(embeddings: list[CompressedEmbedding], seed: int | None = None) -> bytes:
    """Serialize many embeddings as back-to-back TQE records.

    Each record's seed is taken from its own ``ce.seed`` unless ``seed`` overrides.
    """
    return b"".join(pack(ce, seed) for ce in embeddings)


def unpack_batch(buf: bytes) -> list[CompressedEmbedding]:
    """Parse a concatenation of TQE records produced by :func:`pack_batch`."""
    out: list[CompressedEmbedding] = []
    off = 0
    n = len(buf)
    while off < n:
        size = record_size(buf, off)
        ce, _ = unpack(buf[off : off + size])
        out.append(ce)
        off += size
    return out
