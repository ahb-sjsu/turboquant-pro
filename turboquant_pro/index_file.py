# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2026 Andrew H. Bond
# MIT License

"""TQIX — the versioned, corruption-checkable section container for a persisted index.

A production index must survive on disk, grow, and be trusted. TQIX is the
low-level substrate for that: a self-describing container of named byte
*sections*, each independently CRC32-checked, behind a fixed magic + version
header. It knows nothing about embeddings — :mod:`turboquant_pro.index` layers
the PCA basis, ADC codes, ids, and tombstones on top as sections.

Layout (little-endian)::

    offset size field
    0      4    magic       b"TQIX"
    4      2    version     uint16   (container format version)
    6      2    n_sections  uint16
    8      4    reserved    uint32   (0)
    12     ..   directory   n_sections x 56-byte entries:
                  32  name    utf-8, null-padded
                  8   offset  uint64 (from file start)
                  8   length  uint64
                  4   crc32   uint32 (of the section bytes)
                  4   flags   uint32 (0)
    ..     ..   section payloads, back to back

Guarantees:

- **Corruption detection.** Every section carries a CRC32; :func:`read_container`
  raises :class:`IndexCorruptionError` on any mismatched or truncated section, so
  a flipped bit is a clean error, never silent bad data.
- **Atomic writes.** :func:`write_container` writes a sibling temp file and
  ``os.replace``s it into place, so a crash mid-write never leaves a torn index.
- **Cheap inspection.** :func:`read_directory` returns the header + section
  table without loading payloads (for ``tqp index info`` and memmap).
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from dataclasses import dataclass

from ._atomic import atomic_open

MAGIC = b"TQIX"

# magic, version, n_sections, reserved
_FIXED = struct.Struct("<4sHHI")
# name(32), offset(u64), length(u64), crc32(u32), flags(u32)
_ENTRY = struct.Struct("<32sQQII")
_NAME_LEN = 32


class IndexCorruptionError(ValueError):
    """A TQIX file failed magic, structural, or CRC validation."""


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"meta repeats the key {k!r}")
        out[k] = v
    return out


def load_meta(blob: bytes) -> dict:
    """A container's ``meta`` section as a dict, or :class:`IndexCorruptionError`.

    A CRC only proves the bytes are what was written; a hostile writer can
    still make them bad UTF-8, bad JSON, JSON nested deep enough to exhaust
    the parser's recursion, or something other than an object (issue #367),
    or repeat a key, which readers would resolve differently (issue #368).
    """
    try:
        meta = json.loads(blob.decode("utf-8"), object_pairs_hook=_unique_keys)
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise IndexCorruptionError(f"meta section is not valid JSON: {e}") from None
    if not isinstance(meta, dict):
        raise IndexCorruptionError("meta section is not a JSON object")
    return meta


@dataclass(frozen=True)
class SectionRef:
    """Where a section lives in the file, without its bytes."""

    name: str
    offset: int
    length: int
    crc32: int


def _encode_name(name: str) -> bytes:
    b = name.encode("utf-8")
    if len(b) > _NAME_LEN:
        raise ValueError(f"section name {name!r} exceeds {_NAME_LEN} bytes")
    return b.ljust(_NAME_LEN, b"\x00")


def write_container(
    path: str,
    version: int,
    sections: list[tuple[str, bytes]],
    magic: bytes = MAGIC,
) -> None:
    """Write ``sections`` (ordered ``(name, bytes)``) to ``path`` atomically.

    ``magic`` names the format the container holds: ``TQIX`` for an index, ``TQPW``
    for packed weights (:mod:`turboquant_pro.packed_weights`); the layout is the same.

    Duplicate section names are rejected. The write goes to a uniquely named
    temporary file beside ``path``, is fsynced and ``os.replace``d into place
    (:mod:`turboquant_pro._atomic`), so readers never observe a partial file.
    """
    if not 0 <= version <= 0xFFFF:
        raise ValueError(f"version {version} out of uint16 range")
    seen: set[str] = set()
    for name, _ in sections:
        if name in seen:
            raise ValueError(f"duplicate section name {name!r}")
        seen.add(name)

    n = len(sections)
    header_size = _FIXED.size + n * _ENTRY.size
    directory = bytearray()
    payload = bytearray()
    offset = header_size
    for name, data in sections:
        crc = zlib.crc32(data) & 0xFFFFFFFF
        directory += _ENTRY.pack(_encode_name(name), offset, len(data), crc, 0)
        payload += data
        offset += len(data)

    with atomic_open(path, "wb") as f:
        f.write(_FIXED.pack(magic, version, n, 0))
        f.write(directory)
        f.write(payload)


def read_directory(path: str, magic: bytes = MAGIC) -> tuple[int, list[SectionRef]]:
    """Return ``(version, [SectionRef, ...])`` without loading section payloads."""
    with open(path, "rb") as f:
        head = f.read(_FIXED.size)
        if len(head) < _FIXED.size:
            raise IndexCorruptionError(f"file too small for a {magic.decode()} header")
        got, version, n, _ = _FIXED.unpack(head)
        if got != magic:
            raise IndexCorruptionError(f"bad magic {got!r}; expected {magic!r}")
        dir_bytes = f.read(n * _ENTRY.size)
        if len(dir_bytes) < n * _ENTRY.size:
            raise IndexCorruptionError("truncated section directory")
    refs = []
    seen: set[str] = set()
    for i in range(n):
        entry = _ENTRY.unpack_from(dir_bytes, i * _ENTRY.size)
        # reserved (header) and flags are written as 0 and ignored on read: a change
        # to how a section is read must change the version, not a flag (FORMATS.md)
        name_b, off, length, crc, _flags = entry
        try:
            name = name_b.rstrip(b"\x00").decode("utf-8")
        except UnicodeDecodeError:
            raise IndexCorruptionError(
                f"section {i} has a name that is not UTF-8: {name_b!r}"
            ) from None
        if name in seen:
            # the writer refuses duplicates; on read one would shadow the other
            raise IndexCorruptionError(f"duplicate section name {name!r}")
        seen.add(name)
        refs.append(SectionRef(name, off, length, crc))
    _check_layout(refs, _FIXED.size + n * _ENTRY.size, os.path.getsize(path))
    return version, refs


def _check_layout(refs: list[SectionRef], header_size: int, file_size: int) -> None:
    """Every section lies after the directory, inside the file, and apart from
    every other. A writer never produces anything else; a reader that trusted a
    hostile directory could be told to read one region thousands of times
    (issue #367) or to map past the end of the file."""
    prev_end, prev_name = header_size, "the section directory"
    for ref in sorted(refs, key=lambda r: (r.offset, r.length)):
        if ref.offset < prev_end:
            raise IndexCorruptionError(
                f"section {ref.name!r} at offset {ref.offset} overlaps {prev_name}"
            )
        end = ref.offset + ref.length
        if end > file_size:
            raise IndexCorruptionError(
                f"section {ref.name!r} runs past end of file "
                f"({end} > {file_size}) — truncated"
            )
        prev_end, prev_name = end, f"section {ref.name!r}"


def verify_sections(
    path: str,
    names: list[str] | None = None,
    magic: bytes = MAGIC,
    chunk: int = 16 << 20,
) -> list[str]:
    """Check the CRC32 of each named section (all when ``names`` is None),
    reading in ``chunk``-byte pieces so a large section is never held in RAM.
    Returns the names checked; raises :class:`IndexCorruptionError` on the
    first mismatch."""
    _, refs = read_directory(path, magic)
    want = None if names is None else set(names)
    done = []
    with open(path, "rb") as f:
        for ref in refs:
            if want is not None and ref.name not in want:
                continue
            f.seek(ref.offset)
            crc, left = 0, ref.length
            while left:
                blob = f.read(min(chunk, left))
                if not blob:
                    raise IndexCorruptionError(
                        f"section {ref.name!r} runs past end of file — truncated"
                    )
                crc = zlib.crc32(blob, crc)
                left -= len(blob)
            if (crc & 0xFFFFFFFF) != ref.crc32:
                raise IndexCorruptionError(
                    f"CRC mismatch in section {ref.name!r} — the index is corrupt"
                )
            done.append(ref.name)
    return done


def read_container(path: str, magic: bytes = MAGIC) -> tuple[int, dict[str, bytes]]:
    """Return ``(version, {name: bytes})``, verifying every section's CRC32.

    Raises :class:`IndexCorruptionError` on bad magic, a truncated file, or any
    section whose bytes do not match its stored CRC.
    """
    version, refs = read_directory(path, magic)
    size = os.path.getsize(path)
    sections: dict[str, bytes] = {}
    with open(path, "rb") as f:
        for ref in refs:
            end = ref.offset + ref.length
            if end > size:
                raise IndexCorruptionError(
                    f"section {ref.name!r} runs past end of file "
                    f"({end} > {size}) — truncated"
                )
            f.seek(ref.offset)
            blob = f.read(ref.length)
            if (zlib.crc32(blob) & 0xFFFFFFFF) != ref.crc32:
                raise IndexCorruptionError(
                    f"CRC mismatch in section {ref.name!r} — the index is corrupt"
                )
            sections[ref.name] = blob
    return version, sections


def read_section(path: str, ref: SectionRef, verify: bool = True) -> bytes:
    """Read one section's bytes by its :class:`SectionRef` (optional CRC check).

    Lets a caller pull just the small sections it needs (e.g. ``meta`` and the
    PCA basis) without loading the large payloads — the memmap-open path reads
    the small sections this way and memory-maps the big ones."""
    size = os.path.getsize(path)
    if ref.offset + ref.length > size:
        raise IndexCorruptionError(
            f"section {ref.name!r} runs past end of file — truncated"
        )
    with open(path, "rb") as f:
        f.seek(ref.offset)
        blob = f.read(ref.length)
    if verify and (zlib.crc32(blob) & 0xFFFFFFFF) != ref.crc32:
        raise IndexCorruptionError(
            f"CRC mismatch in section {ref.name!r} — the index is corrupt"
        )
    return blob
