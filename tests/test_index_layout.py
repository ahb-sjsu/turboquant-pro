"""Layout, shape and streaming CRC checks on TQIX containers (issues #350, #367).

A memory-mapped open read no CRC and trusted the declared shapes, and a
directory whose sections overlapped could make a reader allocate many times the
file's size."""

import numpy as np
import pytest

from turboquant_pro.index_file import IndexCorruptionError, read_container


def _flip_section(path, name, step=7):
    from turboquant_pro.index_file import read_directory

    ref = {r.name: r for r in read_directory(path)[1]}[name]
    b = bytearray(open(path, "rb").read())
    for i in range(ref.offset, ref.offset + ref.length, step):
        b[i] ^= 0xFF
    open(path, "wb").write(bytes(b))


def _built(tmp_path, n=3000, d=32):
    from turboquant_pro.index import TQEIndex

    X = np.random.default_rng(0).standard_normal((n, d)).astype(np.float32)
    path = str(tmp_path / "a.tqe")
    TQEIndex.create(X, bits=4, keep_originals=False).save(path)
    return X, path


def test_mmap_open_with_verify_catches_flipped_codes(tmp_path):
    from turboquant_pro.index import TQEIndex

    _, path = _built(tmp_path)
    _flip_section(path, "codes")
    TQEIndex.open(path, mmap=True)  # layout and shapes still fine
    with pytest.raises(IndexCorruptionError, match="codes"):
        TQEIndex.open(path, mmap=True, verify=True)
    with pytest.raises(IndexCorruptionError, match="codes"):
        TQEIndex.open(path)


def test_verify_sections_reads_in_chunks(tmp_path):
    from turboquant_pro.index_file import verify_sections

    _, path = _built(tmp_path)
    names = verify_sections(path, chunk=1000)
    assert "codes" in names and "meta" in names
    _flip_section(path, "cnorm")
    with pytest.raises(IndexCorruptionError, match="cnorm"):
        verify_sections(path, chunk=1000)


def test_tqp_index_verify_command(tmp_path, capsys):
    from turboquant_pro.cli import main

    _, path = _built(tmp_path)
    assert main(["index", "verify", path]) == 0
    _flip_section(path, "codes")
    assert main(["index", "verify", path]) == 1
    assert "CORRUPT" in capsys.readouterr().out


def test_overlapping_sections_are_refused_before_any_read(tmp_path):
    import struct
    import zlib

    payload = b"\0" * (1 << 16)
    n = 500
    header = 12 + n * 56
    crc = zlib.crc32(payload)
    directory = b"".join(
        struct.pack("<32sQQII", f"s{i}".encode(), header, len(payload), crc, 0)
        for i in range(n)
    )
    path = tmp_path / "bomb.tqe"
    path.write_bytes(struct.pack("<4sHHI", b"TQIX", 3, n, 0) + directory + payload)
    with pytest.raises(IndexCorruptionError, match="overlaps"):
        read_container(str(path))


def test_a_section_starting_inside_the_directory_is_refused(tmp_path):
    import struct
    import zlib

    blob = b"x" * 10
    path = tmp_path / "d.tqe"
    path.write_bytes(
        struct.pack("<4sHHI", b"TQIX", 3, 1, 0)
        + struct.pack("<32sQQII", b"a", 0, len(blob), zlib.crc32(blob), 0)
        + blob
    )
    with pytest.raises(IndexCorruptionError, match="overlaps the section directory"):
        read_container(str(path))


def test_mmap_open_refuses_a_shape_that_does_not_fill_its_section(tmp_path):
    import json

    from turboquant_pro.index import TQEIndex
    from turboquant_pro.index_file import write_container

    X, path = _built(tmp_path)
    version, sections = read_container(path)
    meta = json.loads(sections["meta"])
    meta["arrays"]["cnorm"]["shape"] = [len(X) * 2]
    sections["meta"] = json.dumps(meta).encode()
    write_container(path, version, list(sections.items()))
    with pytest.raises(IndexCorruptionError, match="cnorm"):
        TQEIndex.open(path, mmap=True)
    with pytest.raises(IndexCorruptionError, match="cnorm"):
        TQEIndex.open(path)
