# TurboQuant Pro
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""Size checks for arrays that arrive over a wire, made before allocating.

``np.load`` sizes its output from the ``.npy`` header and allocates it before
reading the data, so a few bytes claiming a huge shape allocate gigabytes, and
an ``.npz`` member is decompressed in full before its size can be seen. These
helpers read the header first and refuse an array whose declared size exceeds
the limit or the bytes actually present (issue #371).
"""

from __future__ import annotations

import io
import math
import zipfile

import numpy as np
from numpy.lib import format as npf


def _header(fp) -> tuple[tuple[int, ...], np.dtype]:
    version = npf.read_magic(fp)
    if version == (1, 0):
        shape, _, dtype = npf.read_array_header_1_0(fp)
    elif version in ((2, 0), (3, 0)):
        shape, _, dtype = npf.read_array_header_2_0(fp)
    else:  # pragma: no cover - read_magic refuses other versions
        raise ValueError(f"unsupported .npy version {version}")
    if dtype.hasobject:
        raise ValueError("object arrays are refused")
    return tuple(int(d) for d in shape), dtype


def declared_nbytes(shape: tuple[int, ...], dtype: np.dtype) -> int:
    return math.prod(shape) * dtype.itemsize


def load_npy(buf: bytes, *, max_bytes: int) -> np.ndarray:
    """``np.load`` of one ``.npy`` payload, after checking its declared size
    against ``max_bytes`` and against the bytes present."""
    fp = io.BytesIO(buf)
    try:
        shape, dtype = _header(fp)
    except ValueError as e:
        raise ValueError(f"not a valid .npy payload: {e}") from e
    need = declared_nbytes(shape, dtype)
    if need > max_bytes:
        raise ValueError(f"array of {need} bytes exceeds the limit of {max_bytes}")
    if need > len(buf) - fp.tell():
        raise ValueError(
            f"array header declares {need} bytes; {len(buf) - fp.tell()} present"
        )
    return np.load(io.BytesIO(buf), allow_pickle=False)


def npz_sizes(zf: zipfile.ZipFile) -> dict[str, int]:
    """Declared array bytes of every member of an ``.npz`` (``np.load(...).zip``),
    from the ``.npy`` headers, without decompressing the data."""
    out = {}
    for info in zf.infolist():
        name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
        with zf.open(info) as fp:
            shape, dtype = _header(fp)
        out[name] = declared_nbytes(shape, dtype)
    return out


def check_npz(z, *, max_bytes: int) -> None:
    """Refuse an opened ``np.load`` npz whose arrays declare more than
    ``max_bytes`` in total, before any of them is decompressed."""
    total = sum(npz_sizes(z.zip).values())
    if total > max_bytes:
        raise ValueError(
            f"arrays declare {total} bytes in total, over the limit of {max_bytes}"
        )
