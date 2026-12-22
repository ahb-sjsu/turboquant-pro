# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License
#
# Algorithm: TurboQuant (Zandieh, Daliri, Hadian, Mirrokni; ICLR 2026; arXiv:2504.19874)
# -- random rotation + Lloyd-Max scalar quantization; builds on PolarQuant
# (arXiv:2502.02617) and QJL (arXiv:2406.03482). Adapted from Theory Radar.

"""
TurboQuant KV cache compression for LLM inference.

Reduces KV cache memory by ~5.1x (3-bit) to ~7.9x (2-bit) with
bit-packing, enabling longer context windows on VRAM-constrained GPUs
such as the Quadro GV100 (32 GB, Volta / compute 7.0).

Algorithm overview:

  1. Random rotation Pi maps each head-dim vector so that its energy is
     spread across coordinates, which are then approximately i.i.d.
     Gaussian. For head_dim <= 4096 Pi is the Q factor of the QR
     decomposition of a Gaussian matrix. (Without a sign correction this
     is not exactly Haar-distributed, but the per-coordinate quantization
     error does not depend on that sign pattern.) For head_dim > 4096 Pi is
     a randomized Hadamard rotation in O(d log d), described in
     ``_TwoWindowHadamard``.
  2. A fixed scalar quantizer maps each rotated coordinate to a *b*-bit
     index using precomputed centroids for N(0, 1/sqrt(d)): the legacy
     table by default, or the exact Lloyd-Max table (``codebook=
     "lloyd-max"``); see turboquant_pro.codebooks.
  3. Bit-pack indices (8 x 3-bit = 3 bytes) + per-vector L2 norm.

The key difference from beam-search quantization is that KV cache
compression must preserve attention-pattern accuracy (cosine similarity
of key/query dot products), not just candidate rankings.  Empirically,
3-bit quantization yields cosine similarity > 0.99 for head_dim >= 64.

Target model dimensions (Gemma 4 27B):
  - n_heads=16, n_kv_heads=16, head_dim=256
  - 8K context at fp16: ~2.0 GB KV cache -> ~340 MB at 3-bit (packed)

Provides three main components:
  - ``TurboQuantKV``: stateless compress/decompress with optional bit-packing
  - ``TurboQuantKVCache``: streaming KV cache with hot/cold tiered storage
  - CuPy CUDA RawKernels for GPU-accelerated bit-packing (optional)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from . import _cupy
from ._cupy import cp
from .codebooks import LEGACY, check_codebook
from .codebooks import codebook as _codebook_table
from .cuda_kernels import (
    cuda_device_available,
    get_gpu_kernel,
    gpu_batch_quantize,
    gpu_batch_rotate_quantize,
)
from .packed_codes import pack_bits, unpack_bits

logger = logging.getLogger(__name__)


# Bit widths the packers (CPU stream packer and the CUDA kernels) support.
_PACK_BITS = (2, 3, 4)


def _fwht_xp(a, xp):
    """Unnormalized fast Walsh-Hadamard transform along the last axis.

    Works for NumPy and CuPy arrays (``xp`` is the array module). The last
    dimension must be a power of two. Returns ``a @ H`` with ``H @ H = d I``.
    """
    shape = a.shape
    d = shape[-1]
    out = xp.ascontiguousarray(a, dtype=xp.float32).reshape(-1, d)
    n = out.shape[0]
    h = 1
    while h < d:
        out = out.reshape(n, d // (2 * h), 2, h)
        x = out[:, :, 0, :]
        y = out[:, :, 1, :]
        out = xp.stack((x + y, x - y), axis=2).reshape(n, d)
        h *= 2
    return out.reshape(shape)


class _TwoWindowHadamard:
    """Randomized Hadamard rotation for any dimension, applied in O(d log d).

    With ``m`` the largest power of two not above ``d``, the rotation is

        x -> random signs -> random permutation
          -> Hadamard on the first m coordinates, [0, m)
          -> random signs -> random permutation within [d - m, d)
          -> Hadamard on the last m coordinates, [d - m, d).

    Every step is orthogonal, so the composite is orthogonal and its inverse
    runs the steps backwards. Because ``m > d / 2`` the two windows together
    cover every coordinate, and the tail ``[m, d)`` that the first window
    misses always lies inside the second. The fresh signs and the permutation
    inside the second window break the block structure that a Hadamard output
    would otherwise carry into the second transform (for example at
    ``d = 6144``, where a second plain Hadamard would re-concentrate energy).
    When ``d`` is a power of two only the first window is used, which is the
    standard randomized Hadamard transform. This replaces the sign flip plus
    permutation used for large dimensions before, which leaves every
    coordinate's magnitude unchanged and so spreads no energy at all.
    """

    def __init__(self, d: int, rng: np.random.Generator, xp) -> None:
        self.d = d
        self.m = 1 << (d.bit_length() - 1)
        self.two = self.m != d
        self.lo = d - self.m  # start of the second window
        self.scale = np.float32(1.0 / math.sqrt(self.m))
        s1 = rng.choice([-1.0, 1.0], size=d).astype(np.float32)
        p1 = rng.permutation(d)
        s2 = rng.choice([-1.0, 1.0], size=d).astype(np.float32)
        q2 = rng.permutation(self.m)  # acts inside [lo, d) only
        self.s1, self.s2 = xp.asarray(s1), xp.asarray(s2)
        self.p1, self.q2 = xp.asarray(p1), xp.asarray(q2)
        self.ip1, self.iq2 = xp.argsort(self.p1), xp.argsort(self.q2)
        self.xp = xp

    def _hadamard_on(self, x, start: int, perm=None):
        """Apply (optionally permute, then) the scaled Hadamard on [start, start+m)."""
        xp = self.xp
        win = x[..., start : start + self.m]
        if perm is not None:
            win = win[..., perm]
        win = _fwht_xp(win, xp) * self.scale
        return xp.concatenate((x[..., :start], win, x[..., start + self.m :]), axis=-1)

    def rotate(self, x):
        x = (x * self.s1)[..., self.p1]
        x = self._hadamard_on(x, 0)
        if self.two:
            x = self._hadamard_on(x * self.s2, self.lo, self.q2)
        return x

    def unrotate(self, y):
        xp = self.xp
        if self.two:
            # H / sqrt(m) is symmetric and orthogonal, so it is its own inverse.
            win = _fwht_xp(y[..., self.lo :], xp) * self.scale
            win = win[..., self.iq2]
            y = xp.concatenate((y[..., : self.lo], win), axis=-1) * self.s2
        y = self._hadamard_on(y, 0)
        return y[..., self.ip1] * self.s1


# ------------------------------------------------------------------ #
# Scalar codebooks (unit scale; scaled by 1/sqrt(d) at runtime where   #
# d = head_dim). The default is the legacy table, which is NOT the     #
# Lloyd-Max quantizer at 3 and 4 bits; see turboquant_pro.codebooks.   #
# ------------------------------------------------------------------ #

_CODEBOOKS: dict[int, np.ndarray] = {b: _codebook_table(b, LEGACY) for b in (2, 3, 4)}


@dataclass
class CompressedKV:
    """Container for a quantized KV tensor.

    Attributes:
        indices: uint8 array of quantisation bin indices.
            When ``packed=False``: shape matches the original tensor
            shape ``(batch, n_heads, seq_len, head_dim)`` with dtype
            uint8 (one index per byte).
            When ``packed=True``: flat uint8 byte array with indices
            bit-packed (e.g. 8 x 3-bit = 3 bytes).
        norms: L2 norms of the original vectors along ``head_dim``.
            Shape is ``(batch, n_heads, seq_len)``.
        bits: Number of quantisation bits (2, 3, or 4).
        original_dtype: The dtype of the tensor before compression.
        packed: Whether indices are bit-packed.
        n_values: Total number of index values (needed for unpacking
            when ``packed=True``).
        shape: Original index array shape before packing.
    """

    indices: np.ndarray  # uint8 (packed or unpacked)
    norms: np.ndarray  # float32 (B, H, S)
    bits: int
    original_dtype: np.dtype = field(default_factory=lambda: np.dtype("float32"))
    packed: bool = False
    n_values: int = 0
    shape: tuple[int, ...] = ()

    def nbytes(self) -> int:
        """Total memory consumed by the compressed representation."""
        return self.indices.nbytes + self.norms.nbytes

    def original_nbytes(self, head_dim: int) -> int:
        """Memory that the uncompressed tensor would occupy."""
        n_vectors = int(np.prod(self.norms.shape))
        return n_vectors * head_dim * self.original_dtype.itemsize

    def compression_ratio(self, head_dim: int) -> float:
        """Ratio of original size to compressed size."""
        return self.original_nbytes(head_dim) / max(self.nbytes(), 1)


class TurboQuantKV:
    """Compress KV cache tensors using TurboQuant (b-bit quantisation).

    Reduces KV cache memory by ~6x (3-bit) to enable longer context
    windows.  Based on Zandieh et al. (ICLR 2026) PolarQuant + QJL,
    adapted from Theory Radar's TurboBeam implementation.

    Supports **asymmetric K/V bit allocation** via *key_bits* and
    *value_bits*.  Keys are more sensitive to quantisation noise than
    values because attention scores are computed as
    ``softmax(Q @ K^T / sqrt(d))`` — small errors in K are amplified
    by the softmax.  Using ``key_bits=4, value_bits=3`` gives
    near-4-bit attention quality at near-3-bit storage cost.

    Usage::

        tq = TurboQuantKV(head_dim=256, n_heads=16, bits=3)
        compressed_k = tq.compress(key_tensor)    # (B, H, S, D)
        compressed_v = tq.compress(value_tensor)
        key_approx = tq.decompress(compressed_k)
        value_approx = tq.decompress(compressed_v)

        # Asymmetric K/V bits
        tq = TurboQuantKV(head_dim=256, key_bits=4, value_bits=3)
        compressed_k = tq.compress(key_tensor, kind="key")
        compressed_v = tq.compress(value_tensor, kind="value")

    Args:
        head_dim: Dimension of each attention head (e.g. 128, 256).
        n_heads: Number of KV heads.  Only used for logging; the actual
            head count is inferred from the input tensor shape.
        bits: Default quantisation width -- 2, 3, or 4.  Used for both
            keys and values unless *key_bits* or *value_bits* is set.
        key_bits: Quantisation width for key tensors.  Overrides *bits*
            for keys when set.
        value_bits: Quantisation width for value tensors.  Overrides
            *bits* for values when set.
        use_gpu: If True *and* CuPy is available, perform rotation and
            quantisation on the GPU.  Falls back to NumPy otherwise.
        device_id: CUDA device ordinal when ``use_gpu=True``.
        seed: Random seed for the rotation matrix (for reproducibility).
        codebook: Scalar codebook, ``"legacy"`` (default, the historical table)
            or ``"lloyd-max"`` (MSE-optimal for a Gaussian coordinate; lower error
            at 3 and 4 bits). See :mod:`turboquant_pro.codebooks`.
    """

    def __init__(
        self,
        head_dim: int = 128,
        n_heads: int = 32,
        bits: int = 3,
        key_bits: int | None = None,
        value_bits: int | None = None,
        use_gpu: bool = True,
        device_id: int = 0,
        seed: int | None = None,
        codebook: str = LEGACY,
    ) -> None:
        check_codebook(codebook)
        self.codebook = codebook
        # Resolve per-tensor bit widths ----------------------------------
        self.key_bits = key_bits if key_bits is not None else bits
        self.value_bits = value_bits if value_bits is not None else bits

        for b_name, b_val in [
            ("bits", bits),
            ("key_bits", self.key_bits),
            ("value_bits", self.value_bits),
        ]:
            if b_val not in _CODEBOOKS:
                raise ValueError(
                    f"Unsupported {b_name}={b_val}; "
                    f"choose from {sorted(_CODEBOOKS)}"
                )

        self.head_dim = head_dim
        self.n_heads = n_heads
        self.bits = bits  # kept for backward compat / default
        self.n_centroids = 2**bits

        # Decide backend -------------------------------------------------
        self._gpu = use_gpu and cuda_device_available()
        self._device_id = device_id
        # The real module, not the lazy stand-in: callers compare ``xp is cupy``.
        self._xp: object = _cupy.get() if self._gpu else np

        logger.info(
            "TurboQuantKV: head_dim=%d, n_heads=%d, bits=%d "
            "(key=%d, value=%d), backend=%s",
            head_dim,
            n_heads,
            bits,
            self.key_bits,
            self.value_bits,
            "cupy" if self._gpu else "numpy",
        )

        # Codebooks for every bit-width in use ----------------------------
        scale = 1.0 / math.sqrt(head_dim)
        self._codebooks: dict[int, tuple] = {}
        for b in sorted({self.bits, self.key_bits, self.value_bits}):
            raw = _codebook_table(b, codebook)
            if self._gpu:
                with cp.cuda.Device(device_id):
                    c = cp.asarray(raw * scale, dtype=cp.float32)
                    bnd = (c[:-1] + c[1:]) / 2.0
            else:
                c = (raw * scale).astype(np.float32)
                bnd = (c[:-1] + c[1:]) / 2.0
            self._codebooks[b] = (c, bnd)

        # Default centroids / boundaries (for decompress backward compat)
        self.centroids, self.boundaries = self._codebooks[self.bits]

        # Random rotation matrix ------------------------------------------
        rng = np.random.default_rng(seed)

        if head_dim <= 4096:
            # Full QR factorisation for moderate dimensions
            G = rng.standard_normal((head_dim, head_dim)).astype(np.float32)
            Q, _ = np.linalg.qr(G)
            if self._gpu:
                with cp.cuda.Device(device_id):
                    self._Pi = cp.asarray(Q)
                    self._Pi_T = self._Pi.T.copy()
            else:
                self._Pi = Q
                self._Pi_T = Q.T.copy()
            self._structured = False
        else:
            # Structured rotation for very large dims: a randomized Hadamard
            # transform, O(d) memory and O(d log d) application cost. A full
            # QR matrix would need O(d^2) memory.
            if self._gpu:
                with cp.cuda.Device(device_id):
                    self._hadamard = _TwoWindowHadamard(head_dim, rng, _cupy.get())
            else:
                self._hadamard = _TwoWindowHadamard(head_dim, rng, np)
            self._structured = True

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _to_device(self, x: np.ndarray) -> np.ndarray:
        """Move a NumPy array to the compute backend."""
        if self._gpu:
            with cp.cuda.Device(self._device_id):
                return cp.asarray(x)
        return x

    def _to_numpy(self, x: object) -> np.ndarray:
        """Move an array back to host NumPy."""
        if self._gpu and isinstance(x, cp.ndarray):
            return cp.asnumpy(x)
        return x  # type: ignore[return-value]

    def _rotate(self, x: np.ndarray) -> np.ndarray:
        """Apply random rotation along the last axis (head_dim)."""
        if self._structured:
            return self._hadamard.rotate(x)
        xp = _cupy.get() if self._gpu else np
        return xp.einsum("...d,de->...e", x, self._Pi_T)

    def _unrotate(self, y: np.ndarray) -> np.ndarray:
        """Inverse rotation along the last axis."""
        if self._structured:
            return self._hadamard.unrotate(y)
        xp = _cupy.get() if self._gpu else np
        return xp.einsum("...d,de->...e", y, self._Pi)

    # ------------------------------------------------------------------ #
    # Bit-packing                                                         #
    # ------------------------------------------------------------------ #

    def _pack_bits(self, indices: np.ndarray, *, bits: int | None = None) -> np.ndarray:
        """Pack *b*-bit indices into bytes.

        For 3-bit: 8 values into 3 bytes (24 bits = 8 x 3).
        For 2-bit: 4 values into 1 byte (8 bits  = 4 x 2).
        For 4-bit: 2 values into 1 byte (8 bits  = 2 x 4).

        Args:
            indices: Flat uint8 array of quantisation bin indices.
            bits: Override bit-width (for asymmetric K/V).

        Returns:
            Packed uint8 byte array.
        """
        if self._gpu:
            return self._pack_bits_gpu(indices, bits=bits)
        return self._pack_bits_cpu(indices, bits=bits)

    def _unpack_bits(
        self, packed: np.ndarray, n_values: int, *, bits: int | None = None
    ) -> np.ndarray:
        """Unpack bytes back to *b*-bit indices.

        Args:
            packed: Packed uint8 byte array from :meth:`_pack_bits`.
            n_values: Number of original index values (needed because
                the last group may have been zero-padded).
            bits: Override bit-width (for asymmetric K/V).

        Returns:
            Flat uint8 array of ``n_values`` indices.
        """
        if self._gpu:
            return self._unpack_bits_gpu(packed, n_values, bits=bits)
        return self._unpack_bits_cpu(packed, n_values, bits=bits)

    # -- CPU (NumPy) implementations ---------------------------------- #
    #
    # Thin wrappers over the single stored-format packer in
    # ``turboquant_pro.packed_codes`` (LSB-first stream, 8 x 3-bit -> 3 bytes);
    # the same bytes as the pgvector/TQE1 codec and the CUDA kernels below.

    def _pack_bits_cpu(
        self, indices: np.ndarray, *, bits: int | None = None
    ) -> np.ndarray:
        """CPU bit-packing via :func:`turboquant_pro.packed_codes.pack_bits`."""
        bits = bits if bits is not None else self.bits
        if bits not in _PACK_BITS:
            raise ValueError(f"Unsupported bits={bits} for packing")
        return pack_bits(indices, bits)

    def _unpack_bits_cpu(
        self, packed: np.ndarray, n_values: int, *, bits: int | None = None
    ) -> np.ndarray:
        """CPU bit-unpacking via :func:`turboquant_pro.packed_codes.unpack_bits`."""
        bits = bits if bits is not None else self.bits
        if bits not in _PACK_BITS:
            raise ValueError(f"Unsupported bits={bits} for unpacking")
        return unpack_bits(packed, n_values, bits)

    # -- GPU (CuPy) implementations ----------------------------------- #

    def _pack_bits_gpu(
        self, indices: np.ndarray, *, bits: int | None = None
    ) -> np.ndarray:
        """GPU bit-packing using CuPy RawKernels."""
        bits = bits if bits is not None else self.bits
        xp = _cupy.get()
        flat = indices.ravel()
        n = len(flat)

        if bits == 2:
            groups = (n + 3) // 4
            pad = groups * 4 - n
            if pad:
                flat = xp.concatenate([flat, xp.zeros(pad, dtype=xp.uint8)])
            packed = xp.empty(groups, dtype=xp.uint8)
            kernel = get_gpu_kernel("pack_2bit")
            threads = 256
            blocks = (groups + threads - 1) // threads
            kernel((blocks,), (threads,), (flat, packed, n))
            return packed

        elif bits == 3:
            groups = (n + 7) // 8
            pad = groups * 8 - n
            if pad:
                flat = xp.concatenate([flat, xp.zeros(pad, dtype=xp.uint8)])
            packed = xp.empty(groups * 3, dtype=xp.uint8)
            kernel = get_gpu_kernel("pack_3bit")
            threads = 256
            blocks = (groups + threads - 1) // threads
            kernel((blocks,), (threads,), (flat, packed, n))
            return packed

        elif bits == 4:
            groups = (n + 1) // 2
            pad = groups * 2 - n
            if pad:
                flat = xp.concatenate([flat, xp.zeros(pad, dtype=xp.uint8)])
            packed = xp.empty(groups, dtype=xp.uint8)
            kernel = get_gpu_kernel("pack_4bit")
            threads = 256
            blocks = (groups + threads - 1) // threads
            kernel((blocks,), (threads,), (flat, packed, n))
            return packed

        else:
            raise ValueError(f"Unsupported bits={bits} for GPU packing")

    def _unpack_bits_gpu(
        self, packed: np.ndarray, n_values: int, *, bits: int | None = None
    ) -> np.ndarray:
        """GPU bit-unpacking using CuPy RawKernels."""
        bits = bits if bits is not None else self.bits
        xp = _cupy.get()

        if bits == 2:
            groups = len(packed)
            indices = xp.empty(groups * 4, dtype=xp.uint8)
            kernel = get_gpu_kernel("unpack_2bit")
            threads = 256
            blocks = (groups + threads - 1) // threads
            kernel((blocks,), (threads,), (packed, indices, n_values))
            return indices[:n_values]

        elif bits == 3:
            groups = len(packed) // 3
            indices = xp.empty(groups * 8, dtype=xp.uint8)
            kernel = get_gpu_kernel("unpack_3bit")
            threads = 256
            blocks = (groups + threads - 1) // threads
            kernel((blocks,), (threads,), (packed, indices, n_values))
            return indices[:n_values]

        elif bits == 4:
            groups = len(packed)
            indices = xp.empty(groups * 2, dtype=xp.uint8)
            kernel = get_gpu_kernel("unpack_4bit")
            threads = 256
            blocks = (groups + threads - 1) // threads
            kernel((blocks,), (threads,), (packed, indices, n_values))
            return indices[:n_values]

        else:
            raise ValueError(f"Unsupported bits={self.bits} for GPU unpacking")

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def _resolve_bits(self, kind: str | None) -> int:
        """Return the bit-width for a given tensor kind."""
        if kind == "key":
            return self.key_bits
        if kind == "value":
            return self.value_bits
        return self.bits

    def compress(
        self,
        tensor: np.ndarray,
        packed: bool = False,
        kind: str | None = None,
    ) -> CompressedKV:
        """Quantise a KV tensor to *b*-bit indices + per-vector norms.

        Args:
            tensor: KV cache tensor of shape (batch, n_heads, seq_len,
                head_dim) in any float dtype.
            packed: If True, bit-pack indices for maximum compression
                (e.g. ~5.1x for 3-bit instead of ~2x with uint8).
            kind: ``"key"`` or ``"value"`` to use asymmetric bit
                allocation.  ``None`` uses the default *bits*.

        Returns:
            A :class:`CompressedKV` container holding uint8 indices and
            float32 norms.
        """
        bits = self._resolve_bits(kind)
        centroids, boundaries = self._codebooks[bits]

        original_dtype = tensor.dtype
        xp = _cupy.get() if self._gpu else np

        # Move to compute device
        x = self._to_device(tensor.astype(np.float32))

        # Per-vector L2 norms: shape (B, H, S)
        norms = xp.linalg.norm(x, axis=-1)

        # Normalise to unit vectors (avoid division by zero)
        safe_norms = xp.maximum(norms, 1e-30)[..., xp.newaxis]
        x_unit = x / safe_norms

        # Rotate + quantise -------------------------------------------------
        if self._gpu and not self._structured:
            # Fused GPU rotation + quantization (one kernel pass)
            orig_shape = x_unit.shape
            flat_unit = x_unit.reshape(-1, self.head_dim)
            flat_indices = gpu_batch_rotate_quantize(
                flat_unit, self._Pi_T, boundaries, bits
            )
            indices = flat_indices.reshape(orig_shape)
        elif self._gpu:
            # Structured rotation (element-wise, already fast) + GPU quantize
            x_rot = self._rotate(x_unit)
            indices = gpu_batch_quantize(x_rot, boundaries, bits)
        else:
            x_rot = self._rotate(x_unit)
            indices = xp.searchsorted(boundaries, x_rot).astype(xp.uint8)

        if packed:
            idx_shape = tuple(int(s) for s in indices.shape)
            n_values = int(np.prod(idx_shape))
            packed_indices = self._pack_bits(indices, bits=bits)
            return CompressedKV(
                indices=self._to_numpy(packed_indices),
                norms=self._to_numpy(norms.astype(xp.float32)),
                bits=bits,
                original_dtype=np.dtype(original_dtype),
                packed=True,
                n_values=n_values,
                shape=idx_shape,
            )

        return CompressedKV(
            indices=self._to_numpy(indices),
            norms=self._to_numpy(norms.astype(xp.float32)),
            bits=bits,
            original_dtype=np.dtype(original_dtype),
            packed=False,
            n_values=int(np.prod(indices.shape)),
            shape=tuple(int(s) for s in indices.shape),
        )

    def decompress(self, compressed: CompressedKV) -> np.ndarray:
        """Reconstruct an approximate KV tensor from compressed form.

        Automatically uses the correct codebook based on the bit-width
        stored in the :class:`CompressedKV`.

        Args:
            compressed: A :class:`CompressedKV` returned by
                :meth:`compress`.

        Returns:
            Reconstructed tensor of shape (B, H, S, D) in float32.
        """
        xp = _cupy.get() if self._gpu else np
        bits = compressed.bits
        centroids, _boundaries = self._codebooks[bits]

        if compressed.packed:
            packed_dev = self._to_device(compressed.indices)
            flat_indices = self._unpack_bits(packed_dev, compressed.n_values, bits=bits)
            indices = flat_indices.reshape(compressed.shape)
        else:
            indices = self._to_device(compressed.indices)

        norms = self._to_device(compressed.norms)

        # Look up centroid values
        y_hat = centroids[indices]

        # Inverse rotation
        x_hat = self._unrotate(y_hat)

        # Scale by original norms
        x_hat = x_hat * norms[..., xp.newaxis]

        return self._to_numpy(x_hat)

    # ------------------------------------------------------------------ #
    # Auto-configuration                                                  #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_model(
        cls,
        model_name_or_config: str | dict,
        target: str = "balanced",
        use_gpu: bool = False,
        seed: int | None = None,
        **overrides,
    ) -> TurboQuantKV:
        """Create a TurboQuantKV with auto-tuned parameters for a model.

        Reads the model architecture (head_dim, n_kv_heads, RoPE config)
        and selects optimal compression settings based on the target
        preset.

        Args:
            model_name_or_config: A model name (e.g. ``"llama-3-8b"``),
                a HuggingFace path (e.g. ``"meta-llama/Llama-3-8B"``),
                or a config dict with HF-style keys.
            target: Compression target — ``"quality"``, ``"balanced"``,
                ``"compression"``, or ``"extreme"``.
            use_gpu: Use GPU acceleration.
            seed: Random seed.
            **overrides: Override any auto-selected parameter (e.g.
                ``key_bits=3``).

        Returns:
            Configured TurboQuantKV instance.

        Examples::

            # One-liner: auto-detect everything
            tq = TurboQuantKV.from_model("llama-3-8b")

            # Target maximum compression
            tq = TurboQuantKV.from_model("gemma-2-27b", target="compression")

            # Override specific settings
            tq = TurboQuantKV.from_model("mistral-7b", key_bits=3)
        """
        from .autoconfig import AutoConfig

        if isinstance(model_name_or_config, dict):
            cfg = AutoConfig.from_dict(model_name_or_config, target=target, **overrides)
        else:
            cfg = AutoConfig.from_pretrained(
                model_name_or_config, target=target, **overrides
            )
        return cfg.build_quantizer(use_gpu=use_gpu, seed=seed)

    # ------------------------------------------------------------------ #
    # Convenience methods                                                 #
    # ------------------------------------------------------------------ #

    def compression_ratio(self, packed: bool = False) -> float:
        """Compression ratio for fp16 originals.

        When ``packed=False`` (legacy): stores one uint8 per coordinate
        plus a float32 norm per vector.  For fp16 originals this gives
        ~2x.

        When ``packed=True``: stores *b* bits per coordinate (bit-packed)
        plus a float32 norm per vector.  For 3-bit at head_dim=256 this
        gives ~5.1x.

        Args:
            packed: If True, calculate ratio with bit-packing.

        Returns:
            Compression ratio (original / compressed).
        """
        bytes_per_element_original = 2.0  # fp16
        if packed:
            bytes_per_element_compressed = self.bits / 8.0 + 4.0 / self.head_dim
        else:
            bytes_per_element_compressed = 1.0 + 4.0 / self.head_dim
        return bytes_per_element_original / bytes_per_element_compressed

    def theoretical_compression_ratio(self) -> float:
        """Theoretical compression ratio with bit-packing.

        If indices were bit-packed (b bits per coordinate instead of
        8 bits), the ratio for fp16 originals would be much higher.

        Returns:
            Theoretical compression ratio assuming ideal bit-packing.
        """
        bits_per_element_compressed = self.bits + 32.0 / self.head_dim
        bits_per_element_original = 16.0  # fp16
        return bits_per_element_original / bits_per_element_compressed

    @staticmethod
    def estimate_memory(
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        seq_len: int,
        bits: int = 3,
        key_bits: int | None = None,
        value_bits: int | None = None,
        original_dtype: str = "float16",
        bit_packed: bool = False,
        *,
        key_block_tokens: int | None = None,
        key_outlier_frac: float = 0.0,
        key_meta_bytes: int = 8,
        hot_tokens: int = 0,
    ) -> dict[str, float]:
        """Estimate KV cache memory for a given model configuration.

        Supports asymmetric K/V bit allocation via *key_bits* and
        *value_bits*. By default keys are costed like values (codes plus a
        4-byte norm per vector). Pass ``key_block_tokens`` to cost
        per-channel keys as :class:`TurboQuantKVCache` stores them (issue
        #363): codes, ``key_meta_bytes`` of fp32 metadata per channel per
        block (scale and mean: 8), and ``key_outlier_frac`` of entries kept
        exactly at 6 bytes each (int32 index + fp16 value). ``hot_tokens``
        of the sequence are counted uncompressed, in ``original_dtype`` (the
        cache's hot window).

        Args:
            n_layers: Number of transformer layers.
            n_kv_heads: Number of key/value heads per layer.
            head_dim: Dimension per head.
            seq_len: Sequence length (context window).
            bits: Default quantisation bits (2, 3, or 4).
            key_bits: Quantisation bits for keys (overrides *bits*).
            value_bits: Quantisation bits for values (overrides *bits*).
            original_dtype: Original storage dtype ("float16" or "float32").
            bit_packed: If True, estimate with ideal bit-packing
                (b bits per coordinate).  If False (default), estimate
                with uint8 storage (1 byte per coordinate).
            key_block_tokens: tokens per per-channel key block (the cache
                compresses half its hot window at a time); ``None`` costs
                keys like values.
            key_outlier_frac: fraction of key entries kept exactly.
            key_meta_bytes: metadata bytes per channel per key block.
            hot_tokens: tokens held uncompressed.

        Returns:
            Dict with keys ``original_gb``, ``compressed_gb``,
            ``ratio``, ``saved_gb``, and the unrounded ``original_bytes``
            and ``compressed_bytes``.
        """
        kb = key_bits if key_bits is not None else bits
        vb = value_bits if value_bits is not None else bits
        dtype_bytes = 2 if original_dtype == "float16" else 4

        n_elements_per_tensor = n_layers * n_kv_heads * seq_len * head_dim
        original_bytes = 2 * n_elements_per_tensor * dtype_bytes

        hot = min(max(int(hot_tokens), 0), seq_len)
        cold = seq_len - hot
        n_elements = n_layers * n_kv_heads * cold * head_dim
        n_vectors = n_layers * n_kv_heads * cold

        def codes(b: int) -> int:
            return (n_elements * b + 7) // 8 if bit_packed else n_elements

        val_bytes = codes(vb) + n_vectors * 4
        if key_block_tokens is None:
            key_bytes = codes(kb) + n_vectors * 4
        else:
            block = max(int(key_block_tokens), 1)
            n_blocks = -(-cold // block)
            n_channels = n_layers * n_kv_heads * head_dim
            key_bytes = codes(kb) + n_channels * n_blocks * int(key_meta_bytes)
            if key_outlier_frac > 0 and cold:
                per_block = max(1, round(min(block, cold) * key_outlier_frac))
                key_bytes += n_channels * n_blocks * per_block * 6
        # K and V, in the model's dtype
        hot_bytes = 2 * n_layers * n_kv_heads * hot * head_dim * dtype_bytes

        compressed_bytes = key_bytes + val_bytes + hot_bytes
        original_gb = original_bytes / (1024**3)
        compressed_gb = compressed_bytes / (1024**3)

        return {
            "original_gb": round(original_gb, 3),
            "compressed_gb": round(compressed_gb, 3),
            "ratio": round(original_gb / max(compressed_gb, 1e-9), 2),
            "saved_gb": round(original_gb - compressed_gb, 3),
            "original_bytes": int(original_bytes),
            "compressed_bytes": int(compressed_bytes),
        }


# ------------------------------------------------------------------ #
# Streaming KV cache with tiered hot/cold storage                     #
# ------------------------------------------------------------------ #


class TurboQuantKVCache:
    """Manages a growing KV cache during autoregressive inference.

    Implements a two-tier memory hierarchy:

    - **L1 (hot window)**: The most recent ``hot_window`` tokens are
      stored uncompressed in VRAM for zero-latency attention.
    - **L2 (cold storage)**: Older tokens are bit-packed at *b*-bit
      precision, achieving ~5x compression.  Decompressed on demand
      when the attention window extends into cold storage.

    This is designed to sit between the model's attention mechanism
    and VRAM, transparently compressing the KV cache as context grows.

    Usage::

        cache = TurboQuantKVCache(head_dim=256, n_heads=16, bits=3)
        for token in tokens:
            k, v = model.forward_one(token)
            cache.append(k, v)        # auto-compresses old entries
            keys = cache.get_keys(0, cache.length)
            values = cache.get_values(0, cache.length)
            # ... use keys/values for attention ...

    Args:
        head_dim: Dimension of each attention head.
        n_heads: Number of key/value heads.
        bits: Quantisation width (2, 3, or 4).
        hot_window: Number of recent tokens kept uncompressed.
        use_gpu: Whether to use CuPy for compression.
        device_id: CUDA device ordinal.
        seed: Random seed for reproducibility.
        key_zero_point, key_rope_theta, key_k_bias, key_rope: the key
            quantizer's zero-point mode and the model's RoPE geometry, passed to
            :class:`~turboquant_pro.per_channel_kv.PerChannelKV` as
            ``zero_point``, ``rope_theta``, ``k_bias`` and ``rope``.

    For the **recommended calibration-free, architecture-robust** key recipe (asym-NF4
    + 2% dense-sparse outliers), use :meth:`robust` instead of the bare constructor --
    plain ``key_nf4`` (symmetric) silently collapses on high-GQA models like Qwen2.5.
    """

    @classmethod
    def robust(
        cls,
        head_dim: int = 128,
        n_heads: int = 32,
        *,
        key_bits: int = 4,
        value_bits: int = 4,
        hot_window: int = 512,
        outlier_frac: float = 0.02,
        **kwargs,
    ) -> TurboQuantKVCache:
        """Recommended calibration-free, architecture-robust key cache.

        Asymmetric (zero-point) NF4 keys + ``outlier_frac`` dense-sparse fp16 outliers.
        Ties symmetric NF4 on Llama/Mistral and recovers the Qwen2.5 collapse to
        near-fp16 (qasper 4.7 -> 41.9); see ``benchmarks/kvquant_matrix/``. Prefer this
        over ``key_nf4=True`` directly, which uses the fragile symmetric codebook.
        """
        return cls(
            head_dim=head_dim,
            n_heads=n_heads,
            key_bits=key_bits,
            value_bits=value_bits,
            hot_window=hot_window,
            key_nf4_asym=True,
            key_outlier_frac=outlier_frac,
            **kwargs,
        )

    def __init__(
        self,
        head_dim: int = 128,
        n_heads: int = 32,
        bits: int = 3,
        key_bits: int | None = None,
        value_bits: int | None = None,
        hot_window: int = 512,
        use_gpu: bool = True,
        device_id: int = 0,
        seed: int | None = None,
        per_channel_keys: bool = True,
        key_nuq: bool = False,
        key_nf4: bool = False,
        key_nf4_asym: bool = False,
        key_outlier_frac: float = 0.0,
        key_zero_point: str = "calibrated",
        key_rope_theta: float | None = None,
        key_k_bias=None,
        key_rope=None,
    ) -> None:
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.bits = bits
        self.key_bits = key_bits if key_bits is not None else bits
        self.value_bits = value_bits if value_bits is not None else bits
        self.hot_window = hot_window
        self.per_channel_keys = per_channel_keys

        # The underlying stateless compressor (PolarQuant) -- used for VALUES, and for
        # keys only when per_channel_keys=False (legacy).
        self._tq = TurboQuantKV(
            head_dim=head_dim,
            n_heads=n_heads,
            bits=bits,
            key_bits=key_bits,
            value_bits=value_bits,
            use_gpu=use_gpu,
            device_id=device_id,
            seed=seed,
        )

        # Correct architecture (v1.2.0): per-channel quantizer for KEYS. PolarQuant's
        # per-vector normalization is catastrophic for keys (see per_channel_kv.py);
        # per-channel preserves the per-channel scale that attention's Q@K depends on.
        from .per_channel_kv import PerChannelKV

        self._kq = (
            PerChannelKV(
                head_dim=head_dim,
                n_heads=n_heads,
                bits=self.key_bits,
                nuq=key_nuq,
                nf4=key_nf4,
                nf4_asym=key_nf4_asym,
                outlier_frac=key_outlier_frac,
                # zero-point modes ("sparse" / "bias"): calibration-lean
                # zero-points validated on LongBench (see per_channel_kv.py)
                zero_point=key_zero_point,
                rope_theta=key_rope_theta,
                k_bias=key_k_bias,
                rope=key_rope,
            )
            if per_channel_keys
            else None
        )

        # L1 hot buffers: list of (key, value) tensors each of shape
        # (1, n_heads, 1, head_dim) -- one per token
        self._hot_keys: list[np.ndarray] = []
        self._hot_values: list[np.ndarray] = []

        # L2 cold storage: list of CompressedKV chunks
        self._cold_keys: list[CompressedKV] = []
        self._cold_values: list[CompressedKV] = []
        self._cold_lengths: list[int] = []  # seq_len per cold chunk

        # M4 fused-decode cache: one PreparedPCKBlock per cold page (append-only;
        # pages are immutable once flushed). Built lazily on the first fused
        # decode that sees the page. _pck_fused_ok: None = undecided, False =
        # this configuration has no fused form (falls back to reconstruction).
        self._pck_blocks: list = []
        self._pck_fused_ok: bool | None = None

        # Total tokens stored
        self._total_len: int = 0

    @property
    def length(self) -> int:
        """Total number of tokens in the cache (cold + hot)."""
        return self._total_len

    @property
    def cold_length(self) -> int:
        """Number of tokens in cold (compressed) storage."""
        return sum(self._cold_lengths)

    @property
    def hot_length(self) -> int:
        """Number of tokens in the hot (uncompressed) window."""
        return len(self._hot_keys)

    def append(self, key: np.ndarray, value: np.ndarray) -> None:
        """Add the KV pairs for one or more tokens.

        If the hot window exceeds ``hot_window`` tokens, the oldest
        entries are compressed and moved to cold storage. A
        ``(batch, n_heads, seq, head_dim)`` input appends ``seq`` tokens.

        Args:
            key: Key tensor of shape ``(1, n_heads, 1, head_dim)`` or
                ``(n_heads, head_dim)``.
            value: Value tensor with the same shape convention.
        """
        # Normalise to (1, n_heads, seq, head_dim)
        if key.ndim == 2:
            key = key[np.newaxis, :, np.newaxis, :]
        if value.ndim == 2:
            value = value[np.newaxis, :, np.newaxis, :]
        if key.ndim != 4 or key.shape[:3] != value.shape[:3]:
            raise ValueError(
                "key and value must be (n_heads, head_dim) or "
                "(batch, n_heads, seq, head_dim) with matching batch, heads and "
                f"seq; got {key.shape} and {value.shape}"
            )

        # One hot entry per token. A multi-token append counted as one token
        # and later flushes sliced it to one token, losing the rest (issue #361).
        for t in range(key.shape[2]):
            self._hot_keys.append(key[:, :, t : t + 1, :])
            self._hot_values.append(value[:, :, t : t + 1, :])
            self._total_len += 1

            # Check if we need to flush hot window to cold storage
            if len(self._hot_keys) > self.hot_window:
                self._flush_to_cold()

    def _flush_to_cold(self) -> None:
        """Compress half of the hot window and move to cold storage."""
        n_flush = len(self._hot_keys) // 2
        if n_flush == 0:
            return

        # Concatenate along seq_len axis -> (1, n_heads, n_flush, head_dim)
        keys_to_flush = np.concatenate(self._hot_keys[:n_flush], axis=2)
        values_to_flush = np.concatenate(self._hot_values[:n_flush], axis=2)

        # Bit-packed. Keys -> per-channel (correct); values -> PolarQuant.
        if self.per_channel_keys:
            # the flushed block's absolute start position: what has already
            # been flushed to cold (needed by the "bias" zero-point mode)
            compressed_k = self._kq.compress(
                keys_to_flush, packed=True, position_start=sum(self._cold_lengths)
            )
        else:
            compressed_k = self._tq.compress(keys_to_flush, packed=True, kind="key")
        compressed_v = self._tq.compress(values_to_flush, packed=True, kind="value")

        self._cold_keys.append(compressed_k)
        self._cold_values.append(compressed_v)
        self._cold_lengths.append(n_flush)

        # Remove flushed entries from hot buffers
        self._hot_keys = self._hot_keys[n_flush:]
        self._hot_values = self._hot_values[n_flush:]

    def get_keys(self, start: int, end: int) -> np.ndarray:
        """Get key tensors for token positions ``[start, end)``.

        Decompresses cold-storage entries on demand.

        Args:
            start: Start position (inclusive).
            end: End position (exclusive).

        Returns:
            Key tensor of shape ``(1, n_heads, end-start, head_dim)``.
        """
        key_decompress = (
            self._kq.decompress if self.per_channel_keys else self._tq.decompress
        )
        return self._get_range(
            self._cold_keys, self._hot_keys, start, end, key_decompress
        )

    def get_values(self, start: int, end: int) -> np.ndarray:
        """Get value tensors for token positions ``[start, end)``.

        Decompresses cold-storage entries on demand.

        Args:
            start: Start position (inclusive).
            end: End position (exclusive).

        Returns:
            Value tensor of shape ``(1, n_heads, end-start, head_dim)``.
        """
        return self._get_range(
            self._cold_values, self._hot_values, start, end, self._tq.decompress
        )

    def _get_range(
        self,
        cold_chunks: list,
        hot_entries: list[np.ndarray],
        start: int,
        end: int,
        decompress_fn=None,
    ) -> np.ndarray:
        """Retrieve a range of KV tensors spanning cold and hot storage."""
        if decompress_fn is None:
            decompress_fn = self._tq.decompress
        parts: list[np.ndarray] = []
        cold_total = self.cold_length
        pos = 0

        # Walk through cold chunks
        for i, chunk_len in enumerate(self._cold_lengths):
            chunk_start = pos
            chunk_end = pos + chunk_len

            if end <= chunk_start:
                break
            if start < chunk_end:
                local_start = max(0, start - chunk_start)
                local_end = min(chunk_len, end - chunk_start)
                decompressed = decompress_fn(cold_chunks[i])
                parts.append(decompressed[:, :, local_start:local_end, :])

            pos = chunk_end

        # Walk through hot entries
        hot_global_start = cold_total
        for j, entry in enumerate(hot_entries):
            entry_pos = hot_global_start + j
            if entry_pos >= end:
                break
            if entry_pos >= start:
                parts.append(entry.astype(np.float32))

        if not parts:
            return np.zeros((1, self.n_heads, 0, self.head_dim), dtype=np.float32)

        return np.concatenate(parts, axis=2)

    def _chunk_codes(self, ch) -> np.ndarray:
        """Unpacked rotated-space codes for one cold chunk: (1, n_heads, len, d)."""
        if ch.packed:
            flat = self._tq._unpack_bits(
                self._tq._to_device(ch.indices), ch.n_values, bits=ch.bits
            )
            return flat.reshape(ch.shape)
        return self._tq._to_device(ch.indices)

    def _cold_codes(self, chunks: list) -> np.ndarray:
        """Unpacked rotated-space codes for cold chunks: (n_heads, cold_len, d)."""
        xp = self._tq._xp
        codes = xp.concatenate(
            [self._chunk_codes(ch) for ch in chunks], axis=2
        )  # (1, H, cold_len, d)
        return xp.ascontiguousarray(codes[0].astype(xp.uint8))

    def _cold_norms(self, chunks: list) -> np.ndarray:
        xp = self._tq._xp
        norms = xp.concatenate(
            [self._tq._to_device(ch.norms) for ch in chunks], axis=2
        )  # (1, H, cold_len)
        return xp.ascontiguousarray(norms[0].astype(xp.float32))

    def _prepared_pck_blocks(self) -> list:
        """Per-cold-page prepared blocks for the fused per-channel path (M4).

        Pages are immutable once flushed, so the cache is append-only: each new
        cold page is prepared exactly once (key codes unpacked, grid parameters
        and the token-major outlier CSR built, value codes/norms unpacked --
        all on device when on GPU) on the first fused decode that sees it, and
        reused for every subsequent decode step. ``clear()`` drops it.
        Raises ``NotImplementedError`` for grids with no fused form (nuq).
        """
        from .kv_fused_pck import PreparedPCKBlock

        xp = self._tq._xp
        while len(self._pck_blocks) < len(self._cold_keys):
            i = len(self._pck_blocks)
            vch = self._cold_values[i]
            vcodes = xp.ascontiguousarray(self._chunk_codes(vch)[0].astype(xp.uint8))
            norm_v = xp.ascontiguousarray(
                self._tq._to_device(vch.norms)[0].astype(xp.float32)
            )
            self._pck_blocks.append(
                PreparedPCKBlock(self._kq, self._cold_keys[i], vcodes, norm_v, xp=xp)
            )
        return self._pck_blocks

    def fused_decode(
        self,
        query: np.ndarray,
        method: str = "warp",
        *,
        scale: float | None = None,
        softcap: float | None = None,
    ) -> np.ndarray:
        """One decode-step attention output over the whole cache, fused.

        Combines the fp16 hot window with the coded cold pages by online softmax,
        computing the cold term directly on the compressed codes (no reconstruction).
        PolarQuant pages go through the fused ADC kernel on GPU
        (:func:`turboquant_pro.kv_kernel.fused_decode_cuda`) or the numpy reference
        on CPU. Per-channel key pages (the recommended key format) go through the
        M4 fused path -- score = q.mu bias + per-channel grid sum + CSR outlier
        deltas -- with the query-independent work cached per cold page (built once
        per flush, see :meth:`_prepared_pck_blocks`); data-fit quantile (nuq) key
        grids have no fused form and fall back to reconstruction. Output is exact
        w.r.t. decompress-then-attend (see ``docs/DESIGN_fused_kv_decode.md``).

        Args:
            query: ``(n_q_heads, head_dim)`` or ``(1, n_q_heads, 1, head_dim)``,
                where ``n_q_heads`` is a multiple of the cache's KV heads. Under
                grouped-query attention query head ``j`` attends with KV head
                ``j // (n_q_heads // n_heads)``, the order ``repeat_kv`` uses in
                Hugging Face; each group member is one more pass over the codes.
            method: cold-term kernel variant (``"warp"`` default).
            scale: softmax scale; ``1/sqrt(head_dim)`` by default. Gemma 2 and
                3 use ``query_pre_attn_scalar ** -0.5`` (issue #364).
            softcap: attention logit soft-cap (Gemma 2: 50.0), applied as
                ``softcap * tanh(score / softcap)``. The cold term is then
                computed by reconstruction (still exact w.r.t.
                decompress-then-attend), since the fused kernels do not cap.

        Returns:
            Attention output ``(n_q_heads, head_dim)``.

        Requires ``key_bits == value_bits`` and a full-QR rotation (head_dim<=4096).
        """
        xp = self._tq._xp
        q = xp.asarray(query, dtype=xp.float32).reshape(-1, self.head_dim)
        n_q = int(q.shape[0])
        if n_q % self.n_heads:
            raise ValueError(
                f"query has {n_q} heads; it must be a multiple of the cache's "
                f"{self.n_heads} KV heads"
            )
        if scale is None:
            scale = 1.0 / float(np.sqrt(self.head_dim))
        if softcap is not None and not softcap > 0:
            raise ValueError(f"softcap must be positive, got {softcap}")
        group = n_q // self.n_heads
        if group == 1:
            return self._fused_decode_heads(q, method, float(scale), softcap)
        qg = q.reshape(self.n_heads, group, self.head_dim)
        out = xp.empty_like(qg)
        for g in range(group):
            out[:, g, :] = self._fused_decode_heads(
                xp.ascontiguousarray(qg[:, g, :]), method, float(scale), softcap
            )
        return out.reshape(n_q, self.head_dim)

    def _fused_decode_heads(self, q, method, scale, softcap):
        """:meth:`fused_decode` for one query per KV head, ``q`` (n_heads, d)."""
        from .kv_fused import _cold_partials, _hot_partials, merge_partials

        if self._tq.key_bits != self._tq.value_bits:
            raise NotImplementedError("fused_decode requires key_bits == value_bits")
        xp = self._tq._xp
        parts = []
        if self.cold_length > 0:
            if self.per_channel_keys:
                if self._pck_fused_ok is None:
                    # the GPU path runs the M4 kernel, which needs d % 32 == 0
                    # and d <= 512; the CPU reference has no such limit
                    self._pck_fused_ok = not getattr(
                        self._tq, "_structured", False
                    ) and not (
                        self._tq._gpu
                        and (self.head_dim % 32 or self.head_dim // 32 > 16)
                    )
                blocks = None
                if self._pck_fused_ok and softcap is None:
                    try:
                        blocks = self._prepared_pck_blocks()
                    except NotImplementedError:
                        self._pck_fused_ok = False
                if blocks is not None:
                    for blk in blocks:
                        parts.append(blk.partials(q, self._tq, scale))
                else:
                    # No fused form (nuq grid, structured rotation, or kernel
                    # d-limits on GPU): reconstruct the cold K/V and compute the
                    # cold partial like the hot window -- still exact w.r.t.
                    # decompress-then-attend, just not in the compressed domain.
                    kc_r = xp.ascontiguousarray(
                        xp.asarray(self.get_keys(0, self.cold_length))[0]
                    )
                    vc_r = xp.ascontiguousarray(
                        xp.asarray(self.get_values(0, self.cold_length))[0]
                    )
                    parts.append(
                        _hot_partials(q, kc_r, vc_r, scale, xp, softcap=softcap)
                    )
            else:
                kc, vc = self._cold_codes(self._cold_keys), self._cold_codes(
                    self._cold_values
                )
                nk, nv = self._cold_norms(self._cold_keys), self._cold_norms(
                    self._cold_values
                )
                if self._tq._gpu and softcap is None:
                    from .kv_kernel import fused_decode_cuda

                    parts.append(
                        fused_decode_cuda(
                            q,
                            kc,
                            vc,
                            nk,
                            nv,
                            self._tq,
                            method=method,
                            return_partials=True,
                            scale=scale,
                        )
                    )
                else:
                    parts.append(
                        _cold_partials(
                            q, kc, vc, nk, nv, self._tq, scale, xp, softcap=softcap
                        )
                    )
        if self.hot_length > 0:
            hk = xp.ascontiguousarray(
                xp.concatenate([xp.asarray(k) for k in self._hot_keys], axis=2)[0]
            )
            hv = xp.ascontiguousarray(
                xp.concatenate([xp.asarray(v) for v in self._hot_values], axis=2)[0]
            )
            parts.append(_hot_partials(q, hk, hv, scale, xp, softcap=softcap))
        if not parts:
            raise RuntimeError("cache is empty")
        return merge_partials(parts, xp)

    def memory_stats(self) -> dict[str, float]:
        """Return memory usage statistics in bytes.

        Returns:
            Dict with ``cold_bytes``, ``hot_bytes``, ``total_bytes``,
            ``uncompressed_equivalent_bytes``, ``effective_ratio``.
        """
        cold_bytes = sum(c.nbytes() for c in self._cold_keys) + sum(
            c.nbytes() for c in self._cold_values
        )

        hot_bytes = sum(
            k.nbytes + v.nbytes
            for k, v in zip(self._hot_keys, self._hot_values)  # no strict=: py3.9
        )

        total_bytes = cold_bytes + hot_bytes

        # What it would cost uncompressed (float32)
        uncompressed = (
            self._total_len * self.n_heads * self.head_dim * 4 * 2  # float32  # K + V
        )

        return {
            "cold_bytes": float(cold_bytes),
            "hot_bytes": float(hot_bytes),
            "total_bytes": float(total_bytes),
            "uncompressed_equivalent_bytes": float(uncompressed),
            "effective_ratio": float(uncompressed) / max(total_bytes, 1),
        }

    def clear(self) -> None:
        """Reset the cache to empty state."""
        self._hot_keys.clear()
        self._hot_values.clear()
        self._cold_keys.clear()
        self._cold_values.clear()
        self._cold_lengths.clear()
        self._pck_blocks.clear()
        self._pck_fused_ok = None
        self._total_len = 0
