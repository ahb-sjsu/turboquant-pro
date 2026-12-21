# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""
TurboQuant compression for pgvector embeddings.

Applies PolarQuant + Lloyd-Max quantization (Zandieh et al., ICLR 2026)
to compress high-dimensional embeddings stored in PostgreSQL pgvector,
reducing storage from float32 (4 bytes/dim) to ~3 bits/dim (0.375 bytes/dim).

For 1024-dim BGE-M3 embeddings this means:
  - float32: 4096 bytes per embedding
  - TurboQuant 3-bit packed: ~388 bytes per embedding + 4 bytes norm
  - Compression ratio: ~10.5x (float32 baseline) or ~5.2x (float16 baseline)

The compressed representation is stored as bytea in PostgreSQL alongside
the original vector (or replacing it). Similarity search works by:
  1. Compressing the query embedding with the same rotation matrix.
  2. Computing approximate distances in compressed space.
  3. Optionally re-ranking top candidates with exact float32 vectors.

Usage::

    from turboquant_pro.pgvector import TurboQuantPGVector

    tq = TurboQuantPGVector(dim=1024, bits=3, seed=42)

    # Compress a single embedding
    compressed = tq.compress_embedding(embedding_float32)
    # compressed.packed_bytes: bytes object for PostgreSQL bytea
    # compressed.norm: float32 scalar

    # Batch compress
    results = tq.compress_batch(embeddings_array)

    # Search: approximate cosine similarity on compressed vectors
    scores = tq.compressed_cosine_similarity(query_emb, stored_compressed)

    # PostgreSQL integration
    tq.create_compressed_table(conn, "rag_chunks_compressed")
    tq.insert_compressed(conn, "rag_chunks_compressed", ids, embeddings)
    results = tq.search_compressed(conn, "rag_chunks_compressed",
                                    query_emb, top_k=10)
"""

from __future__ import annotations

import logging
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _args
from .codebooks import LEGACY, check_codebook
from .codebooks import codebook as _codebook_table
from .frozen_rng import default_rng as _frozen_rng
from .packed_codes import pack_bits, packed_nbytes, unpack_bits

try:
    import cupy as cp  # type: ignore[import-untyped]

    _HAS_CUPY = True
except ImportError:
    cp = None  # type: ignore[assignment]
    _HAS_CUPY = False

logger = logging.getLogger(__name__)

# Supported random-rotation families. "qr" is the historical default: for
# dim <= 4096 the Q factor of the QR decomposition of a Gaussian matrix (not
# exactly Haar-distributed without a sign correction, which the per-coordinate
# quantization error does not depend on); for dim > 4096 a sign flip plus a
# permutation, which does NOT spread a vector's energy across coordinates.
# "qr" keeps that exact meaning so stored records decode unchanged; new data
# above 4096 dimensions should use "hadamard". "hadamard" is an opt-in
# randomized Fast Walsh-Hadamard rotation:
# an orthogonal transform applied in O(dim log dim) instead of O(dim^2), which
# requires a power-of-two dim. It is recorded in the TQE format so a reader
# reconstructs the exact rotation with no out-of-band metadata.
_ROTATIONS = ("qr", "hadamard")


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _fwht(a: np.ndarray) -> np.ndarray:
    """Unnormalized Fast Walsh-Hadamard Transform along the last axis.

    The last dimension of ``a`` must be a power of two. Returns ``a @ H`` where
    ``H`` is the (symmetric) Hadamard matrix, so ``H @ H = dim * I`` and applying
    ``_fwht`` twice scales by ``dim``. Vectorized over all leading axes; works on
    1-D or 2-D input (single vector or a batch).
    """
    a = np.ascontiguousarray(a, dtype=np.float32)
    shape = a.shape
    d = shape[-1]
    out = a.reshape(-1, d).copy()
    n = out.shape[0]
    h = 1
    while h < d:
        out = out.reshape(n, d // (2 * h), 2, h)
        x = out[:, :, 0, :]
        y = out[:, :, 1, :]
        out = np.stack((x + y, x - y), axis=2).reshape(n, d)
        h *= 2
    return out.reshape(shape)


# The legacy (default) codebook tables, unit scale. Kept under this name for
# callers that import it; see turboquant_pro.codebooks for both tables and why the
# legacy one is not the Lloyd-Max quantizer at 3 and 4 bits.
_CODEBOOKS: dict[int, np.ndarray] = {
    b: _codebook_table(b, LEGACY) for b in (1, 2, 3, 4)
}


@dataclass
class CompressedEmbedding:
    """A single compressed embedding.

    Attributes:
        packed_bytes: Bit-packed quantization indices as raw bytes.
        norm: L2 norm of the original embedding (float32).
        dim: Original embedding dimension.
        bits: Quantization bit width used.
        rotation: Rotation family used ("qr" default, or "hadamard"). Needed to
            reconstruct the exact rotation on decode; carried through the TQE
            format so a reader needs no out-of-band metadata.
        seed: Rotation/codebook seed that produced this record. Load-bearing for
            decode (the rotation is deterministic given the seed), so it travels
            on the object and through the TQE format rather than out-of-band.
        codebook: Scalar codebook the indices refer to (``"legacy"`` default, or
            ``"lloyd-max"``; see :mod:`turboquant_pro.codebooks`). Carried through
            the TQE format (version 3) for the same reason as ``rotation``.
    """

    packed_bytes: bytes
    norm: float
    dim: int
    bits: int
    rotation: str = "qr"
    seed: int = 42
    codebook: str = LEGACY

    @property
    def size_bytes(self) -> int:
        """Total size of the compressed representation in bytes."""
        return len(self.packed_bytes) + 4  # +4 for float32 norm

    @property
    def original_size_bytes(self) -> int:
        """Size of the original float32 embedding in bytes."""
        return self.dim * 4

    @property
    def compression_ratio(self) -> float:
        """Ratio of original to compressed size."""
        return self.original_size_bytes / max(self.size_bytes, 1)

    def to_pgbytea(self, self_describing: bool = False) -> bytes:
        """Serialize to a single bytes object for PostgreSQL bytea storage.

        The default row is ``[4 bytes float32 norm][packed_bytes]``: compact, but
        it records no dimension, bit width, seed, rotation or codebook, so the
        reader must supply them (:meth:`from_pgbytea`). ``self_describing=True``
        writes the row as a TQE1 record (:mod:`turboquant_pro.format`) instead,
        which carries them; :meth:`from_pgbytea` reads both layouts.
        """
        if self_describing:
            from .format import pack

            return pack(self)
        return struct.pack("<f", self.norm) + self.packed_bytes

    @classmethod
    def from_pgbytea(
        cls,
        data: bytes,
        dim: int,
        bits: int,
        *,
        seed: int = 42,
        rotation: str = "qr",
        codebook: str = LEGACY,
    ) -> CompressedEmbedding:
        """Deserialize from PostgreSQL bytea.

        A self-describing row (a TQE1 record) is read with its own parameters;
        ``dim`` and ``bits`` must then agree with it. A compact row carries none,
        so ``dim``, ``bits``, ``seed``, ``rotation`` and ``codebook`` are taken
        as given: pass the writing quantizer's (``TurboQuantPGVector`` does).
        The row's length must match ``dim`` and ``bits``.

        Args:
            data: Raw bytes from PostgreSQL bytea column.
            dim: Original embedding dimension.
            bits: Quantization bit width.

        Returns:
            Reconstructed CompressedEmbedding.
        """
        data = bytes(data)
        if data[:4] == b"TQE1" and len(data) != 4 + packed_nbytes(dim, bits):
            from .format import unpack

            ce, _ = unpack(data)
            if ce.dim != dim or ce.bits != bits:
                raise ValueError(
                    f"bytea row holds a dim={ce.dim}, bits={ce.bits} record; "
                    f"expected dim={dim}, bits={bits}"
                )
            return ce
        want = 4 + packed_nbytes(dim, bits)
        if len(data) != want:
            raise ValueError(
                f"bytea row is {len(data)} bytes; a dim={dim}, bits={bits} row "
                f"is {want} (4-byte norm + codes)"
            )
        norm = struct.unpack("<f", data[:4])[0]
        packed_bytes = data[4:]
        return cls(
            packed_bytes=packed_bytes,
            norm=norm,
            dim=dim,
            bits=bits,
            rotation=rotation,
            seed=seed,
            codebook=codebook,
        )


class TurboQuantPGVector:
    """Compress pgvector embeddings using TurboQuant.

    Applies the same PolarQuant + Lloyd-Max algorithm as TurboQuantKV
    but adapted for standalone embedding vectors (not KV cache tensors).

    The random rotation matrix is deterministic given a seed, so all
    embeddings compressed with the same (dim, bits, seed) parameters
    share the same quantization space and can be compared directly.

    Args:
        dim: Embedding dimension (e.g., 1024 for BGE-M3).
        bits: Quantization width -- 2, 3, or 4.
        seed: Random seed for the rotation matrix.
        rotation: Rotation family. ``"qr"`` (default) is exact and unchanged from
            prior versions. For ``dim <= 4096`` it is the Q factor of a Gaussian
            matrix's QR decomposition. For ``dim > 4096`` it is a sign flip plus
            a permutation, which does not spread energy across coordinates, so
            inputs whose energy sits in a few coordinates quantize poorly there
            (a warning is logged). Use ``"hadamard"`` for new data above 4096
            dimensions. ``"hadamard"`` is an opt-in
            randomized Fast Walsh-Hadamard rotation applied in ``O(dim log dim)``
            rather than materializing and multiplying a ``dim x dim`` matrix; it
            requires a power-of-two ``dim``. The choice is recorded in the TQE
            format (version 2) so decode is exact and self-describing.
        codebook: Scalar codebook. ``"legacy"`` (default) is the table every
            earlier release wrote, so existing data decodes unchanged.
            ``"lloyd-max"`` is the MSE-optimal quantizer for a Gaussian coordinate
            and lowers reconstruction error at 3 and 4 bits (about 24% and 12%
            less MSE). The choice is recorded in the TQE format (version 3).
    """

    def __init__(
        self,
        dim: int = 1024,
        bits: int = 3,
        seed: int = 42,
        rotation: str = "qr",
        codebook: str = LEGACY,
    ) -> None:
        if bits not in _CODEBOOKS:
            raise ValueError(
                f"Unsupported bits={bits}; choose from {sorted(_CODEBOOKS)}"
            )
        check_codebook(codebook)
        if rotation not in _ROTATIONS:
            raise ValueError(
                f"Unsupported rotation={rotation!r}; choose from {list(_ROTATIONS)}"
            )
        if rotation == "hadamard" and not _is_power_of_two(dim):
            raise ValueError(
                f"rotation='hadamard' requires a power-of-two dim; got dim={dim}. "
                "Pad the (PCA-reduced) dimension to the next power of two, or use "
                "rotation='qr'."
            )

        self.dim = dim
        self.bits = bits
        self.seed = seed
        self.rotation = rotation
        self.codebook = codebook
        self.n_centroids = 2**bits

        # Codebook scaled by 1/sqrt(dim)
        raw = _codebook_table(bits, codebook)
        scale = 1.0 / math.sqrt(dim)
        self.centroids = (raw * scale).astype(np.float32)
        self.boundaries = (self.centroids[:-1] + self.centroids[1:]) / 2.0

        # Random rotation, from the frozen generator (FORMAT_SPEC "Rotation
        # derivation"): the same draws np.random.default_rng(seed) made, so stored
        # records decode as before, but no longer tied to NumPy's Generator streams.
        rng = _frozen_rng(seed)
        if rotation == "hadamard":
            # Randomized FWHT: R = (1/sqrt(dim)) H diag(sign), orthogonal and applied
            # in O(dim log dim). The sign flip decorrelates coordinates the plain
            # Hadamard matrix would leave structured.
            self._sign_flip = rng.signs(dim).astype(np.float32)
            self._hadamard_scale = np.float32(1.0 / math.sqrt(dim))
            self._structured = False
        elif dim <= 4096:
            G = rng.standard_normal((dim, dim)).astype(np.float32)
            Q, _ = np.linalg.qr(G)
            self._Pi = Q
            self._Pi_T = Q.T.copy()
            self._structured = False
        else:
            # Legacy branch, kept bit-for-bit so stored "qr" records above 4096
            # dimensions still decode. It spreads no energy across coordinates.
            logger.warning(
                "TurboQuantPGVector: rotation='qr' with dim=%d > 4096 uses a sign "
                "flip plus permutation, which does not spread energy across "
                "coordinates; inputs concentrated in a few coordinates quantize "
                "poorly. For new data use rotation='hadamard' (power-of-two dim, "
                "e.g. after PCA). Existing 'qr' records still decode exactly.",
                dim,
            )
            self._sign_flip = rng.signs(dim).astype(np.float32)
            self._perm = rng.permutation(dim)
            self._inv_perm = np.argsort(self._perm)
            self._structured = True

        if rotation == "hadamard":
            rot_desc = "hadamard"
        elif self._structured:
            rot_desc = "structured"
        else:
            rot_desc = "full_QR"
        logger.info(
            "TurboQuantPGVector: dim=%d, bits=%d, seed=%d, rotation=%s",
            dim,
            bits,
            seed,
            rot_desc,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _check_record(self, compressed: CompressedEmbedding) -> None:
        """Refuse a record this quantizer would decode wrongly: another
        dimension, bit width, seed, rotation or codebook, or codes of the wrong
        length. Each of these decoded to garbage without an error (issue #348)."""
        if int(compressed.dim) != self.dim or int(compressed.bits) != self.bits:
            raise ValueError(
                f"record is dim={compressed.dim}, bits={compressed.bits}; this "
                f"quantizer is dim={self.dim}, bits={self.bits}"
            )
        ce_seed = getattr(compressed, "seed", None)
        if ce_seed is not None and int(ce_seed) != self.seed:
            raise ValueError(
                f"seed mismatch: record was encoded with seed={ce_seed} but this "
                f"quantizer uses seed={self.seed}; its rotation differs, so the "
                "decode would be wrong"
            )
        ce_rot = getattr(compressed, "rotation", "qr")
        if ce_rot != self.rotation:
            raise ValueError(
                f"rotation mismatch: embedding was encoded with rotation={ce_rot!r} "
                f"but this quantizer uses rotation={self.rotation!r}; decode would be "
                "wrong. Rebuild the quantizer with the matching rotation."
            )
        self._check_codebook_matches(compressed)
        want = packed_nbytes(self.dim, self.bits)
        if len(compressed.packed_bytes) != want:
            raise ValueError(
                f"record holds {len(compressed.packed_bytes)} code bytes; "
                f"dim={self.dim} at {self.bits} bits needs {want}"
            )

    def _check_codebook_matches(self, compressed: CompressedEmbedding) -> None:
        """Refuse to decode indices against a codebook they were not written with."""
        ce_cb = getattr(compressed, "codebook", LEGACY)
        if ce_cb != self.codebook:
            raise ValueError(
                f"codebook mismatch: embedding was encoded with codebook={ce_cb!r} "
                f"but this quantizer uses codebook={self.codebook!r}; decode would "
                "be wrong. Rebuild the quantizer with the matching codebook."
            )

    def _rotate(self, x: np.ndarray) -> np.ndarray:
        """Apply random rotation along the last axis."""
        if self.rotation == "hadamard":
            # x @ R^T = fwht(x * sign) / sqrt(dim); R = (1/sqrt(dim)) H diag(sign).
            return _fwht(x * self._sign_flip) * self._hadamard_scale
        if self._structured:
            return (x * self._sign_flip)[..., self._perm]
        return x @ self._Pi_T

    def _unrotate(self, y: np.ndarray) -> np.ndarray:
        """Inverse rotation along the last axis."""
        if self.rotation == "hadamard":
            # y @ R = (fwht(y) / sqrt(dim)) * sign; inverse of _rotate since R is
            # orthogonal (fwht(fwht(v)) == dim * v, sign * sign == 1).
            return _fwht(y) * self._hadamard_scale * self._sign_flip
        if self._structured:
            return y[..., self._inv_perm] / self._sign_flip
        return y @ self._Pi

    def _pack_bits_cpu(self, indices: np.ndarray) -> np.ndarray:
        """Pack b-bit indices into bytes: the stored-format stream packer.

        Delegates to :func:`turboquant_pro.packed_codes.pack_bits` -- the same
        bytes ``TurboQuantKV`` and the TQE1 record use (LSB-first, 3-bit
        padded to 8-value groups), so the ``bytea`` layout is pinned there.
        """
        return pack_bits(indices, self.bits)

    def _unpack_bits_cpu(self, packed: np.ndarray, n_values: int) -> np.ndarray:
        """Inverse of :meth:`_pack_bits_cpu` (see ``packed_codes.unpack_bits``)."""
        return unpack_bits(packed, n_values, self.bits)

    # ------------------------------------------------------------------ #
    # Public API: Single embedding                                        #
    # ------------------------------------------------------------------ #

    def compress_embedding(self, embedding: np.ndarray) -> CompressedEmbedding:
        """Compress a single embedding vector.

        Args:
            embedding: 1D float32 array of shape (dim,).

        Returns:
            CompressedEmbedding with packed bytes and norm.
        """
        embedding = np.asarray(embedding, dtype=np.float32).ravel()
        if len(embedding) != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {len(embedding)}")

        # L2 norm
        norm = float(np.linalg.norm(embedding))

        # Normalize to unit vector
        if norm > 1e-30:
            unit = embedding / norm
        else:
            unit = embedding

        # Rotate
        rotated = self._rotate(unit)

        # Quantize
        indices = np.searchsorted(self.boundaries, rotated).astype(np.uint8)

        # Pack
        packed = self._pack_bits_cpu(indices)

        return CompressedEmbedding(
            packed_bytes=packed.tobytes(),
            norm=norm,
            dim=self.dim,
            bits=self.bits,
            rotation=self.rotation,
            seed=self.seed,
            codebook=self.codebook,
        )

    def decompress_embedding(self, compressed: CompressedEmbedding) -> np.ndarray:
        """Decompress a single embedding back to float32.

        Args:
            compressed: CompressedEmbedding from compress_embedding.

        Returns:
            Approximate float32 embedding of shape (dim,).
        """
        self._check_record(compressed)
        packed = np.frombuffer(compressed.packed_bytes, dtype=np.uint8)
        indices = self._unpack_bits_cpu(packed, compressed.dim)

        # Look up centroids
        y_hat = self.centroids[indices]

        # Inverse rotation
        x_hat = self._unrotate(y_hat)

        # Scale by norm
        x_hat = x_hat * compressed.norm

        return x_hat.astype(np.float32)

    # ------------------------------------------------------------------ #
    # Public API: Batch operations                                        #
    # ------------------------------------------------------------------ #

    def compress_batch(
        self,
        embeddings: np.ndarray,
        *,
        use_gpu: bool = False,
    ) -> list[CompressedEmbedding]:
        """Compress a batch of embeddings.

        Args:
            embeddings: 2D array of shape (n, dim).
            use_gpu: If True and CuPy is available, use GPU-accelerated
                rotation, quantization, and bit-packing kernels.  Falls
                back to CPU automatically if CuPy is not installed.

        Returns:
            List of CompressedEmbedding objects.
        """
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {embeddings.shape[1]}")

        # The fused GPU kernels implement the "qr" rotation only; the Hadamard
        # path stays on the (already O(dim log dim)) CPU FWHT.
        from .cuda_kernels import cuda_device_available

        gpu = use_gpu and cuda_device_available() and self.rotation != "hadamard"

        if gpu:
            return self._compress_batch_gpu(embeddings)

        results = []
        # Vectorized norms
        norms = np.linalg.norm(embeddings, axis=1)

        # Vectorized normalize
        safe_norms = np.maximum(norms, 1e-30)[:, np.newaxis]
        units = embeddings / safe_norms

        # Vectorized rotate
        rotated = self._rotate(units)

        # Vectorized quantize
        # searchsorted works on flattened, then reshape
        indices_flat = np.searchsorted(self.boundaries, rotated.ravel()).astype(
            np.uint8
        )
        indices_2d = indices_flat.reshape(embeddings.shape)

        for i in range(len(embeddings)):
            packed = self._pack_bits_cpu(indices_2d[i])
            results.append(
                CompressedEmbedding(
                    packed_bytes=packed.tobytes(),
                    norm=float(norms[i]),
                    dim=self.dim,
                    bits=self.bits,
                    rotation=self.rotation,
                    seed=self.seed,
                    codebook=self.codebook,
                )
            )

        return results

    def _compress_batch_gpu(self, embeddings: np.ndarray) -> list[CompressedEmbedding]:
        """GPU-accelerated batch compression (internal)."""
        from .cuda_kernels import (
            gpu_batch_quantize,
            gpu_batch_rotate_quantize,
        )

        N = embeddings.shape[0]

        # Transfer to GPU
        emb_d = cp.asarray(embeddings)
        norms_d = cp.linalg.norm(emb_d, axis=1)
        safe_norms_d = cp.maximum(norms_d, 1e-30)[:, cp.newaxis]
        units_d = emb_d / safe_norms_d

        # Fused rotation + quantization (or structured + standalone quantize)
        if not self._structured:
            Pi_T_d = cp.asarray(self._Pi_T)
            bounds_d = cp.asarray(self.boundaries)
            indices_d = gpu_batch_rotate_quantize(units_d, Pi_T_d, bounds_d, self.bits)
        else:
            sign_d = cp.asarray(self._sign_flip)
            perm_d = cp.asarray(self._perm)
            rotated_d = (units_d * sign_d)[:, perm_d]
            bounds_d = cp.asarray(self.boundaries)
            indices_d = gpu_batch_quantize(rotated_d, bounds_d, self.bits)

        # GPU bit-packing per embedding
        norms_h = cp.asnumpy(norms_d)
        indices_h = cp.asnumpy(indices_d)

        results = []
        for i in range(N):
            packed = self._pack_bits_cpu(indices_h[i])
            results.append(
                CompressedEmbedding(
                    packed_bytes=packed.tobytes(),
                    norm=float(norms_h[i]),
                    dim=self.dim,
                    bits=self.bits,
                    rotation=self.rotation,
                    seed=self.seed,
                    codebook=self.codebook,
                )
            )

        return results

    def decompress_batch(
        self, compressed_list: Sequence[CompressedEmbedding]
    ) -> np.ndarray:
        """Decompress a batch of embeddings.

        Args:
            compressed_list: Sequence of CompressedEmbedding objects.

        Returns:
            2D float32 array of shape (n, dim).
        """
        results = np.empty((len(compressed_list), self.dim), dtype=np.float32)
        for i, comp in enumerate(compressed_list):
            results[i] = self.decompress_embedding(comp)
        return results

    # ------------------------------------------------------------------ #
    # Similarity search on compressed representations                     #
    # ------------------------------------------------------------------ #

    def compressed_cosine_similarity(
        self,
        query: np.ndarray,
        compressed_list: Sequence[CompressedEmbedding],
    ) -> np.ndarray:
        """Compute approximate cosine similarity between a query and
        a set of compressed embeddings.

        This decompresses on-the-fly and computes cosine similarity.
        For large-scale search, use the PostgreSQL integration methods.

        Args:
            query: Float32 query embedding of shape (dim,).
            compressed_list: Sequence of compressed embeddings.

        Returns:
            1D array of cosine similarities, shape (n,).
        """
        query = np.asarray(query, dtype=np.float32).ravel()
        decompressed = self.decompress_batch(compressed_list)

        # Cosine similarity
        query_norm = np.linalg.norm(query)
        if query_norm < 1e-30:
            return np.zeros(len(compressed_list), dtype=np.float32)

        doc_norms = np.linalg.norm(decompressed, axis=1)
        dots = decompressed @ query
        denom = np.maximum(doc_norms * query_norm, 1e-30)
        return (dots / denom).astype(np.float32)

    def compressed_l2_distance(
        self,
        query: np.ndarray,
        compressed_list: Sequence[CompressedEmbedding],
    ) -> np.ndarray:
        """Compute approximate L2 (Euclidean) distance between a query and
        a set of compressed embeddings.

        Decompresses each embedding and computes ``||query - x||_2``.
        Smaller is closer (opposite of cosine similarity).

        Args:
            query: Float32 query embedding of shape (dim,).
            compressed_list: Sequence of compressed embeddings.

        Returns:
            1D array of L2 distances, shape (n,), dtype float32.
        """
        query = np.asarray(query, dtype=np.float32).ravel()
        decompressed = self.decompress_batch(compressed_list)
        diffs = decompressed - query
        return np.linalg.norm(diffs, axis=1).astype(np.float32)

    def compressed_inner_product_search(
        self,
        query_indices: np.ndarray,
        query_norm: float,
        stored_indices_list: list[np.ndarray],
        stored_norms: np.ndarray,
    ) -> np.ndarray:
        """Approximate inner product search entirely in compressed
        (index) space.

        Uses centroid lookup to approximate the inner product without
        full decompression. This is faster for large-scale search.

        Args:
            query_indices: Quantized indices of the query, shape (dim,).
            query_norm: L2 norm of the original query.
            stored_indices_list: List of quantized index arrays.
            stored_norms: Array of stored embedding norms, shape (n,).

        Returns:
            Approximate inner product scores, shape (n,).
        """
        # Precompute centroid-centroid inner products
        # For b-bit, this is a (2^b x 2^b) matrix
        cc = np.outer(self.centroids, self.centroids)

        query_codes = query_indices.astype(np.int32)
        scores = np.empty(len(stored_indices_list), dtype=np.float32)

        for i, stored_idx in enumerate(stored_indices_list):
            stored_codes = stored_idx.astype(np.int32)
            # Sum of centroid products for each dimension
            approx_dot = np.sum(cc[query_codes, stored_codes])
            scores[i] = approx_dot * query_norm * stored_norms[i]

        return scores

    # ------------------------------------------------------------------ #
    # PostgreSQL integration                                              #
    # ------------------------------------------------------------------ #

    def create_compressed_table(
        self,
        conn: Any,
        table_name: str,
        id_type: str = "INTEGER",
    ) -> None:
        """Create a PostgreSQL table for compressed embeddings.

        Args:
            conn: psycopg2 connection object.
            table_name: Name of the table to create.
            id_type: SQL type for the id column.
        """
        table_name = _args.sql_name(table_name)
        id_type = _args.sql_type(id_type)
        sql = f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            id {id_type} PRIMARY KEY,
            compressed_embedding BYTEA NOT NULL,
            embedding_dim INTEGER NOT NULL DEFAULT {self.dim},
            embedding_bits INTEGER NOT NULL DEFAULT {self.bits}
        );
        """
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        logger.info("Created compressed table: %s", table_name)

    def insert_compressed(
        self,
        conn: Any,
        table_name: str,
        ids: Sequence[int],
        embeddings: np.ndarray,
        batch_size: int = 1000,
    ) -> int:
        """Compress and insert embeddings into a PostgreSQL table.

        Args:
            conn: psycopg2 connection object.
            table_name: Target table name.
            ids: Sequence of integer IDs.
            embeddings: 2D float32 array, shape (n, dim).
            batch_size: Number of rows per INSERT batch.

        Returns:
            Number of rows inserted.
        """
        table_name = _args.sql_name(table_name)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        n = len(embeddings)
        inserted = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_embs = embeddings[start:end]
            batch_ids = ids[start:end]
            compressed = self.compress_batch(batch_embs)

            with conn.cursor() as cur:
                args_list = []
                for j, comp in enumerate(compressed):
                    bytea = comp.to_pgbytea()
                    args_list.append((batch_ids[j], bytea, self.dim, self.bits))

                from psycopg2.extras import (
                    execute_values,  # type: ignore[import-untyped]
                )

                execute_values(
                    cur,
                    f"INSERT INTO {table_name} "
                    f"(id, compressed_embedding, embedding_dim, embedding_bits) "
                    f"VALUES %s "
                    f"ON CONFLICT (id) DO UPDATE SET "
                    f"compressed_embedding = EXCLUDED.compressed_embedding",
                    args_list,
                )

            conn.commit()
            inserted += end - start
            if inserted % 10000 == 0:
                logger.info("Inserted %d / %d rows", inserted, n)

        logger.info("Inserted %d compressed embeddings into %s", inserted, table_name)
        return inserted

    def search_compressed(
        self,
        conn: Any,
        table_name: str,
        query: np.ndarray,
        top_k: int = 10,
        fetch_limit: int = 0,
    ) -> list[tuple[int, float]]:
        """Search compressed embeddings in PostgreSQL.

        Fetches all compressed embeddings (or up to fetch_limit),
        decompresses and computes cosine similarity, then returns
        top_k results.

        For production use with millions of vectors, combine with
        a pre-filter or an approximate index.

        Args:
            conn: psycopg2 connection object.
            table_name: Table with compressed embeddings.
            query: Float32 query embedding, shape (dim,).
            top_k: Number of results to return.
            fetch_limit: Max rows to fetch (0 = all).

        Returns:
            List of (id, similarity_score) tuples, sorted descending.
        """
        table_name = _args.sql_name(table_name)
        query = np.asarray(query, dtype=np.float32).ravel()

        limit_clause = f" LIMIT {fetch_limit}" if fetch_limit > 0 else ""
        sql = f"SELECT id, compressed_embedding " f"FROM {table_name}" f"{limit_clause}"

        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()

        if not rows:
            return []

        # Decompress all and compute cosine similarity
        ids = []
        compressed_list = []
        for row_id, bytea_data in rows:
            ids.append(row_id)
            # Handle memoryview from psycopg2
            if isinstance(bytea_data, memoryview):
                bytea_data = bytes(bytea_data)
            comp = CompressedEmbedding.from_pgbytea(
                bytea_data,
                self.dim,
                self.bits,
                seed=self.seed,
                rotation=self.rotation,
                codebook=self.codebook,
            )
            compressed_list.append(comp)

        similarities = self.compressed_cosine_similarity(query, compressed_list)

        # Sort by similarity descending, take top_k
        top_indices = np.argsort(-similarities)[:top_k]
        results = [(ids[i], float(similarities[i])) for i in top_indices]

        return results

    # ------------------------------------------------------------------ #
    # Track A (2.0): COPY batch ingestion + in-database calibration       #
    # ------------------------------------------------------------------ #

    def quantizer_fingerprint(self, corpus_tag: str = "") -> str:
        """Content address of this quantizer's decode-relevant configuration.

        The calibration-catalog key component: a stored recall guarantee is
        void the moment (dim, bits, seed, rotation) — or the corpus it was
        measured on — changes. ``corpus_tag`` names the corpus snapshot.
        """
        import hashlib

        blob = f"{self.dim}:{self.bits}:{self.seed}:{self.rotation}:{corpus_tag}"
        return hashlib.sha256(blob.encode()).hexdigest()

    def insert_compressed_copy(
        self,
        conn: Any,
        table_name: str,
        ids: Sequence[int],
        embeddings: np.ndarray,
        chunk: int = 50_000,
    ) -> int:
        """Bulk-load compressed embeddings via ``COPY FROM STDIN`` (text format).

        The Track A ingestion path: one COPY per ``chunk`` rows instead of
        multi-row INSERTs — typically an order of magnitude faster and WAL-
        friendlier for initial loads. Rows are hex-escaped bytea
        (``\\x…``); the payload is exactly :meth:`CompressedEmbedding.to_pgbytea`,
        so :meth:`search_compressed` reads COPY-loaded and INSERT-loaded rows
        identically. Requires an empty/id-disjoint target (COPY cannot
        upsert); use :meth:`insert_compressed` for incremental updates.
        """
        table_name = _args.sql_name(table_name)
        import io

        embeddings = np.asarray(embeddings, dtype=np.float32)
        n = len(embeddings)
        if n != len(ids):
            raise ValueError(f"ids ({len(ids)}) != embeddings ({n})")
        copied = 0
        sql = (
            f"COPY {table_name} "
            f"(id, compressed_embedding, embedding_dim, embedding_bits) "
            f"FROM STDIN"
        )
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            compressed = self.compress_batch(embeddings[start:end])
            buf = io.StringIO()
            for j, comp in enumerate(compressed):
                hexdata = comp.to_pgbytea().hex()
                buf.write(
                    f"{int(ids[start + j])}\t\\\\x{hexdata}\t"
                    f"{self.dim}\t{self.bits}\n"
                )
            buf.seek(0)
            with conn.cursor() as cur:
                cur.copy_expert(sql, buf)
            conn.commit()
            copied += end - start
        logger.info("COPY-loaded %d compressed embeddings into %s", copied, table_name)
        return copied

    # -- calibration catalog (the recall contract, stored in the database) --
    _CALIB_SUFFIX = "_tqp_calibration"

    def create_calibration_table(self, conn: Any, table_name: str) -> str:
        """Create ``<table>_tqp_calibration`` — the in-database recall catalog.

        Schema mirrors the recall contract's key (ROADMAP_2.0): a stored
        guarantee is addressed by *(index fingerprint, query population,
        metric, ground truth, operating-point family, software version)* plus
        (k, operating point) — so a guarantee can never silently go stale:
        a new fingerprint is a new key, and lookups for it simply miss.
        """
        table_name = _args.sql_name(table_name)
        cal = table_name + self._CALIB_SUFFIX
        sql = f"""
        CREATE TABLE IF NOT EXISTS {cal} (
            index_fingerprint TEXT NOT NULL,
            query_population TEXT NOT NULL,
            metric TEXT NOT NULL,
            ground_truth TEXT NOT NULL,
            op_family TEXT NOT NULL,
            software_version TEXT NOT NULL,
            k INTEGER NOT NULL,
            operating_point TEXT NOT NULL,
            measured_recall DOUBLE PRECISION NOT NULL,
            recall_ci_low DOUBLE PRECISION,
            sample_size INTEGER NOT NULL,
            measured_latency_ms DOUBLE PRECISION,
            created_at TEXT NOT NULL,
            PRIMARY KEY (index_fingerprint, query_population, metric,
                         ground_truth, op_family, software_version, k,
                         operating_point)
        );
        """
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        return cal

    def store_calibration(
        self,
        conn: Any,
        table_name: str,
        *,
        index_fingerprint: str,
        k: int,
        sweep: Sequence[dict],
        query_population: str,
        ground_truth: str,
        sample_size: int,
        metric: str = "cosine",
        op_family: str = "oversample",
    ) -> int:
        """Store a measured operating-point sweep under the full contract key.

        ``sweep`` rows: ``{"operating_point": {...}, "recall": float,
        "ci_low": float|None, "latency_ms": float|None}`` — measured offline
        (e.g. the ``tqp query`` ANALYZE machinery) against the NAMED ground
        truth; this method records, it never invents.
        """
        table_name = _args.sql_name(table_name)
        import datetime
        import json as _json

        from turboquant_pro import __version__

        cal = table_name + self._CALIB_SUFFIX
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        rows = 0
        with conn.cursor() as cur:
            for point in sweep:
                cur.execute(
                    f"INSERT INTO {cal} VALUES "
                    f"(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                    f"ON CONFLICT (index_fingerprint, query_population, metric,"
                    f" ground_truth, op_family, software_version, k,"
                    f" operating_point) DO UPDATE SET "
                    f"measured_recall = EXCLUDED.measured_recall, "
                    f"recall_ci_low = EXCLUDED.recall_ci_low, "
                    f"sample_size = EXCLUDED.sample_size, "
                    f"measured_latency_ms = EXCLUDED.measured_latency_ms, "
                    f"created_at = EXCLUDED.created_at",
                    (
                        index_fingerprint,
                        query_population,
                        metric,
                        ground_truth,
                        op_family,
                        __version__,
                        int(k),
                        _json.dumps(point["operating_point"], sort_keys=True),
                        float(point["recall"]),
                        point.get("ci_low"),
                        int(sample_size),
                        point.get("latency_ms"),
                        now,
                    ),
                )
                rows += 1
        conn.commit()
        return rows

    def plan_operating_point(
        self,
        conn: Any,
        table_name: str,
        *,
        index_fingerprint: str,
        k: int,
        min_recall: float,
        use_ci_low: bool = True,
        metric: str = "cosine",
    ) -> dict:
        """Pick the cheapest catalogued operating point meeting ``min_recall``.

        Contract semantics: the target compares against ``recall_ci_low`` when
        available (a lower confidence bound, per the recall contract) else the
        point estimate; rows exist only under the exact fingerprint, so a
        stale index silently yields *no rows* — and this method then raises
        rather than guessing. An infeasible target names the best achievable.
        """
        table_name = _args.sql_name(table_name)
        import json as _json

        cal = table_name + self._CALIB_SUFFIX
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT operating_point, measured_recall, recall_ci_low, "
                f"measured_latency_ms FROM {cal} "
                f"WHERE index_fingerprint = %s AND k = %s AND metric = %s",
                (index_fingerprint, int(k), metric),
            )
            rows = cur.fetchall()
        if not rows:
            raise LookupError(
                f"no calibration for fingerprint {index_fingerprint[:12]}… at "
                f"k={k} — run and store a sweep first (a recall target without "
                "a matching calibration is a guess, and we don't guess)"
            )
        scored = []
        for op_json, recall, ci_low, latency in rows:
            bound = ci_low if (use_ci_low and ci_low is not None) else recall
            scored.append(
                {
                    "operating_point": _json.loads(op_json),
                    "recall": float(recall),
                    "bound": float(bound),
                    "latency_ms": latency,
                }
            )
        feasible = [s for s in scored if s["bound"] >= min_recall]
        if not feasible:
            best = max(scored, key=lambda s: s["bound"])
            raise ValueError(
                f"min_recall={min_recall} infeasible under this calibration; "
                f"best achievable bound is {best['bound']:.4f} at "
                f"{best['operating_point']}"
            )
        # Cheapest = lowest measured latency when known, else smallest
        # oversample factor.
        return min(
            feasible,
            key=lambda s: (
                s["latency_ms"] if s["latency_ms"] is not None else float("inf"),
                s["operating_point"].get("oversample", 1),
            ),
        )

    def search_compressed_planned(
        self,
        conn: Any,
        table_name: str,
        query: np.ndarray,
        *,
        k: int = 10,
        min_recall: float,
        index_fingerprint: str,
        metric: str = "cosine",
    ) -> tuple[list[tuple[int, float]], dict]:
        """Declared-recall search: plan from the catalog, then execute.

        Returns ``(results, plan)`` so callers can log which operating point
        honoured the target. The plan's ``oversample`` widens the compressed-
        domain candidate pool before the final top-k cut, matching how the
        calibration was measured.
        """
        table_name = _args.sql_name(table_name)
        plan = self.plan_operating_point(
            conn,
            table_name,
            index_fingerprint=index_fingerprint,
            k=k,
            min_recall=min_recall,
            metric=metric,
        )
        oversample = int(plan["operating_point"].get("oversample", 1))
        pool = self.search_compressed(conn, table_name, query, top_k=k * oversample)
        return pool[:k], plan

    # ------------------------------------------------------------------ #
    # Storage statistics                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def estimate_storage(
        n_embeddings: int,
        dim: int = 1024,
        bits: int = 3,
    ) -> dict[str, float]:
        """Estimate storage savings for compressed embeddings.

        Args:
            n_embeddings: Number of embedding vectors.
            dim: Embedding dimension.
            bits: Quantization bit width.

        Returns:
            Dict with storage estimates in MB and compression ratio.
        """
        # float32 original
        original_bytes = n_embeddings * dim * 4
        # Compressed: packed bits + float32 norm per embedding
        packed_bytes_per = packed_nbytes(dim, bits)  # exact, group-padded
        compressed_bytes = n_embeddings * (packed_bytes_per + 4)

        return {
            "n_embeddings": n_embeddings,
            "original_mb": round(original_bytes / (1024**2), 1),
            "compressed_mb": round(compressed_bytes / (1024**2), 1),
            "ratio": round(original_bytes / max(compressed_bytes, 1), 2),
            "saved_mb": round((original_bytes - compressed_bytes) / (1024**2), 1),
        }
