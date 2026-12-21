# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""
Compressed HNSW (Hierarchical Navigable Small World) graph index.

A pure-Python HNSW implementation where each node stores a
``CompressedEmbedding`` instead of a float32 vector.  Distance computation
during graph traversal uses a precomputed centroid-centroid inner-product
lookup table, avoiding full decompression and making traversal proportional
to the number of *index lookups* rather than floating-point MACs.

When reranking is enabled (the default), the top candidates are
decompressed to float32 and scored with exact cosine similarity against
the raw query, recovering most of the accuracy lost to quantization.

Usage::

    from turboquant_pro.pgvector import TurboQuantPGVector
    from turboquant_pro.hnsw import CompressedHNSW

    tq = TurboQuantPGVector(dim=1024, bits=3, seed=42)
    index = CompressedHNSW(tq, M=16, ef_construction=200)

    index.insert(0, embedding_0)
    index.insert(1, embedding_1)

    results = index.search(query_embedding, k=10)
    # [(id, score), ...] sorted by descending similarity
"""

from __future__ import annotations

import heapq
import logging
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import _args, _atomic
from .ans_codec import ANSCodec
from .packed_codes import packed_nbytes
from .pgvector import CompressedEmbedding, TurboQuantPGVector
from .telemetry import trace as _trace

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Data structures                                                     #
# ------------------------------------------------------------------ #


@dataclass
class HNSWNode:
    """A single node in the HNSW graph.

    Attributes:
        id: External vector ID.
        compressed: Stored compressed embedding.
        indices: Cached unpacked uint8 quantization indices of shape
            ``(dim,)`` used for fast lookup-table distance computation.
        norm: L2 norm of the original embedding.
        neighbors: Neighbor lists per layer.  ``neighbors[layer]`` is a
            list of ``(node_id, distance)`` tuples.
    """

    id: int
    compressed: CompressedEmbedding
    indices: np.ndarray
    norm: float
    neighbors: list[list[tuple[int, float]]] = field(default_factory=list)


# ------------------------------------------------------------------ #
# Compressed HNSW index                                               #
# ------------------------------------------------------------------ #


class CompressedHNSW:
    """HNSW graph index backed by TurboQuant compressed embeddings.

    All graph-traversal distances are computed via a centroid-centroid
    inner-product lookup table (size ``n_centroids x n_centroids``),
    making each distance evaluation O(dim) integer table lookups plus
    one multiply -- roughly 4-8x faster than float32 dot products on
    the same dimensionality.

    Args:
        tq: A configured ``TurboQuantPGVector`` instance that defines
            the compression parameters (dim, bits, rotation matrix,
            codebook).
        M: Maximum number of neighbors per node per layer (layer > 0).
            Layer 0 uses ``2 * M``.
        ef_construction: Size of the dynamic candidate list during
            insertion (larger = better recall, slower build).
        max_layer: Not used for clamping; included for future
            compatibility.
        rerank_factor: When reranking, decompress the top
            ``k * rerank_factor`` candidates for exact scoring.
        seed: Random seed for reproducible layer assignment.
    """

    def __init__(
        self,
        tq: TurboQuantPGVector,
        M: int = 16,
        ef_construction: int = 200,
        max_layer: int = 0,
        rerank_factor: int = 3,
        seed: int = 42,
    ) -> None:
        if int(M) < 2:
            raise ValueError(f"M must be at least 2 (level factor 1/ln M), got {M}")
        if not (int(M) < 2**16 and 0 < int(ef_construction) < 2**16):
            raise ValueError("M and ef_construction must fit the file's uint16")
        if not (0 < tq.dim < 2**16 and 0 <= tq.seed < 2**32):
            raise ValueError(
                f"the file stores dim as uint16 and seed as uint32; got "
                f"dim={tq.dim}, seed={tq.seed}"
            )
        self._tq = tq
        self._M = M
        self._ef_construction = ef_construction
        self._rerank_factor = rerank_factor

        # Layer-0 gets double the connections for better recall.
        self._M_max: int = M
        self._M_max0: int = 2 * M

        # Level generation factor (Malkov & Yashunin, 2018).
        self._ml: float = 1.0 / math.log(M)

        # Precomputed centroid-centroid inner-product table.
        # For 3-bit quantization this is an 8x8 matrix.
        self._cc_table: np.ndarray = np.outer(tq.centroids, tq.centroids).astype(
            np.float32
        )

        # Node storage
        self._nodes: dict[int, HNSWNode] = {}
        self._entry_point: int | None = None
        self._top_layer: int = -1

        # Incremental persistence state. ``_file_records`` is the number of node
        # records in the file (a node rewritten by append() has more than one;
        # the last wins on load). ``_dirty`` holds saved nodes whose neighbour
        # lists changed since they were last written.
        self._persist_path: str | None = None
        self._last_saved_count: int = 0
        self._file_records: int = 0
        self._dirty: set[int] = set()

        # Deterministic RNG for layer selection.
        self._rng: np.random.Generator = np.random.default_rng(seed)

        logger.info(
            "CompressedHNSW: dim=%d, bits=%d, M=%d, ef_construction=%d, "
            "cc_table=%s, rerank_factor=%d",
            tq.dim,
            tq.bits,
            M,
            ef_construction,
            self._cc_table.shape,
            rerank_factor,
        )

    # ------------------------------------------------------------------ #
    # Properties                                                          #
    # ------------------------------------------------------------------ #

    @property
    def n_vectors(self) -> int:
        """Number of vectors currently stored in the index."""
        return len(self._nodes)

    # ------------------------------------------------------------------ #
    # Distance helpers                                                    #
    # ------------------------------------------------------------------ #

    def _compressed_distance(
        self,
        indices_a: np.ndarray,
        norm_a: float,
        indices_b: np.ndarray,
        norm_b: float,
    ) -> float:
        """Approximate cosine distance using the lookup table.

        The centroid-centroid table stores ``c_i * c_j`` for every pair
        of codebook entries.  Because embeddings are normalised to unit
        vectors before rotation and quantization, summing the table
        entries along the dimension axis directly yields the approximate
        cosine similarity of the two original vectors::

            approx_cosine = sum(cc_table[a_i, b_i])

        The norms stored in ``CompressedEmbedding`` are retained for
        optional inner-product scoring but are **not** used in cosine
        distance computation.

        Returns:
            Approximate cosine distance in ``[0, 2]``.
        """
        approx_ip = float(np.sum(self._cc_table[indices_a, indices_b]))
        # The centroids already incorporate 1/sqrt(dim) scaling and the
        # embeddings are normalised to unit vectors before rotation, so
        # approx_ip is already the approximate cosine similarity.  The
        # norms are only needed for inner-product distance (not used here).
        return 1.0 - approx_ip

    # ------------------------------------------------------------------ #
    # Layer selection                                                      #
    # ------------------------------------------------------------------ #

    def _select_layer(self) -> int:
        """Sample a random insertion layer.

        Uses the standard HNSW formula:
        ``floor(-ln(uniform(0,1)) * m_l)``
        """
        return int(-math.log(self._rng.random()) * self._ml)

    # ------------------------------------------------------------------ #
    # Core HNSW search within a single layer                              #
    # ------------------------------------------------------------------ #

    def _search_layer(
        self,
        query_indices: np.ndarray,
        query_norm: float,
        entry_id: int,
        ef: int,
        layer: int,
    ) -> list[tuple[float, int]]:
        """Greedy beam search within a single layer.

        Uses a min-heap for candidates (next to explore) and a max-heap
        for the result set (capped at *ef*).

        Args:
            query_indices: Unpacked uint8 quantization indices of the
                query vector.
            query_norm: L2 norm of the original query.
            entry_id: Node ID to start the search from.
            ef: Size of the dynamic candidate list.
            layer: Which layer of each node's neighbor list to traverse.

        Returns:
            List of ``(distance, node_id)`` sorted ascending by
            distance.
        """
        entry_node = self._nodes[entry_id]
        d_entry = self._compressed_distance(
            query_indices,
            query_norm,
            entry_node.indices,
            entry_node.norm,
        )

        # candidates: min-heap  (distance, node_id)
        candidates: list[tuple[float, int]] = [(d_entry, entry_id)]
        # results:   max-heap   (-distance, node_id)  — so we can pop the worst
        results: list[tuple[float, int]] = [(-d_entry, entry_id)]

        visited: set[int] = {entry_id}

        while candidates:
            d_c, c_id = heapq.heappop(candidates)

            # If the closest candidate is farther than the worst result,
            # we can stop.
            worst_dist = -results[0][0]
            if d_c > worst_dist:
                break

            c_node = self._nodes[c_id]
            if layer < len(c_node.neighbors):
                for neighbor_id, _ in c_node.neighbors[layer]:
                    if neighbor_id in visited:
                        continue
                    visited.add(neighbor_id)

                    n_node = self._nodes[neighbor_id]
                    d_n = self._compressed_distance(
                        query_indices,
                        query_norm,
                        n_node.indices,
                        n_node.norm,
                    )

                    worst_dist = -results[0][0]
                    if d_n < worst_dist or len(results) < ef:
                        heapq.heappush(candidates, (d_n, neighbor_id))
                        heapq.heappush(results, (-d_n, neighbor_id))
                        if len(results) > ef:
                            heapq.heappop(results)

        # Convert max-heap to sorted ascending list.
        out = [(abs(neg_d), nid) for neg_d, nid in results]
        out.sort(key=lambda x: x[0])
        return out

    # ------------------------------------------------------------------ #
    # Neighbor selection                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _select_neighbors(
        candidates: list[tuple[float, int]],
        M: int,
    ) -> list[tuple[float, int]]:
        """Simple nearest-M selection from *candidates*.

        Args:
            candidates: List of ``(distance, node_id)``.
            M: Maximum number of neighbors to retain.

        Returns:
            The *M* closest candidates, sorted ascending by distance.
        """
        candidates.sort(key=lambda x: x[0])
        return candidates[:M]

    # ------------------------------------------------------------------ #
    # Insertion                                                            #
    # ------------------------------------------------------------------ #

    def insert(self, id: int, embedding: np.ndarray) -> None:  # noqa: A002
        """Insert a single vector into the HNSW index.

        The embedding is compressed, quantization indices are unpacked
        for fast lookup-table distance, and the node is wired into the
        graph using the standard HNSW algorithm.

        Args:
            id: External vector ID: unique, and a non-negative int32 (the
                file stores ids as int32 and uses -1 for "no entry point").
            embedding: Raw float32 embedding of shape ``(dim,)``.
        """
        if isinstance(id, bool) or not isinstance(id, (int, np.integer)):
            raise TypeError(f"id must be an integer, got {type(id).__name__}")
        id = int(id)  # noqa: A001
        if not 0 <= id < 2**31:
            raise ValueError(f"id must be in [0, 2**31), got {id}")
        if id in self._nodes:
            raise ValueError(f"id {id} is already in the index")
        embedding = np.asarray(embedding, dtype=np.float32).ravel()

        # 1. Compress
        compressed = self._tq.compress_embedding(embedding)

        # 2. Unpack indices for fast lookup-table distance
        packed = np.frombuffer(compressed.packed_bytes, dtype=np.uint8)
        indices = self._tq._unpack_bits_cpu(packed, self._tq.dim)

        norm = compressed.norm

        # 3. Select random layer for this node
        node_layer = self._select_layer()

        # Create the node with empty neighbor lists for each layer
        node = HNSWNode(
            id=id,
            compressed=compressed,
            indices=indices,
            norm=norm,
            neighbors=[[] for _ in range(node_layer + 1)],
        )
        self._nodes[id] = node

        # 4. Handle first insertion
        if self._entry_point is None:
            self._entry_point = id
            self._top_layer = node_layer
            return

        # 5. Greedy descent from the top layer to one above the
        #    insertion layer.
        current_ep = self._entry_point
        for layer in range(self._top_layer, node_layer, -1):
            results = self._search_layer(
                indices,
                norm,
                current_ep,
                ef=1,
                layer=layer,
            )
            current_ep = results[0][1]  # closest node

        # 6. Insert at each layer from node_layer down to 0.
        for layer in range(min(node_layer, self._top_layer), -1, -1):
            results = self._search_layer(
                indices,
                norm,
                current_ep,
                ef=self._ef_construction,
                layer=layer,
            )

            M_max = self._M_max0 if layer == 0 else self._M_max

            neighbors = self._select_neighbors(results, M_max)

            # Store forward edges (new node -> neighbors).
            node.neighbors[layer] = [(nid, dist) for dist, nid in neighbors]

            # Store backward edges (neighbors -> new node) and prune.
            for dist, nid in neighbors:
                n_node = self._nodes[nid]

                # Ensure the neighbor has enough layers allocated.
                while len(n_node.neighbors) <= layer:
                    n_node.neighbors.append([])

                n_node.neighbors[layer].append((id, dist))
                self._dirty.add(nid)  # its saved record no longer matches

                # Prune if over capacity.
                if len(n_node.neighbors[layer]) > M_max:
                    # Re-sort by distance and keep the closest M_max.
                    n_node.neighbors[layer].sort(key=lambda x: x[1])
                    n_node.neighbors[layer] = n_node.neighbors[layer][:M_max]

            # Use the closest result as the entry point for the next layer.
            current_ep = results[0][1]

        # 7. Update global entry point if this node is the new tallest.
        if node_layer > self._top_layer:
            self._entry_point = id
            self._top_layer = node_layer

    # ------------------------------------------------------------------ #
    # Search                                                               #
    # ------------------------------------------------------------------ #

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        ef: int = 0,
        rerank: bool = True,
    ) -> list[tuple[int, float]]:
        """Search the HNSW index for the *k* nearest neighbors.

        Args:
            query: Raw float32 query embedding of shape ``(dim,)``.
            k: Number of results to return.
            ef: Search beam width.  Defaults to ``max(k, ef_construction)``
                when set to 0.
            rerank: If ``True``, decompress the top
                ``k * rerank_factor`` candidates and compute exact
                cosine similarity against the raw *query*.

        Returns:
            List of ``(id, score)`` tuples sorted by **descending**
            similarity (score = 1 - distance).
        """
        k = _args.check_k(k)
        if self._entry_point is None:
            return []

        query = np.asarray(query, dtype=np.float32).ravel()

        if ef == 0:
            ef = max(k, self._ef_construction)

        tr = _trace.begin(
            "CompressedHNSW.search",
            query[None, :],
            self._trace_identity(),
            k=k,
            ef=ef,
            rerank=bool(rerank),
        )
        out = self._search(query, k, ef, rerank, tr)
        if tr:
            ids = np.array([[nid for nid, _ in out]], dtype=np.int64)
            sc = np.array([[s for _, s in out]], dtype=np.float32)
            # A rerank here rescores decompressed vectors, not originals, so its
            # output is reported as approximate and no agreement is claimed.
            tr.results(ids, sc, k=k)
            tr.finish()
        return out

    def _trace_identity(self) -> dict:
        """What a trace needs to name this index (no payload)."""
        return {
            "kind": "CompressedHNSW",
            "rows": int(len(self._nodes)),
            "dim": int(self._tq.dim),
            "metric": "cosine",
            "M": int(self._M),
            "top_layer": int(self._top_layer),
        }

    def _search(self, query, k, ef, rerank, tr):
        # 1. Compress the query to get indices.
        compressed_q = self._tq.compress_embedding(query)
        packed_q = np.frombuffer(compressed_q.packed_bytes, dtype=np.uint8)
        q_indices = self._tq._unpack_bits_cpu(packed_q, self._tq.dim)
        q_norm = compressed_q.norm
        if tr:
            tr.lap("encode")

        # 2. Traverse from the top layer down to layer 1 with ef=1.
        current_ep = self._entry_point
        for layer in range(self._top_layer, 0, -1):
            results = self._search_layer(
                q_indices,
                q_norm,
                current_ep,
                ef=1,
                layer=layer,
            )
            current_ep = results[0][1]

        # 3. Search layer 0 with full ef.
        results = self._search_layer(
            q_indices,
            q_norm,
            current_ep,
            ef=ef,
            layer=0,
        )
        if tr:
            tr.lap("scan", candidates=len(results), rows=len(self._nodes))

        # 4. Optionally rerank with exact cosine similarity.
        if rerank:
            n_rerank = min(len(results), k * self._rerank_factor)
            candidates = results[:n_rerank]

            # Decompress candidates and compute exact cosine.
            query_norm = float(np.linalg.norm(query))
            if query_norm < 1e-30:
                return [(nid, 0.0) for _, nid in candidates[:k]]

            scored: list[tuple[int, float]] = []
            for _, nid in candidates:
                node = self._nodes[nid]
                decompressed = self._tq.decompress_embedding(node.compressed)
                doc_norm = float(np.linalg.norm(decompressed))
                if doc_norm < 1e-30:
                    scored.append((nid, 0.0))
                    continue
                sim = float(np.dot(query, decompressed) / (query_norm * doc_norm))
                scored.append((nid, sim))

            scored.sort(key=lambda x: x[1], reverse=True)
            if tr:  # against decompressed vectors: a reconstruction, not originals
                tr.lap("rerank", candidates=int(n_rerank), basis="reconstruction")
            return scored[:k]

        # No reranking -- return approximate scores.
        out: list[tuple[int, float]] = []
        for dist, nid in results[:k]:
            out.append((nid, 1.0 - dist))

        out.sort(key=lambda x: x[1], reverse=True)
        return out

    # ------------------------------------------------------------------ #
    # Batch insertion                                                      #
    # ------------------------------------------------------------------ #

    def batch_insert(
        self,
        ids: list[int] | np.ndarray,
        embeddings: np.ndarray,
    ) -> int:
        """Insert multiple vectors into the index.

        Args:
            ids: Sequence of external vector IDs (one per embedding).
            embeddings: 2D float32 array of shape ``(n, dim)``.

        Returns:
            Number of vectors successfully inserted.
        """
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        count = 0
        for i, vec_id in enumerate(ids):
            self.insert(int(vec_id), embeddings[i])
            count += 1

        logger.info(
            "batch_insert: added %d vectors (total: %d)",
            count,
            self.n_vectors,
        )
        return count

    # ------------------------------------------------------------------ #
    # Memory and statistics                                                #
    # ------------------------------------------------------------------ #

    def memory_usage_bytes(self) -> dict[str, int]:
        """Estimate the in-memory footprint of the index.

        Accounts for compressed embedding bytes, cached uint8 indices,
        and neighbor-list overhead.  Reports both uncompressed and
        compressed graph sizes so users can see the benefit of ANS
        neighbor-list compression.

        Returns:
            Dictionary with ``embeddings``, ``indices``,
            ``graph_uncompressed``, ``graph_compressed``, and ``total``
            (using uncompressed graph size for the in-memory total).
        """
        codec = ANSCodec()
        emb_bytes = 0
        idx_bytes = 0
        graph_uncompressed = 0
        graph_compressed = 0

        for node in self._nodes.values():
            # Compressed packed bytes + 4 bytes for norm
            emb_bytes += len(node.compressed.packed_bytes) + 4
            # Cached indices array (uint8, dim elements)
            idx_bytes += node.indices.nbytes
            # Neighbor lists: each entry is (int id, float dist).
            # Uncompressed: 12 bytes per edge (8-byte int + 4-byte float).
            for layer_neighbors in node.neighbors:
                graph_uncompressed += len(layer_neighbors) * 12
                graph_compressed += codec.compressed_size(layer_neighbors)

        total = emb_bytes + idx_bytes + graph_uncompressed
        return {
            "embeddings": emb_bytes,
            "indices": idx_bytes,
            "graph_uncompressed": graph_uncompressed,
            "graph_compressed": graph_compressed,
            "total": total,
        }

    def stats(self) -> dict:
        """Return summary statistics for the index.

        Returns:
            Dictionary with ``n_vectors``, ``top_layer``,
            ``memory_bytes``, ``avg_neighbors_layer0``, and
            ``entry_point``.
        """
        n = self.n_vectors

        # Average neighbor count at layer 0.
        if n > 0:
            total_neighbors_l0 = sum(
                len(node.neighbors[0])
                for node in self._nodes.values()
                if len(node.neighbors) > 0
            )
            avg_neighbors_l0 = total_neighbors_l0 / n
        else:
            avg_neighbors_l0 = 0.0

        mem = self.memory_usage_bytes()
        return {
            "n_vectors": n,
            "top_layer": self._top_layer,
            "memory_bytes": mem["total"],
            "memory_detail": mem,
            "avg_neighbors_layer0": round(avg_neighbors_l0, 2),
            "entry_point": self._entry_point,
        }

    # ------------------------------------------------------------------ #
    # Save / Load with compressed graph                                    #
    # ------------------------------------------------------------------ #

    _MAGIC = b"TQHNSW02"  # 02 adds rotation and codebook; 01 is still read
    _MAGIC_V1 = b"TQHNSW01"

    def save(self, path: str) -> None:
        """Serialize the entire index to a binary file.

        Format::

            [8 bytes]  magic ``b"TQHNSW01"``
            [2 bytes]  M (uint16 LE)
            [2 bytes]  ef_construction (uint16 LE)
            [4 bytes]  top_layer (int32 LE)
            [4 bytes]  entry_point (int32 LE, -1 if None)
            [4 bytes]  record count (uint32 LE; append() can write a node
                       again, and the last record of an id wins)
            [2 bytes]  dim (uint16 LE)
            [1 byte]   bits (uint8)
            [4 bytes]  seed (uint32 LE)
            [1 byte]   rotation name length, then the name (UTF-8)   (02 only)
            [1 byte]   codebook name length, then the name (UTF-8)   (02 only)
            --- per node (repeated n_vectors times) ---
            [4 bytes]  node_id (int32 LE)
            [4 bytes]  norm (float32 LE)
            [2 bytes]  packed_bytes_len (uint16 LE)
            [N bytes]  packed_bytes
            [1 byte]   n_layers (uint8)
            --- per layer ---
            [2 bytes]  encoded_neighbor_bytes_len (uint16 LE)
            [M bytes]  ANS-compressed neighbor list

        Args:
            path: File path to write.
        """
        codec = ANSCodec()

        with _atomic.atomic_open(path, "wb") as f:
            # Header
            f.write(self._MAGIC)
            f.write(struct.pack("<HH", self._M, self._ef_construction))
            f.write(struct.pack("<i", self._top_layer))
            ep = self._entry_point if self._entry_point is not None else -1
            f.write(struct.pack("<i", ep))
            f.write(struct.pack("<I", len(self._nodes)))
            f.write(struct.pack("<HBI", self._tq.dim, self._tq.bits, self._tq.seed))
            for name in (self._tq.rotation, self._tq.codebook):
                raw = str(name).encode("utf-8")
                f.write(struct.pack("<B", len(raw)) + raw)

            # Nodes
            for node_id, node in self._nodes.items():
                f.write(struct.pack("<i", node_id))
                f.write(struct.pack("<f", node.norm))
                packed = node.compressed.packed_bytes
                f.write(struct.pack("<H", len(packed)))
                f.write(packed)

                n_layers = len(node.neighbors)
                f.write(struct.pack("<B", n_layers))
                for layer_neighbors in node.neighbors:
                    encoded = codec.encode_neighbor_list(layer_neighbors)
                    f.write(struct.pack("<H", len(encoded)))
                    f.write(encoded)

        self._persist_path = path
        self._last_saved_count = len(self._nodes)
        self._file_records = len(self._nodes)
        self._dirty.clear()

        logger.info(
            "Saved HNSW index to %s (%d vectors, %d bytes)",
            path,
            len(self._nodes),
            Path(path).stat().st_size,
        )

    @classmethod
    def load(cls, path: str, tq: TurboQuantPGVector) -> CompressedHNSW:
        """Deserialize an HNSW index from a binary file.

        The caller must provide a ``TurboQuantPGVector`` instance with
        matching ``(dim, bits, seed)`` parameters.  These are validated
        against the file header.

        Args:
            path: File path to read.
            tq: A configured ``TurboQuantPGVector`` instance.

        Returns:
            A fully reconstructed ``CompressedHNSW`` index.

        Raises:
            ValueError: If the file magic or TQ parameters do not match, or
                the file is truncated or malformed.
        """
        try:
            return cls._load(path, tq)
        except (struct.error, UnicodeDecodeError, IndexError, KeyError) as e:
            raise ValueError(
                f"{path}: truncated or malformed TQHNSW file ({type(e).__name__}: {e})"
            ) from e

    @classmethod
    def _load(cls, path: str, tq: TurboQuantPGVector) -> CompressedHNSW:
        codec = ANSCodec()

        with open(path, "rb") as f:
            magic = f.read(8)
            if magic not in (cls._MAGIC, cls._MAGIC_V1):
                raise ValueError(f"Invalid magic: {magic!r} (expected {cls._MAGIC!r})")

            M, ef_construction = struct.unpack("<HH", f.read(4))
            top_layer = struct.unpack("<i", f.read(4))[0]
            entry_point_raw = struct.unpack("<i", f.read(4))[0]
            entry_point: int | None = None if entry_point_raw == -1 else entry_point_raw
            n_vectors = struct.unpack("<I", f.read(4))[0]
            dim, bits, seed = struct.unpack("<HBI", f.read(7))

            # Validate TQ parameters. A version-1 file records no rotation or
            # codebook, so for it the caller's are taken on trust.
            rotation = getattr(tq, "rotation", "qr")
            codebook = getattr(tq, "codebook", "legacy")
            if magic == cls._MAGIC:
                names = []
                for _ in range(2):
                    (n,) = struct.unpack("<B", f.read(1))
                    names.append(f.read(n).decode("utf-8"))
                rotation_f, codebook_f = names
            else:
                rotation_f, codebook_f = rotation, codebook
            if (dim, bits, seed, rotation_f, codebook_f) != (
                tq.dim,
                tq.bits,
                tq.seed,
                rotation,
                codebook,
            ):
                raise ValueError(
                    f"TQ parameter mismatch: file has (dim={dim}, bits={bits}, "
                    f"seed={seed}, rotation={rotation_f!r}, codebook={codebook_f!r}), "
                    f"tq has (dim={tq.dim}, bits={tq.bits}, seed={tq.seed}, "
                    f"rotation={rotation!r}, codebook={codebook!r})"
                )

            index = cls(tq, M=M, ef_construction=ef_construction)
            code_len = packed_nbytes(dim, bits)
            index._top_layer = top_layer
            index._entry_point = entry_point

            for _ in range(n_vectors):
                node_id = struct.unpack("<i", f.read(4))[0]
                norm = struct.unpack("<f", f.read(4))[0]
                packed_len = struct.unpack("<H", f.read(2))[0]
                packed_bytes = f.read(packed_len)
                if packed_len != code_len or len(packed_bytes) != code_len:
                    raise ValueError(
                        f"{path}: node {node_id} holds {len(packed_bytes)} code "
                        f"bytes; dim={dim} at {bits} bits needs {code_len}"
                    )

                compressed = CompressedEmbedding(
                    packed_bytes=packed_bytes,
                    norm=norm,
                    dim=dim,
                    bits=bits,
                    seed=seed,
                    rotation=rotation,
                    codebook=codebook,
                )

                # Unpack indices for fast lookup-table distance.
                packed_arr = np.frombuffer(packed_bytes, dtype=np.uint8)
                indices = tq._unpack_bits_cpu(packed_arr, dim)

                n_layers = struct.unpack("<B", f.read(1))[0]
                neighbors: list[list[tuple[int, float]]] = []
                for _ in range(n_layers):
                    enc_len = struct.unpack("<H", f.read(2))[0]
                    enc_data = f.read(enc_len)
                    layer_neighbors = codec.decode_neighbor_list(enc_data)
                    neighbors.append(layer_neighbors)

                node = HNSWNode(
                    id=node_id,
                    compressed=compressed,
                    indices=indices,
                    norm=norm,
                    neighbors=neighbors,
                )
                index._nodes[node_id] = node

        logger.info(
            "Loaded HNSW index from %s (%d vectors, top_layer=%d)",
            path,
            n_vectors,
            top_layer,
        )
        return index

    # ------------------------------------------------------------------ #
    # Incremental persistence                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def open(cls, path: str, tq: TurboQuantPGVector) -> CompressedHNSW:
        """Open an existing index file for incremental use.

        Loads the full index into memory (identical to :meth:`load`) but
        also records the file path and current vector count so that
        subsequent :meth:`append` or :meth:`sync` calls can persist only
        the delta.

        Args:
            path: File path of an existing HNSW index.
            tq: A configured ``TurboQuantPGVector`` instance with matching
                parameters.

        Returns:
            A ``CompressedHNSW`` index ready for incremental inserts and
            appends.
        """
        index = cls.load(path, tq)
        index._persist_path = path
        index._last_saved_count = len(index._nodes)
        with open(path, "rb") as f:
            f.seek(20)
            index._file_records = struct.unpack("<I", f.read(4))[0]
        index._dirty.clear()

        # Advance the RNG past the nodes already in the index so that
        # layer assignments for newly inserted nodes are consistent with
        # what they would have been had the index been built in one shot.
        for _ in range(index._last_saved_count):
            index._rng.random()

        return index

    def append(self, path: str | None = None) -> None:
        """Append newly inserted nodes to an existing index file.

        Writes the nodes inserted since the last :meth:`save`, :meth:`open`,
        or :meth:`append` call, and a fresh record for every saved node whose
        neighbour lists changed since (inserts add backward edges to existing
        nodes; the loader keeps a node's last record). The header is updated
        in place, after the records, with the record count, top layer and
        entry point.

        New node data is written in the same per-node binary format used
        by :meth:`save`, appended after the existing data.

        Args:
            path: File path to append to.  Defaults to the path used by
                the last :meth:`save` or :meth:`open` call.

        Raises:
            ValueError: If no path is provided and no persist path has
                been set.
            FileNotFoundError: If the target file does not exist.
        """
        path = path or self._persist_path
        if path is None:
            raise ValueError(
                "No persist path set.  Call save() or open() first, "
                "or pass a path explicitly."
            )

        if not Path(path).exists():
            raise FileNotFoundError(f"Cannot append to non-existent file: {path}")

        codec = ANSCodec()

        # New nodes, plus saved nodes whose neighbour lists changed: inserting
        # a node adds backward edges to existing ones, and without rewriting
        # those records no saved node would link to the new ones after a
        # reopen (issue #346). A rewritten node is a second record for the same
        # id; the loader keeps the last.
        all_ids = list(self._nodes.keys())
        new_ids = all_ids[self._last_saved_count :]
        saved = set(all_ids[: self._last_saved_count])
        changed = [i for i in all_ids[: self._last_saved_count] if i in self._dirty]
        if not new_ids and not changed:
            logger.debug("append: nothing to write")
            return

        buf = bytearray()
        for node_id in changed + new_ids:
            node = self._nodes[node_id]
            buf += struct.pack("<i", node.id)
            buf += struct.pack("<f", node.norm)
            packed = node.compressed.packed_bytes
            buf += struct.pack("<H", len(packed))
            buf += packed

            n_layers = len(node.neighbors)
            buf += struct.pack("<B", n_layers)
            for layer_neighbors in node.neighbors:
                encoded = codec.encode_neighbor_list(layer_neighbors)
                buf += struct.pack("<H", len(encoded))
                buf += encoded
        records = self._file_records + len(changed) + len(new_ids)
        if records > 0xFFFFFFFF:
            raise ValueError("record count exceeds the format's uint32; call save()")

        with open(path, "r+b") as f:
            # The records first, then the header: a crash in between leaves
            # the old header, whose count makes the loader ignore the tail.
            f.seek(0, 2)  # SEEK_END
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
            # Header offsets (format in save()): 12 top_layer, 16 entry_point,
            # 20 record count.
            f.seek(12)
            f.write(struct.pack("<i", self._top_layer))
            ep = self._entry_point if self._entry_point is not None else -1
            f.write(struct.pack("<i", ep))
            f.write(struct.pack("<I", records))
            f.flush()
            os.fsync(f.fileno())

        self._persist_path = path
        self._last_saved_count = len(self._nodes)
        self._file_records = records
        self._dirty -= saved | set(new_ids)

        logger.info(
            "Appended %d new and %d updated nodes to %s (total: %d vectors)",
            len(new_ids),
            len(changed),
            path,
            len(self._nodes),
        )

    def sync(self, path: str | None = None) -> None:
        """Persist the index, using incremental append when possible.

        This is the recommended "just persist it" method:

        - If the file does not exist yet, performs a full :meth:`save`.
        - If the file exists and there are new nodes, performs an
          incremental :meth:`append`.

        Args:
            path: File path.  Defaults to the path used by the last
                :meth:`save` or :meth:`open` call.

        Raises:
            ValueError: If no path is provided and no persist path has
                been set.
        """
        path = path or self._persist_path
        if path is None:
            raise ValueError(
                "No persist path set.  Call save() or open() first, "
                "or pass a path explicitly."
            )

        if Path(path).exists() and path == self._persist_path:
            self.append(path)
            # Rewritten records accumulate; compact with a full save once
            # superseded records outnumber the live nodes.
            if self._file_records > 2 * max(len(self._nodes), 1):
                self.save(path)
        else:
            self.save(path)
