# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2026 Andrew H. Bond
# MIT License

"""Sharded vector index — one logical index across many TQIX files.

A single :class:`~turboquant_pro.index.TQEIndex` scales to as many vectors as one
file conveniently holds; beyond that, :class:`ShardedIndex` splits the corpus into
shards that **share one PCA basis** (so their compressed-domain scores are directly
comparable) and a small JSON manifest that ties them together. Search fans out over
the shards — each opened **memory-mapped**, so the whole set never has to fit in RAM
— and merges the per-shard top-k into a global top-k. This is the path to
billion-scale, memmap-searched indexes, and the shards are independent so the fan-out
parallelizes trivially across cores or machines.

    ShardedIndex.create(embeddings, "corpus.shards", shard_size=1_000_000)
    sh = ShardedIndex.open("corpus.shards/manifest.json")
    ids, scores = sh.search(queries, k=10, rerank=10)

Each shard is itself a complete, self-describing TQIX index (it carries its own copy
of the shared basis — a few tens of KB), so a shard can also be opened standalone.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import _args, _atomic
from . import scorer as _scorer
from .adc_index import _normalize, score_block
from .index import TQEIndex
from .ivf import (
    _assign,
    _assign_hier,
    _kmeans_unit,
    build_hierarchical_quantizer,
    inverted_lists,
    probed_leaves_hier,
)
from .rerank_tier import rerank_candidates
from .telemetry import trace as _trace

MANIFEST_SCHEMA = "turboquant-pro/index-shards"
MANIFEST_VERSION = 1

_NPY_MAGIC = b"\x93NUMPY"


def _npy_intact(path: str) -> bool:
    """Cheap resume-sidecar gate: the file exists, is non-empty, and bears the
    ``.npy`` magic. ``np.save`` is not atomic, so a worker killed (or a churny
    node torn) mid-write can leave a sidecar that *exists* but holds garbage;
    trusting existence alone on resume would poison the index — a torn ``.memb``
    surfaces only at search time. Reading 6 bytes covers all three checks: a
    missing file raises ``OSError``, an empty/short one can't equal the magic."""
    try:
        with open(path, "rb") as f:
            return f.read(len(_NPY_MAGIC)) == _NPY_MAGIC
    except OSError:
        return False


@dataclass(frozen=True)
class ShardRef:
    path: str  # relative to the manifest directory
    n_rows: int
    id_min: int
    id_max: int


def _check_shard_path(root: str, path: str) -> None:
    """A manifest's shard path is relative and stays inside the index directory.
    An absolute path or ``..`` would let a manifest point reads, and the IVF
    build's sidecar writes and deletes, outside it (issue #369)."""
    if not isinstance(path, str) or not path or os.path.isabs(path):
        raise ValueError(f"shard path {path!r} must be relative to the index directory")
    full = os.path.realpath(os.path.join(root, path))
    if os.path.commonpath([full, os.path.realpath(root)]) != os.path.realpath(root):
        raise ValueError(f"shard path {path!r} leaves the index directory")


def _check_same_quantizer(metas: list[dict]) -> None:
    """Refuse shards built with different quantizers (issue #349): their scores
    are not comparable, so a merged top-k would be silently wrong. Shards from
    before the fingerprint was recorded carry none and are not checked."""
    seen = [(m.get("path"), m["quantizer"]) for m in metas if m.get("quantizer")]
    if not seen:
        return
    first_path, first = seen[0]
    for path, q in seen[1:]:
        if q != first:
            diff = sorted(k for k in set(q) | set(first) if q.get(k) != first.get(k))
            raise ValueError(
                f"shard {path} was built with a different quantizer than "
                f"{first_path} (differs in {', '.join(diff)}); "
                "rebuild it from the same basis"
            )


class ShardedIndex:
    """A fan-out search index over many single-basis TQIX shards."""

    def __init__(
        self,
        manifest_path: str,
        mmap: bool = True,
        max_open_shards: int = 128,
        verify: bool = False,
    ):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"not a shard manifest: {manifest.get('schema')!r}")
        self._dir = os.path.dirname(os.path.abspath(manifest_path))
        self._metric = manifest["metric"]
        self._n_rows = int(manifest["n_rows"])
        self._shards = [
            ShardRef(s["path"], s["n_rows"], s["id_min"], s["id_max"])
            for s in manifest["shards"]
        ]
        # Each local shard's row in the (global) IVF occupancy table. A full index
        # has row i for shard i; a partition sub-manifest carries the global rows its
        # subset occupies, because the occupancy table stays shared/global while
        # self._shards is a subset. Routing indexes the occupancy by global row and
        # scans the matching local shards, keeping self._shards indices in range.
        _check_same_quantizer(manifest["shards"])
        for ref in self._shards:
            _check_shard_path(self._dir, ref.path)
        self._occ_rows = manifest.get("occ_rows") or list(range(len(self._shards)))
        self._mmap = mmap
        # verify=True checks each memory-mapped shard's CRCs the first time this
        # object opens it (one streaming read per shard); see TQEIndex.open.
        self._verify = bool(verify)
        self._verified: set[int] = set()
        self._manifest_path = os.path.abspath(manifest_path)
        # Bounded cache of open shards. Each mmap-opened shard holds several file
        # descriptors (one per section), so eagerly opening every shard blows past
        # the process fd limit at scale (200 shards x ~6 fds > default 1024). Keep at
        # most ``max_open_shards`` open, evicting FIFO — a popped TQEIndex has no other
        # refs, so its memmaps (and their fds) are released at once.
        self._open: dict[int, TQEIndex] = {}
        self.last_scorer: dict | None = None  # the last search's scorer provenance
        self._max_open = max(1, int(max_open_shards))
        # Optional IVF coarse layer (added by build_ivf, loaded lazily on first use).
        self._ivf_meta = manifest.get("ivf")
        self._ivf_centroids: np.ndarray | None = None
        self._ivf_radius: np.ndarray | None = None
        self._ivf_occupancy: np.ndarray | None = None
        # Optional hierarchical (IVF-of-IVF) layer: top centroids + leaf->top map, so a
        # query probes a few top cells then the leaves within them (locality/routing).
        self._ivf_hier = bool(self._ivf_meta and self._ivf_meta.get("hierarchical"))
        self._ivf_top: np.ndarray | None = None
        self._ivf_leaf_top: np.ndarray | None = None
        self._ivf_sub_nlist = int(self._ivf_meta["sub_nlist"]) if self._ivf_hier else 0

    # ------------------------------------------------------------------ #
    # Construction                                                       #
    # ------------------------------------------------------------------ #
    @classmethod
    def create(
        cls,
        embeddings: np.ndarray,
        out_dir: str,
        *,
        shard_size: int = 1_000_000,
        output_dim: int | None = None,
        bits: int = 3,
        seed: int = 42,
        rotation: str = "qr",
        whiten: bool = False,
        metric: str = "cosine",
        keep_originals: bool = True,
        train_cap: int = 200_000,
        codebook: str = "legacy",
    ) -> ShardedIndex:
        """Fit one PCA basis, then write the corpus as ``shard_size``-row shards.

        Every shard reuses the same fitted basis (fit once on the first
        ``train_cap`` rows), so cross-shard scores are comparable. Ids are global
        and contiguous across shards. Convenience wrapper over
        :meth:`create_streaming` for a corpus that already fits in one array; for a
        corpus too large to hold in RAM, feed :meth:`create_streaming` an iterator.
        """
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"embeddings must be 2-D (n, dim), got {x.shape}")
        if shard_size < 1:
            raise ValueError("shard_size must be >= 1")
        n = len(x)

        def _blocks():
            for s in range(0, n, shard_size):
                yield x[s : s + shard_size]

        return cls.create_streaming(
            _blocks(),
            out_dir,
            output_dim=output_dim,
            bits=bits,
            seed=seed,
            rotation=rotation,
            codebook=codebook,
            whiten=whiten,
            metric=metric,
            keep_originals=keep_originals,
            train_cap=train_cap,
            shard_size=shard_size,
        )

    @classmethod
    def create_streaming(
        cls,
        blocks,
        out_dir: str,
        *,
        output_dim: int | None = None,
        bits: int = 3,
        seed: int = 42,
        rotation: str = "qr",
        whiten: bool = False,
        metric: str = "cosine",
        keep_originals: bool = True,
        train_cap: int = 200_000,
        codebook: str = "legacy",
        shard_size: int | None = None,
    ) -> ShardedIndex:
        """Build a sharded index from an iterable of row-blocks — **one shard per
        block** — without ever holding the whole corpus in RAM.

        This is the ingest counterpart to memory-mapped search: a corpus of a
        billion vectors need never be materialized as one array (or one file). The
        first block fits the shared PCA basis (on its first ``train_cap`` rows);
        every block is quantized into a shard reusing that basis, and ids are
        assigned globally and contiguously in iteration order. Each block should be
        sized to fit comfortably in RAM (e.g. ``shard_size`` rows); peak build
        memory is one block plus its quantized shard, independent of the corpus.
        """
        os.makedirs(out_dir, exist_ok=True)
        shards: list[dict] = []
        pca = None
        first: TQEIndex | None = None
        offset = 0

        def _write(idx: TQEIndex, i: int, id_min: int) -> None:
            path = f"shard_{i:05d}.tqe"
            idx.save(os.path.join(out_dir, path))
            shards.append(
                {
                    "path": path,
                    "n_rows": idx.n_rows,
                    "id_min": id_min,
                    "id_max": id_min + idx.n_rows - 1,
                    "quantizer": idx.quantizer_fingerprint(),
                }
            )

        for i, block in enumerate(blocks):
            chunk = np.asarray(block, dtype=np.float32)
            if chunk.ndim != 2:
                raise ValueError(f"each block must be 2-D (n, dim), got {chunk.shape}")
            if i == 0:
                # First block fits the basis and becomes shard 0.
                first = TQEIndex.create(
                    chunk,
                    output_dim=output_dim,
                    bits=bits,
                    seed=seed,
                    rotation=rotation,
                    codebook=codebook,
                    whiten=whiten,
                    metric=metric,
                    keep_originals=keep_originals,
                    ids=np.arange(len(chunk), dtype=np.int64),
                    train_cap=train_cap,
                )
                pca = first._pca
                _write(first, 0, 0)
            else:
                idx = TQEIndex(
                    pca,
                    bits=first._bits,
                    seed=first._seed,
                    rotation=first._rotation,
                    metric=first._metric,
                    fit_retained_var=first._fit_retained_var,
                    codebook=first._codebook,
                )
                idx._append(
                    chunk,
                    np.arange(offset, offset + len(chunk), dtype=np.int64),
                    keep_originals=keep_originals,
                )
                _write(idx, i, offset)
            offset += len(chunk)

        if not shards:
            raise ValueError("create_streaming requires at least one non-empty block")

        manifest = {
            "schema": MANIFEST_SCHEMA,
            "version": MANIFEST_VERSION,
            "n_shards": len(shards),
            "n_rows": offset,
            "metric": metric,
            "shard_size": shard_size if shard_size is not None else shards[0]["n_rows"],
            "shards": shards,
        }
        manifest_path = os.path.join(out_dir, "manifest.json")
        _atomic.write_json(manifest_path, manifest, indent=2)
        return cls(manifest_path, mmap=True)

    # ------------------------------------------------------------------ #
    # Distributed build — shard 0 fits the basis, workers build the rest #
    # ------------------------------------------------------------------ #
    @classmethod
    def write_shard(
        cls,
        out_dir: str,
        block: np.ndarray,
        shard_index: int,
        id_offset: int = 0,
        *,
        ids: np.ndarray | None = None,
        basis_from: str | None = None,
        output_dim: int | None = None,
        bits: int = 3,
        seed: int = 42,
        rotation: str = "qr",
        whiten: bool = False,
        metric: str = "cosine",
        keep_originals: bool = True,
        train_cap: int = 200_000,
        codebook: str = "legacy",
    ) -> dict:
        """Build **one** shard independently — the unit of a parallel/distributed
        build. Shard 0 fits the shared PCA basis and must be written first; every other
        shard reads that basis from ``shard_00000.tqe`` (read-only), so any number of
        workers or pods can build the remaining shards concurrently, each writing its
        own file. Returns the shard's manifest entry — collect them across workers and
        pass to :meth:`finalize_manifest`.

        Ids are ``ids`` if given (arbitrary global ids, e.g. cell-grouped rows for
        distributed routing) else ``arange(id_offset, id_offset+len(block))``. The basis
        comes from shard 0, or from ``basis_from`` (a shard file) if given — so
        cell-grouped shards can reuse an existing index's basis (keeping cells stable);
        the config kwargs apply to shard 0 only. Build time drops from serial-days to
        ``total / n_workers``.
        """
        os.makedirs(out_dir, exist_ok=True)
        chunk = np.asarray(block, dtype=np.float32)
        if chunk.ndim != 2:
            raise ValueError(f"block must be 2-D (n, dim), got {chunk.shape}")
        if ids is None:
            ids = np.arange(id_offset, id_offset + len(chunk), dtype=np.int64)
        else:
            ids = np.asarray(ids, dtype=np.int64)
        if shard_index == 0 and basis_from is None:
            idx = TQEIndex.create(
                chunk,
                output_dim=output_dim,
                bits=bits,
                seed=seed,
                rotation=rotation,
                codebook=codebook,
                whiten=whiten,
                metric=metric,
                keep_originals=keep_originals,
                ids=ids,
                train_cap=train_cap,
            )
        else:
            src = basis_from or os.path.join(out_dir, "shard_00000.tqe")
            base = TQEIndex.open(src, mmap=True)
            idx = TQEIndex(
                base._pca,
                bits=base._bits,
                seed=base._seed,
                rotation=base._rotation,
                metric=base._metric,
                fit_retained_var=base._fit_retained_var,
                codebook=base._codebook,
            )
            idx._append(chunk, ids, keep_originals=keep_originals)
        path = f"shard_{shard_index:05d}.tqe"
        idx.save(os.path.join(out_dir, path))
        return {
            "path": path,
            "n_rows": idx.n_rows,
            "id_min": int(ids.min()) if len(ids) else 0,
            "id_max": int(ids.max()) if len(ids) else -1,
            "quantizer": idx.quantizer_fingerprint(),
        }

    @classmethod
    def write_shard_streaming(
        cls,
        out_dir: str,
        blocks,
        shard_index: int,
        *,
        ids_start: int,
        basis_from: str | None = None,
    ) -> dict:
        """:meth:`write_shard` for a shard supplied as an **iterable of row
        bands** — none of the full block, its float32 projection, or its rotation
        is ever resident, so a multi-million-row shard builds in a few hundred MB
        instead of several GB. The unit of a distributed build on memory-capped
        (e.g. enforcement-exempt) workers.

        Quantization is per-row (:meth:`ADCIndex.add` accumulates across calls
        with no batch-level statistics). Against ``write_shard`` on the
        concatenated bands, the stored norms land within a few float32 ULP and
        a rare boundary-tied row (measured 0-3 per 7.2M code slots) may flip
        by exactly one code level — BLAS summation order is shape-dependent
        (band GEMMs vs one big GEMM), the same class of variation a different
        thread count already produces between two block builds. Asserted by
        ``test_write_shard_streaming_matches_block``, not assumed.

        Requires an already-fitted basis (``basis_from`` or shard 0 in
        ``out_dir``): the PCA fit needs its whole training block, so shard 0
        itself cannot be written this way. Ids are the contiguous arange from
        ``ids_start`` (v3 elides those on disk); originals are not kept — both
        would need full-shard arrays, which this path exists to avoid.
        """
        os.makedirs(out_dir, exist_ok=True)
        src = basis_from or os.path.join(out_dir, "shard_00000.tqe")
        base = TQEIndex.open(src, mmap=True)
        idx = TQEIndex(
            base._pca,
            bits=base._bits,
            seed=base._seed,
            rotation=base._rotation,
            metric=base._metric,
            fit_retained_var=base._fit_retained_var,
            codebook=base._codebook,
        )
        n = 0
        for blk in blocks:
            chunk = np.asarray(blk, dtype=np.float32)
            if chunk.ndim != 2:
                raise ValueError(f"bands must be 2-D (n, dim), got {chunk.shape}")
            if len(chunk):
                idx._adc.add(chunk)
                n += len(chunk)
        if n == 0:
            raise ValueError("write_shard_streaming got no rows")
        idx._ids = np.arange(ids_start, ids_start + n, dtype=np.int64)
        idx._tomb = np.zeros(n, dtype=np.uint8)
        idx._next_id = ids_start + n
        # The id->pos map exists for delete-by-id on a live index; this one goes
        # straight to disk, and building it would hold ~100 B/row in a Python
        # dict — the very footprint this path exists to avoid.
        idx._id_pos = None
        path = f"shard_{shard_index:05d}.tqe"
        idx.save(os.path.join(out_dir, path))
        return {
            "path": path,
            "n_rows": n,
            "id_min": int(ids_start),
            "id_max": int(ids_start + n - 1),
            "quantizer": idx.quantizer_fingerprint(),
        }

    @classmethod
    def finalize_manifest(
        cls,
        out_dir: str,
        shard_metas: list[dict],
        *,
        metric: str = "cosine",
        shard_size: int | None = None,
    ) -> ShardedIndex:
        """Assemble the manifest from independently-built shard metas (from
        :meth:`write_shard`) and open the index — the coordinator step of a parallel
        build. Metas may arrive in any order; they are sorted by id."""
        metas = sorted(shard_metas, key=lambda m: m["id_min"])
        _check_same_quantizer(metas)
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "version": MANIFEST_VERSION,
            "n_shards": len(metas),
            "n_rows": sum(m["n_rows"] for m in metas),
            "metric": metric,
            "shard_size": (
                shard_size
                if shard_size is not None
                else (metas[0]["n_rows"] if metas else 0)
            ),
            "shards": metas,
        }
        manifest_path = os.path.join(out_dir, "manifest.json")
        _atomic.write_json(manifest_path, manifest, indent=2)
        return cls(manifest_path, mmap=True)

    @classmethod
    def open(
        cls,
        manifest_path: str,
        mmap: bool = True,
        max_open_shards: int = 128,
        verify: bool = False,
    ) -> ShardedIndex:
        """Open a sharded index from its manifest (shards are opened lazily, at most
        ``max_open_shards`` held open at once to bound file descriptors).

        Memory-mapped shards are checked for layout and shapes, not CRCs, unless
        ``verify=True`` (each shard's CRCs on its first open); see
        :meth:`TQEIndex.open`."""
        return cls(
            manifest_path, mmap=mmap, max_open_shards=max_open_shards, verify=verify
        )

    def _open_shard(self, i: int) -> TQEIndex:
        """Open shard ``i``, checking its CRCs the first time when ``verify``."""
        verify = self._verify and self._mmap and i not in self._verified
        shard = TQEIndex.open(
            os.path.join(self._dir, self._shards[i].path),
            mmap=self._mmap,
            verify=verify,
        )
        if verify:
            self._verified.add(i)
        return shard

    # ------------------------------------------------------------------ #
    # IVF coarse layer (opt-in, additive)                                #
    # ------------------------------------------------------------------ #
    def build_ivf(
        self,
        nlist: int | None = None,
        *,
        train_cap: int = 200_000,
        kmeans_iters: int = 12,
        seed: int = 42,
        device: str = "cpu",
        centroids: np.ndarray | None = None,
        hierarchical: bool = False,
        top_nlist: int | None = None,
        sub_nlist: int | None = None,
        resume: bool = False,
    ) -> ShardedIndex:
        """Add an IVF coarse-partition layer over the already-built shards, in place.

        Fits **one global coarse quantizer** (k-means on the quantized directions of
        the first shard — the same "fit once" pattern as the shared PCA basis), assigns
        every shard's rows to cells, and writes per-shard inverted lists as sidecars
        (memory-mappable ``shard_XXXXX.ivf.{off,memb}.npy``) plus the global
        centroids/radii. Afterwards
        ``search(nprobe=...)`` probes only the best cells instead of scanning every
        row. Opt-in and additive — the shard files themselves are untouched, so this
        can be run against an existing sharded index.

        ``device='gpu'`` runs k-means + the per-shard assignment on the GPU (CuPy). The
        assignment is ``O(N*nlist)``, the build wall at scale; a single GPU does it
        ~1000x faster than NumPy, making a fine ``nlist`` affordable at a billion rows.
        ``centroids`` (an ``(nlist, out_dim)`` array) skips the fit and uses a supplied
        quantizer, so every server in a distributed index can share one global coarse
        layer (required for cross-node cell routing).

        ``resume=True`` makes the per-shard assignment restartable: a shard whose
        ``.ivf.{off,memb}.npy`` sidecars already exist is skipped (its occupancy row is
        rebuilt from the offsets) and the running radius is checkpointed after each
        shard, so a preempted billion-scale build resumes instead of re-assigning every
        row from scratch.

        ``hierarchical=True`` builds a **two-level (IVF-of-IVF)** quantizer instead:
        ``top_nlist`` top cells, each split into ``sub_nlist`` leaf cells (leaves stored
        top-major, leaf id ``top*sub_nlist+sub``). Assignment drops to
        ``O(N*(top_nlist+sub_nlist))``, the quantizer is finer at the same build cost,
        and probes cluster into a few top cells — so a query reads contiguous leaves and
        (placed top-cell -> server) touches few servers. ``top_nlist``/``sub_nlist``
        default to ``~sqrt(nlist)`` each. Mutually exclusive with ``centroids=``.
        """
        if hierarchical and centroids is not None:
            raise ValueError("pass either centroids= or hierarchical=, not both")
        rng = np.random.default_rng(seed)
        n = self._n_rows
        adc0 = self._get_shard(0)._adc
        top = leaf_top = None

        if hierarchical:
            base_nlist = nlist if nlist is not None else int(round(np.sqrt(n)))
            base_nlist = int(np.clip(base_nlist, 1, n))
            if sub_nlist is None:
                sub_nlist = max(2, int(round(np.sqrt(base_nlist))))
            if top_nlist is None:
                top_nlist = max(1, int(round(base_nlist / sub_nlist)))
            top_nlist = int(min(top_nlist, n))
            sub_nlist = int(max(1, sub_nlist))
            nlist = top_nlist * sub_nlist
            block0 = max(1024, 50_000_000 // max(nlist, 1))
            d0 = _normalize(adc0._cent[adc0._codes].astype(np.float32, copy=False))
            train = (
                d0
                if len(d0) <= train_cap
                else d0[rng.choice(len(d0), size=train_cap, replace=False)]
            )
            top, centroids, leaf_top = build_hierarchical_quantizer(
                train,
                top_nlist,
                sub_nlist,
                kmeans_iters,
                rng,
                block=block0,
                device=device,
            )
        elif centroids is not None:
            centroids = np.asarray(centroids, dtype=np.float32)
            nlist = len(centroids)
        else:
            if nlist is None:
                nlist = int(np.clip(round(np.sqrt(n)), 1, n))
            nlist = min(nlist, n)
            block0 = max(1024, 50_000_000 // max(nlist, 1))
            # Fit the coarse centroids once, on shard 0's quantized directions.
            d0 = _normalize(adc0._cent[adc0._codes].astype(np.float32, copy=False))
            train = (
                d0
                if len(d0) <= train_cap
                else d0[rng.choice(len(d0), size=train_cap, replace=False)]
            )
            centroids = _kmeans_unit(
                train, nlist, kmeans_iters, rng, block=block0, device=device
            )
        block = max(1024, 50_000_000 // max(nlist, 1))  # bound assign memory

        # Assign every shard, accumulate per-cell angular radius, write posting lists.
        # With ``resume=True`` the assignment is a per-shard checkpoint: a shard whose
        # posting-list sidecars are already staged on disk was assigned in a previous
        # (preempted) run, so its ``O(N*nlist)`` re-assignment is skipped and only its
        # occupancy row is rebuilt from the offsets. This makes a billion-scale IVF
        # build robust to preemptible/spot workers -- a kill costs at most one shard,
        # not the whole phase (the same "self-contained, content-addressed block"
        # discipline as the shard build itself). The per-cell radius is a running
        # ``np.maximum`` accumulator (idempotent under re-application), checkpointed
        # atomically after each shard and reloaded on resume.
        # Release the cached routing table before its file is replaced: Windows
        # refuses to replace a file that is memory-mapped, and on any OS the
        # cached map would keep routing by the old table (issue #376).
        self._ivf_occupancy = None
        radius_ckpt = os.path.join(self._dir, "coarse_radius.partial.npy")
        radius = np.zeros(nlist, dtype=np.float32)
        if resume and os.path.exists(radius_ckpt):
            if _npy_intact(radius_ckpt):
                radius = np.load(radius_ckpt).astype(np.float32)
            else:
                # A torn radius checkpoint cannot be repaired in isolation: the
                # resume loop below SKIPS shards whose sidecars are intact, so
                # their per-cell maxima live only in this file. Checkpoint and
                # sidecars are one unit of resume state — drop all of it and
                # re-assign from scratch rather than resume with silently
                # under-accumulated radii (which would mis-prune at search time).
                print(
                    f"CORRUPT radius checkpoint {radius_ckpt}: failed the .npy "
                    "magic check; deleting it and ALL ivf sidecars to re-assign "
                    "from scratch (skipped shards' radii live only in the "
                    "checkpoint)",
                    flush=True,
                )
                os.remove(radius_ckpt)
                for s in self._shards:
                    b = os.path.join(self._dir, os.path.splitext(s.path)[0] + ".ivf")
                    for p in (b + ".off.npy", b + ".memb.npy"):
                        try:
                            os.remove(p)
                        except FileNotFoundError:
                            pass
        # cell -> which shards hold rows in it. Written once here so the scan
        # path can SKIP shards that hold none of a query's probed cells, instead
        # of opening every shard and discovering they are empty. Compact: one
        # bit per (shard, cell) — 256 KB at 125 shards x 16384 cells.
        occupancy = np.zeros((len(self._shards), nlist), dtype=bool)
        for i in range(len(self._shards)):
            # Name the sidecar after the shard's own file (not the loop index): after
            # finalize_manifest sorts shards by id, self._shards[i].path need not be
            # shard_{i}.tqe, and the reader (_ivf_scan_shards) keys off the path too.
            base = os.path.join(
                self._dir, os.path.splitext(self._shards[i].path)[0] + ".ivf"
            )
            # Resume: both sidecars present AND intact => this block is done; rebuild
            # only its occupancy row (cheap) and skip the assign. Requiring BOTH files
            # makes a kill between the two .npy writes reassign the block rather than
            # trust it; the magic check makes a kill *mid*-write (a sidecar that exists
            # but is torn) reassign it too, instead of trusting a marker whose bytes
            # did not survive.
            off_p, memb_p = base + ".off.npy", base + ".memb.npy"
            if resume and os.path.exists(off_p) and os.path.exists(memb_p):
                if _npy_intact(off_p) and _npy_intact(memb_p):
                    occupancy[i] = np.diff(np.load(off_p)) > 0
                    continue
                print(
                    f"CORRUPT ivf sidecar pair for {base}: failed the .npy magic "
                    "check; deleting both and re-assigning the shard",
                    flush=True,
                )
                for p in (off_p, memb_p):
                    try:
                        os.remove(p)
                    except FileNotFoundError:
                        pass
            adc = self._get_shard(i)._adc
            # Decode-assign in row chunks rather than materializing the whole
            # shard. The full decode is ~0.9 GiB transient at 5M rows (cent
            # gather + a normalize copy) — measured OOMing memory-capped 2Gi
            # fleet pods in exactly this loop. Per-row math is unchanged
            # (norms, dots and argmax are row-local), so cells and radii are
            # what the unchunked loop produced, modulo BLAS shape-dependent
            # ULP wobble on exact centroid ties.
            offsets, members = self._ivf_assign(
                adc,
                centroids,
                radius,
                block=block,
                device=device,
                top=top if hierarchical else None,
                sub_nlist=sub_nlist,
            )
            # Two .npy files (not one .npz) so the large member list is memory-mappable
            # at search time — a probe reads only the cell slices it needs, sequential
            # within a cell (inverted-list members are ascending). Offsets are tiny.
            _atomic.save_npy(base + ".off.npy", offsets)
            _atomic.save_npy(base + ".memb.npy", members)
            # Release this shard's memmaps before moving to the next one. The
            # FIFO cache would otherwise keep up to 128 shards mapped through
            # a linear pass that never returns to them, and mapped file pages
            # resist cgroup reclaim — a 2Gi assign worker crept to its limit
            # over successive shards and OOMed with the per-shard transient
            # already chunked. Search reopens shards lazily; dropping here
            # costs one reopen at most.
            self._open.pop(i, None)
            occupancy[i] = np.diff(offsets) > 0
            # Checkpoint the running per-cell radius after each shard, unconditionally
            # (not only under resume=True). A completed build then leaves a full-radius
            # checkpoint on disk, so a later resume that must re-stage a few dropped
            # shards reloads the global maxima instead of under-accumulating radius from
            # the re-assigned shards alone — the skipped shards' radii live only here,
            # and a resume of a plain (resume=False) build would otherwise mis-prune.
            _atomic.save_npy(radius_ckpt, radius)
        _atomic.save_npy(os.path.join(self._dir, "coarse_centroids.npy"), centroids)
        _atomic.save_npy(os.path.join(self._dir, "coarse_radius.npy"), radius)
        _atomic.save_npy(os.path.join(self._dir, "coarse_occupancy.npy"), occupancy)

        ivf_meta = {
            "nlist": int(nlist),
            "centroids": "coarse_centroids.npy",
            "radius": "coarse_radius.npy",
            "occupancy": "coarse_occupancy.npy",
        }
        if hierarchical:
            _atomic.save_npy(os.path.join(self._dir, "coarse_top.npy"), top)
            _atomic.save_npy(os.path.join(self._dir, "coarse_leaf_top.npy"), leaf_top)
            ivf_meta.update(
                hierarchical=True,
                top_nlist=int(top_nlist),
                sub_nlist=int(sub_nlist),
                top="coarse_top.npy",
                leaf_top="coarse_leaf_top.npy",
            )

        with open(self._manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        manifest["ivf"] = ivf_meta
        _atomic.write_json(self._manifest_path, manifest, indent=2)
        self._ivf_meta = manifest["ivf"]
        self._ivf_centroids, self._ivf_radius = centroids, radius
        self._ivf_hier = hierarchical
        if hierarchical:
            self._ivf_top, self._ivf_leaf_top = top, leaf_top
            self._ivf_sub_nlist = int(sub_nlist)
        return self

    @staticmethod
    def _ivf_assign(
        adc, centroids, radius, *, block, device="cpu", top=None, sub_nlist=None
    ):
        """Assign one shard's rows to the coarse cells. Returns the shard's
        posting lists ``(offsets, members)`` and raises ``radius`` (in place)
        to cover the rows. ``top`` selects the two-level assignment."""
        n_sh = len(adc._codes)
        chunk_rows = 1_000_000
        cells = np.empty(n_sh, dtype=np.int64)
        for s0 in range(0, n_sh, chunk_rows):
            dd = adc._cent[adc._codes[s0 : s0 + chunk_rows]].astype(
                np.float32, copy=False
            )
            dd /= np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-30)
            if top is not None:
                cc = _assign_hier(dd, top, centroids, sub_nlist, device=device)
            else:
                cc = _assign(dd, centroids, block=block, device=device)
            cells[s0 : s0 + len(cc)] = cc
            dots = np.einsum("ij,ij->i", dd, centroids[cc])
            np.maximum.at(radius, cc, np.arccos(np.clip(dots, -1.0, 1.0)))
        offsets, members = inverted_lists(cells, len(centroids))
        # Members are row positions *within this shard*, so uint32 always
        # suffices (shards are far below 4.3B rows) — half the sidecar bytes
        # of int64. Readers take the dtype from the .npy itself, so old
        # int64 sidecars keep working.
        if len(members) == 0 or int(members.max()) < 2**32:
            members = members.astype(np.uint32)
        return offsets, members

    # ------------------------------------------------------------------ #
    # Adding rows                                                        #
    # ------------------------------------------------------------------ #
    def add(
        self, embeddings: np.ndarray, *, keep_originals: bool | None = None
    ) -> np.ndarray:
        """Add rows to a built index as **one new shard**. Returns their ids,
        which continue after the largest id the index holds.

        The new shard is coded with the basis and quantizer of the existing
        shards, so its scores are comparable with theirs. When the index has an
        IVF layer the new rows are assigned to its existing cells: the cells are
        not refitted, the per-cell radius grows where a new row needs it, and
        the routing table gains a row for the shard. ``keep_originals=None``
        keeps the original rows exactly when the first shard has them.

        Files are written before the manifest names them, and the manifest is
        replaced atomically, so a crash leaves the index as it was. One writer
        at a time: another process, or another ``ShardedIndex`` object opened on
        the same manifest, does not see the shard until it reopens the index.
        Every call makes a shard, so add rows in large batches; a partition
        sub-manifest (one server's subset of a distributed index) is refused,
        because the routing table belongs to the whole index.
        """
        x = np.asarray(embeddings, dtype=np.float32)
        base = self._get_shard(0)
        dim = base._adc.input_dim
        if x.ndim != 2 or x.shape[1] != dim:
            raise ValueError(f"embeddings must be (n, {dim}), got {tuple(x.shape)}")
        if len(x) == 0:
            return np.empty(0, dtype=np.int64)
        if not np.isfinite(x).all():
            raise ValueError("embeddings contain NaN or infinite values")
        with open(self._manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("occ_rows") is not None:
            raise ValueError(
                "this manifest is one server's subset of a distributed index; "
                "add rows to the full index and partition it again"
            )
        if len(manifest["shards"]) != len(self._shards):
            raise ValueError(
                "the manifest changed on disk since this index was opened; "
                "reopen it before adding rows"
            )
        if keep_originals is None:
            keep_originals = base._originals is not None
        first_id = max(s.id_max for s in self._shards) + 1
        ids = np.arange(first_id, first_id + len(x), dtype=np.int64)
        taken = {s.path for s in self._shards}
        number = len(self._shards)
        while f"shard_{number:05d}.tqe" in taken:
            number += 1
        meta = self.write_shard(
            self._dir,
            x,
            number,
            ids=ids,
            basis_from=os.path.join(self._dir, self._shards[0].path),
            keep_originals=keep_originals,
        )
        radius = None
        if self._ivf_meta is not None:
            centroids, old_radius = self._load_ivf()
            radius = np.array(old_radius, dtype=np.float32)
            nlist = len(centroids)
            shard = TQEIndex.open(os.path.join(self._dir, meta["path"]), mmap=True)
            offsets, members = self._ivf_assign(
                shard._adc,
                centroids,
                radius,
                block=max(1024, 50_000_000 // max(nlist, 1)),
                top=self._ivf_top if self._ivf_hier else None,
                sub_nlist=self._ivf_sub_nlist,
            )
            del shard
            side = os.path.join(self._dir, os.path.splitext(meta["path"])[0] + ".ivf")
            _atomic.save_npy(side + ".off.npy", offsets)
            _atomic.save_npy(side + ".memb.npy", members)
            # A larger radius only widens a bound, so it is safe to write before
            # the manifest names the shard; the same holds for a routing table
            # with one row more than the manifest has shards.
            _atomic.save_npy(os.path.join(self._dir, self._ivf_meta["radius"]), radius)
            ckpt = os.path.join(self._dir, "coarse_radius.partial.npy")
            if os.path.exists(ckpt):
                _atomic.save_npy(ckpt, radius)
            if self._ivf_meta.get("occupancy"):
                occ_path = os.path.join(self._dir, self._ivf_meta["occupancy"])
                occupancy = np.load(occ_path)
                self._ivf_occupancy = None  # release the map before replacing it
                held = len(self._shards)  # the new shard's row in the table
                grown = np.zeros((held + 1, nlist), dtype=bool)
                grown[:held] = occupancy[:held]
                grown[held] = np.diff(offsets) > 0
                _atomic.save_npy(occ_path, grown)
        manifest["shards"].append(meta)
        manifest["n_shards"] = len(manifest["shards"])
        manifest["n_rows"] = int(manifest["n_rows"]) + len(x)
        _atomic.write_json(self._manifest_path, manifest, indent=2)
        self._shards.append(
            ShardRef(meta["path"], meta["n_rows"], meta["id_min"], meta["id_max"])
        )
        self._occ_rows.append(len(self._shards) - 1)
        self._n_rows += len(x)
        if radius is not None:
            self._ivf_radius = radius
        return ids

    def _shard_routes(self):
        """cell -> shards holding it, as a (n_shards, nlist) bool table.

        Absent on indexes built before the table existed; callers must treat
        ``None`` as "no routing information" and scan everything, so an old
        index stays correct (just not sparse).
        """
        if self._ivf_occupancy is None and self._ivf_meta.get("occupancy"):
            self._ivf_occupancy = np.load(
                os.path.join(self._dir, self._ivf_meta["occupancy"]), mmap_mode="r"
            )
        return self._ivf_occupancy

    def _load_ivf(self):
        if self._ivf_centroids is None:
            self._ivf_centroids = np.load(
                os.path.join(self._dir, self._ivf_meta["centroids"])
            )
            self._ivf_radius = np.load(
                os.path.join(self._dir, self._ivf_meta["radius"])
            )
        if self._ivf_hier and self._ivf_top is None:
            self._ivf_top = np.load(os.path.join(self._dir, self._ivf_meta["top"]))
            self._ivf_leaf_top = np.load(
                os.path.join(self._dir, self._ivf_meta["leaf_top"])
            )
        return self._ivf_centroids, self._ivf_radius

    @property
    def has_ivf(self) -> bool:
        return self._ivf_meta is not None

    # ------------------------------------------------------------------ #
    # Search                                                             #
    # ------------------------------------------------------------------ #
    def _get_shard(self, i: int) -> TQEIndex:
        """Return shard ``i``, opening it (mmap) if needed. Keeps at most
        ``_max_open`` shards open, evicting the oldest to bound file descriptors."""
        shard = self._open.get(i)
        if shard is None:
            if len(self._open) >= self._max_open:
                self._open.pop(next(iter(self._open)))  # FIFO evict -> frees its fds
            shard = self._open_shard(i)
            self._open[i] = shard
        return shard

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        rerank: int = 0,
        block: int | None = None,
        nprobe: int | None = None,
        radius_scale: float = 0.5,
        bound: str = "weighted",
        workers: int = 1,
        top_probe: int | None = None,
        rerank_store=None,
        mode: str | None = None,
        filter=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Global top-``k`` external ids per query across all shards.

        ``filter`` restricts the search to a set of rows: an iterable of the
        external ids that may be returned (ids no shard holds are ignored). Each
        shard leaves the other rows out of its own scan, in the flat and in the
        IVF fan-out, so the merged result holds ``k`` rows whenever ``k`` live
        listed rows exist in the shards (flat) or in the probed cells (IVF). A
        boolean mask is not accepted here: a sharded index has no single row
        order to lay one over.

        ``mode`` chooses the scan's scorer as in :meth:`TQEIndex.search`. The flat
        fan-out passes it to every shard; the IVF fan-out always scores with the
        numpy reference. The search's provenance is left in :attr:`last_scorer`.

        Each shard returns its own top-``k`` (scores are comparable — shared basis
        + metric); the merge keeps the best ``k`` overall. ``rerank`` reranks
        within each shard against that shard's originals before the merge. Shards are
        opened lazily and at most ``max_open_shards`` are held open at once, so the
        fan-out scales to arbitrarily many shards without exhausting file descriptors.

        If ``nprobe`` is given **and** an IVF layer exists (:meth:`build_ivf`), the
        search is sublinear: the global best ``nprobe`` cells are selected once
        (weighted-A\\* order, ``radius_scale``/``bound``) and only those cells' rows
        are scored across shards, rather than scanning every row. ADC-scored (no
        rerank in the IVF path yet). ``workers`` > 1 parallelizes the IVF shard fan-out
        across a thread pool (the shards are independent) — throughput on storage where
        reads don't serialize (NVMe / block). For a **hierarchical** IVF layer,
        ``top_probe`` caps how many top cells a query may open (default derived from
        ``nprobe``/``sub_nlist``); fewer top cells = more locality, fewer servers hit.

        ``rerank_store`` turns on the **tiered rerank**: the IVF pass returns a wide
        ``k*rerank`` shortlist, then those candidates' *original* vectors are fetched
        from the cold tier (an ``NpyOriginalStore`` or any ``fetch(ids)`` callable) and
        exactly re-scored — breaking the ADC recall ceiling with a read bounded to the
        shortlist. Needs ``nprobe`` and ``rerank>0``.

        With a tracer active (:mod:`turboquant_pro.telemetry`) the call records one
        ``ShardedIndex.search`` trace, not one per shard: a ``scan`` stage with the
        shards visited, then ``rerank`` (tiered, against the cold-tier originals) or
        ``merge`` (flat). A flat search with ``rerank`` reranks inside each shard, so
        its time is in ``scan`` and no approximate-against-exact comparison is made.
        """
        mode = _scorer.resolve_mode(mode, False)
        k = _args.check_k(k)
        rerank = _args.check_rerank(rerank)
        if nprobe is not None:
            nprobe = _args.check_k(nprobe, "nprobe")
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q[None]
        if q.ndim != 2 or not np.isfinite(q).all():
            raise ValueError(
                "queries must be one vector or a 2-D batch of finite values, "
                f"got shape {q.shape}"
            )
        allow = None
        if filter is not None:
            kind, f = _args.as_row_filter(filter, self._n_rows)
            if kind != "ids":
                raise ValueError(
                    "a sharded search takes the ids that may be returned, not a "
                    "boolean mask: there is no single row order across shards"
                )
            allow = np.unique(f)
        use_ivf = nprobe is not None and self._ivf_meta is not None
        if use_ivf:
            tiered = bool(rerank and rerank_store is not None)
            self.last_scorer = _scorer.provenance(
                mode,
                _scorer.EXACT_FLOAT,
                (
                    "the sharded IVF scan scores in numpy"
                    if mode == _scorer.FAST
                    else None
                ),
                rerank_width=k * rerank if tiered else 0,
                rerank_basis="originals",
            )
        tr = _trace.begin(
            "ShardedIndex.search",
            q,
            self._trace_identity(),
            k=k,
            rerank=rerank,
            nprobe=nprobe if use_ivf else None,
            workers=workers if use_ivf else None,
            tiered=bool(use_ivf and rerank and rerank_store is not None) or None,
            mode=mode,
        )
        if tr and use_ivf:
            tr.set(scorer=self.last_scorer)
        with _trace.quiet():  # the shards' own searches are part of this trace
            if use_ivf:
                return self._search_ivf_traced(
                    tr,
                    q,
                    k,
                    rerank,
                    nprobe,
                    radius_scale,
                    bound,
                    workers,
                    top_probe,
                    rerank_store,
                    allow,
                )
            ids_parts, sc_parts = [], []
            for i in range(len(self._shards)):
                shard = self._get_shard(i)
                ids, sc = shard.search(
                    q, k=k, rerank=rerank, block=block, mode=mode, filter=allow
                )
                self.last_scorer = shard.last_scorer  # shards share basis and config
                ids_parts.append(ids)
                sc_parts.append(sc)
        if tr:
            blocked = self._mmap or block is not None or not self._shards
            kernel = (
                not blocked
                and mode == _scorer.FAST
                and self._get_shard(0)._adc._kernel_scan()
            )
            tr.set(scan_path="kernel" if kernel else "numpy", scorer=self.last_scorer)
            tr.lap(
                "scan",
                candidates=int(k * len(self._shards)),
                rows=int(self._n_rows),
                shards=len(self._shards),
                reranked_in_shards=int(rerank),
            )
        ids = np.concatenate(ids_parts, axis=1)  # (nq, n_shards * k)
        sc = np.concatenate(sc_parts, axis=1)
        sc_f = np.where(np.isfinite(sc), sc, -np.inf)
        order = np.argsort(-sc_f, axis=1)[:, :k]
        out_ids = np.take_along_axis(ids, order, axis=1)
        out_sc = np.take_along_axis(sc, order, axis=1)
        missing = ~np.isfinite(np.take_along_axis(sc_f, order, axis=1))
        out_ids[missing] = -1
        out_sc[missing] = np.nan
        if tr:
            tr.lap("merge", candidates=int(k * len(self._shards)))
            if not rerank:  # reranked shard scores are not approximate ones
                tr.results(out_ids[:1], out_sc[:1], k=k)
            tr.finish()
        return out_ids, out_sc

    def _search_ivf_traced(
        self,
        tr,
        q,
        k,
        rerank,
        nprobe,
        radius_scale,
        bound,
        workers,
        top_probe,
        rerank_store,
        allow=None,
    ):
        """The IVF branch of :meth:`search`, recording its stages on ``tr``."""
        tiered = bool(rerank and rerank_store is not None)
        depth = k * rerank if tiered else k  # widen the shortlist before rescoring
        cand_ids, cand_sc = self._ivf_search(
            q, depth, nprobe, radius_scale, bound, workers, top_probe, allow
        )
        if tr:
            tr.set(scan_path="numpy")
            tr.lap(
                "scan",
                candidates=int(depth),
                shards=int(self._last_shards_scanned),
                nprobe=int(nprobe),
            )
        if not tiered:
            if tr:
                tr.results(cand_ids[:1], cand_sc[:1], k=k)
                tr.finish()
            return cand_ids, cand_sc
        out_ids, out_sc = rerank_candidates(
            q, cand_ids, k, rerank_store, metric=self._metric
        )
        if tr:
            tr.lap("rerank", candidates=int(depth), basis="cold-tier originals")
            tr.results(cand_ids[:1], cand_sc[:1], out_ids[:1], out_sc[0], k=k)
            tr.finish()
        return out_ids, out_sc

    def _trace_identity(self) -> dict:
        """What a trace needs to name this index (no payload, no shard opened)."""
        return {
            "kind": "ShardedIndex",
            "rows": int(self._n_rows),
            "shards": len(self._shards),
            "metric": self._metric,
            "mmap": bool(self._mmap),
            "ivf": self._ivf_meta is not None,
        }

    def _ivf_search(
        self,
        q,
        k,
        nprobe,
        radius_scale,
        bound,
        workers=1,
        top_probe=None,
        allow=None,
    ):
        """Sublinear IVF search: pick the best ``nprobe`` cells globally, then score
        only those cells' rows across shards (posting lists), merged to a global top-k.

        Locality-optimized for local storage (NVMe): the fan-out is grouped **by
        cell**, so each probed cell's members and codes are read once per shard —
        sequentially, since inverted-list members are ascending — and scored against
        the whole batch of queries that probe that cell in a single matmul, rather than
        re-gathering the cell once per query with many tiny matmuls. Member lists are
        memory-mapped (``.memb.npy``), so a probe faults in only the cell slices it
        touches. Memory stays O(nq·k) plus one cell; the running per-query top-k merge
        is exact (a global top-k row is necessarily in its own cell's top-k).

        ``workers`` > 1 fans the (independent) shards out across a thread pool: each
        worker scans a disjoint shard subset into its own partial top-k, then the
        partials merge — exact, and real throughput on storage where reads don't
        serialize (the gather + matmul release the GIL)."""
        cent, radius = self._load_ivf()
        q_rot, qbias = self._get_shard(0)._adc._query_terms(q)  # shared basis/pipeline
        qdir = _normalize(q_rot)
        if self._ivf_hier:
            # Two-level probe: pick the best top cells, then the best leaves within them
            # (so the nprobe leaves cluster in a few top cells -> contiguous reads).
            if top_probe is None:
                top_probe = max(
                    1, int(np.ceil(nprobe / max(self._ivf_sub_nlist, 1))) * 2
                )
            probed, _ = probed_leaves_hier(
                qdir,
                self._ivf_top,
                cent,
                radius,
                self._ivf_sub_nlist,
                nprobe,
                top_probe,
                radius_scale=radius_scale,
                bound=bound,
            )
        else:
            theta = np.arccos(np.clip(qdir @ cent.T, -1.0, 1.0))
            beta = 1.0 if bound == "admissible" else float(radius_scale)
            ub = np.cos(np.maximum(0.0, theta - beta * radius[None, :]))
            probed = np.argsort(-ub, axis=1)[:, :nprobe]  # (nq, nprobe) best cells
        nq = len(q)

        # Invert query→cells into cell→queries: read/score each cell once per shard
        # against the batch of queries that probe it, not once per (query, cell).
        cell_qs: dict[int, list[int]] = {}
        for qi in range(nq):
            for c in probed[qi].tolist():
                cell_qs.setdefault(c, []).append(qi)

        # --- source routing -------------------------------------------------- #
        # Previously every shard was opened and scanned, and the shards holding
        # none of the probed cells simply contributed nothing — the routing
        # information was computed and discarded. Consult the routing table and
        # visit only the shards that can contribute. Exact by construction: a
        # shard with no rows in any probed cell cannot hold a result.
        routes = self._shard_routes()
        if routes is not None and cell_qs:
            probed_cells = np.fromiter(cell_qs.keys(), dtype=np.int64)
            # routes rows are GLOBAL shard positions (occupancy is built over the full
            # index). Map each LOCAL shard to its global row via self._occ_rows, so a
            # subset server (partition_manifest) scans only the local shards whose
            # global row holds a probed cell. shard_ids are LOCAL indices, so
            # self._shards[si] in _ivf_scan_shards stays in range.
            occ = np.asarray(self._occ_rows, dtype=np.int64)
            hit = np.asarray(routes[occ][:, probed_cells]).any(axis=1)
            shard_ids = np.flatnonzero(hit).tolist()
        else:
            shard_ids = list(range(len(self._shards)))
        self._last_shards_scanned = len(shard_ids)

        n = len(shard_ids)
        if workers and workers > 1 and n > 1:
            groups = [shard_ids[w::workers] for w in range(min(workers, n))]
            with ThreadPoolExecutor(max_workers=len(groups)) as ex:
                partials = list(
                    ex.map(
                        lambda g: self._ivf_scan_shards(
                            g, q_rot, qbias, cell_qs, nq, k, allow
                        ),
                        groups,
                    )
                )
            best_ids, best_sc = self._merge_partials(partials, nq, k)
        else:
            best_ids, best_sc = self._ivf_scan_shards(
                shard_ids, q_rot, qbias, cell_qs, nq, k, allow
            )

        out_sc = np.where(np.isfinite(best_sc), best_sc, np.nan).astype(np.float32)
        out_ids = np.where(best_sc > -np.inf, best_ids, -1)
        return out_ids, out_sc

    def _ivf_scan_shards(self, shard_indices, q_rot, qbias, cell_qs, nq, k, allow=None):
        """Score the probed cells over a subset of shards into a partial per-query
        top-k. Opens each shard freshly (no shared cache → thread-safe) and releases it
        before the next, so open fds stay bounded per worker (~one shard's worth).
        ``allow`` (sorted unique external ids, or ``None``) is a search filter:
        rows whose id is not in it are dropped before scoring."""
        best_ids = np.full((nq, k), -1, dtype=np.int64)
        best_sc = np.full((nq, k), -np.inf, dtype=np.float32)
        for si in shard_indices:
            shard = self._open_shard(si)
            # Sidecar name follows the shard's own file (global index), not the loop
            # position — so a server holding a shard *subset* reads the right sidecars.
            base = os.path.join(
                self._dir, os.path.splitext(self._shards[si].path)[0] + ".ivf"
            )
            offsets = np.load(base + ".off.npy")
            members = np.load(
                base + ".memb.npy", mmap_mode="r"
            )  # only cell slices read
            ids_g = np.asarray(shard._ids)
            adc = shard._adc
            # Deleted rows stay in the posting lists until the IVF is rebuilt;
            # the flat path skips them through TQEIndex.search, and so must this
            # one (issue #380: it returned them).
            tomb = np.asarray(shard._tomb)
            if allow is not None:
                # One mask per shard for deleted and filtered-out rows alike.
                tomb = (tomb != 0) | ~np.isin(ids_g, allow)
            dead = bool(tomb.any())
            for c, qs in cell_qs.items():
                s, e = int(offsets[c]), int(offsets[c + 1])
                if e <= s:
                    continue
                rows = np.asarray(members[s:e])  # ascending → sequential code reads
                if dead:
                    rows = rows[tomb[rows] == 0]
                    if not len(rows):
                        continue
                cc = adc._cent[adc._codes[rows]]  # one gather serves every query on c
                qa = np.asarray(qs)
                adc_m = cc @ q_rot[qa].T  # (m, |qs|) batched over the cell's queries
                # (m, |qs|) -> score_block wants (nq, m); transpose either side.
                sc_m = score_block(
                    self._metric,
                    adc_m.T,
                    qbias[qa],
                    np.asarray(adc._cnorm[rows]),
                    np.asarray(adc._vrnorm[rows]),
                ).T
                kk = min(k, len(rows))
                part = np.argpartition(-sc_m, kk - 1, axis=0)[:kk]  # top-kk per query
                for j, qi in enumerate(qs):
                    tp = part[:, j]
                    msc = np.concatenate([best_sc[qi], sc_m[tp, j]])
                    mids = np.concatenate([best_ids[qi], ids_g[rows[tp]]])
                    order = np.argsort(-msc)[:k]
                    best_sc[qi], best_ids[qi] = msc[order], mids[order]
            del members, shard  # release this shard's fds before the next
        return best_ids, best_sc

    @staticmethod
    def _merge_partials(partials, nq, k):
        """Merge per-worker partial top-k arrays into the global top-k (exact: a global
        top-k row is in its worker's shard-subset top-k)."""
        best_ids = np.full((nq, k), -1, dtype=np.int64)
        best_sc = np.full((nq, k), -np.inf, dtype=np.float32)
        for pids, psc in partials:
            for qi in range(nq):
                msc = np.concatenate([best_sc[qi], psc[qi]])
                mids = np.concatenate([best_ids[qi], pids[qi]])
                order = np.argsort(-msc)[:k]
                best_sc[qi], best_ids[qi] = msc[order], mids[order]
        return best_ids, best_sc

    def close(self) -> None:
        """Drop the cached open shards and routing table (releasing their memory
        maps and file handles)."""
        self._open.clear()
        self._ivf_occupancy = None

    # ------------------------------------------------------------------ #
    # Introspection                                                      #
    # ------------------------------------------------------------------ #
    @property
    def n_rows(self) -> int:
        return self._n_rows

    @property
    def n_shards(self) -> int:
        return len(self._shards)

    def stats(self) -> dict:
        return {
            "n_shards": self.n_shards,
            "n_rows": self._n_rows,
            "metric": self._metric,
            "mmap": self._mmap,
            "shard_rows": [s.n_rows for s in self._shards],
        }
