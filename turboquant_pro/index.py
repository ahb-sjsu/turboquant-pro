# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2026 Andrew H. Bond
# MIT License

"""Production vector-index lifecycle for Track 1 (``tqp index``).

A benchmark index lives in RAM and is thrown away. A production RAG index must
persist, grow, forget, stay honest about storage, survive format upgrades, and
prove it still ranks well. :class:`TQEIndex` is that index: a compressed-domain
ADC search structure (PCA-Matryoshka + TurboQuant, the Track-1 recipe) with a
full lifecycle over the versioned :mod:`turboquant_pro.index_file` container.

    ingest -> search -> update -> compact -> migrate -> certify -> monitor

- **create / open** — fit once, persist the PCA basis + codes; reopen with no refit.
- **add** — append new vectors, compressed by the *same* basis (no re-fit, so ids
  and scores stay comparable).
- **delete** — tombstone by external id (O(1)); storage is reclaimed at compaction.
- **compact** — physically drop tombstoned rows, so bytes-on-disk stay honest.
- **migrate** — upgrade the on-disk format (v1 positional ids -> v2 explicit ids +
  tombstones), exercising the versioning under a real upgrade.
- **certify** — reconstruct a sample and emit a distribution-free rank certificate
  (the metric retrieval consumes), never reconstruction cosine.
- **drift** — flag a stale PCA basis before it silently costs recall.

Acceptance everywhere is rank fidelity (recall / the rank certificate), never
reconstruction cosine — see ``docs/KV_KEYS_FINDING.md``.
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from . import _args
from . import scorer as _scorer
from .adc_index import ADCIndex, score_block
from .codebooks import LEGACY, check_codebook
from .index_file import (
    IndexCorruptionError,
    load_meta,
    read_container,
    read_directory,
    read_section,
    verify_sections,
    write_container,
)
from .metrics import exact_scores
from .packed_codes import (
    PackedCodes,
    pack_rows,
    packed_cols,
    slot_bits_for,
    unpack_rows,
)
from .pca import PCAMatryoshka
from .rank_certificate import RankCertificate, certificate_from_embeddings
from .telemetry import trace as _trace

# v1: implicit positional ids; v2: explicit ids + tombstones;
# v3: bit-packed codes + arange ids/tombstones elided when reconstructible.
# v4: v3 + ``quant.codebook`` names a non-legacy scalar codebook. Written only for
#     such a codebook, so a reader that predates it refuses the file instead of
#     decoding its codes against the wrong table; legacy indexes stay v3.
CURRENT_VERSION = 3
CODEBOOK_VERSION = 4
_SUPPORTED = (1, 2, 3, 4)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


#: Array element types a TQIX file may declare: little-endian or byte-order
#: free, exactly what the Rust reader accepts (FORMAT_SPEC, issue #368).
_TQIX_DTYPES = frozenset(
    {"|b1", "|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f2", "<f4", "<f8"}
)


def _arr_bytes(a: np.ndarray) -> tuple[bytes, dict]:
    a = np.ascontiguousarray(a)
    if a.dtype.byteorder == ">" or (
        a.dtype.byteorder == "=" and sys.byteorder == "big"
    ):
        a = a.astype(a.dtype.newbyteorder("<"))  # arrays are little-endian on disk
    if a.dtype.str not in _TQIX_DTYPES:
        raise ValueError(f"TQIX cannot store dtype {a.dtype.str}")
    return a.tobytes(), {"dtype": a.dtype.str, "shape": list(a.shape)}


def _spec_nbytes(name: str, spec: dict) -> tuple[np.dtype, tuple[int, ...], int]:
    """The dtype, shape and byte length a section's ``meta`` entry declares."""
    try:
        if spec["dtype"] not in _TQIX_DTYPES:
            raise ValueError(f"dtype {spec['dtype']!r} is not a TQIX dtype")
        dt = np.dtype(spec["dtype"])
        shape = tuple(int(x) for x in spec["shape"])
    except (KeyError, TypeError, ValueError) as e:
        raise IndexCorruptionError(f"section {name!r}: bad array spec {spec!r}") from e
    if any(x < 0 for x in shape) or dt.hasobject:
        raise IndexCorruptionError(f"section {name!r}: bad array spec {spec!r}")
    n = 1
    for x in shape:
        n *= x
    return dt, shape, n * dt.itemsize


def _arr_from(blob: bytes, spec: dict, name: str = "?") -> np.ndarray:
    dt, shape, nbytes = _spec_nbytes(name, spec)
    if nbytes != len(blob):
        raise IndexCorruptionError(
            f"section {name!r} holds {len(blob)} bytes; its declared shape "
            f"{shape} of {dt.str} needs {nbytes}"
        )
    return np.frombuffer(blob, dtype=dt).reshape(shape)


def _memmap_section(path: str, ref, spec: dict) -> np.ndarray:
    """Memory-map a container section as an array (read-only), so a large index
    is never fully loaded into RAM — the OS pages in only what search touches.
    The declared shape must fill the section exactly (issue #350)."""
    dt, shape, nbytes = _spec_nbytes(ref.name, spec)
    if nbytes != ref.length:
        raise IndexCorruptionError(
            f"section {ref.name!r} holds {ref.length} bytes; its declared shape "
            f"{shape} of {dt.str} needs {nbytes}"
        )
    if nbytes == 0:
        return np.zeros(shape, dtype=dt)
    return np.memmap(path, dtype=dt, mode="r", offset=ref.offset, shape=shape)


def _check_new_ids(ids, m: int) -> np.ndarray:
    """External ids for ``m`` new rows: integers, non-negative (``-1`` marks an
    empty result slot) and distinct within the batch (issue #352)."""
    a = np.asarray(ids)
    if a.ndim != 1 or len(a) != m:
        raise ValueError("ids length must match number of embeddings")
    if a.dtype.kind == "f":
        if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
            raise ValueError("ids must be integers")
    elif m and a.dtype.kind not in "iu":
        raise ValueError(f"ids must be integers, got dtype {a.dtype}")
    a = a.astype(np.int64)
    if m and a.min() < 0:
        raise ValueError("ids must be non-negative; -1 marks an empty result slot")
    uniq, counts = np.unique(a, return_counts=True)
    if (counts > 1).any():
        rep = uniq[counts > 1][:5].tolist()
        raise ValueError(f"ids repeat within the batch: {rep}")
    return a


@dataclass
class DriftReport:
    """Whether the index still retrieves well on new data.

    ``stale`` rests on a recall probe (issue #354): recall@k of the index's
    quantizer on a sample of the new batch, against the same probe on the data
    the index was built from. ``None`` means the probe could not decide (see
    ``reason``); it is never reported as "not stale". Retained variance and
    mean shift are diagnostics: with a full-dimension basis retained variance
    is 1.0 whatever the data.
    """

    mean_shift: float  # ||mean(new) - stored_mean|| / ||stored_mean|| (diagnostic)
    retained_var_fit: float  # variance fraction the basis kept at build time
    retained_var_new: float  # variance fraction it keeps on the new batch
    retained_var_drop: float  # fit - new (diagnostic)
    stale: bool | None  # recall_drop > max_recall_drop; None = undetermined
    recall_fit: float | None = None  # probe recall@k on the build data
    recall_new: float | None = None  # the same probe on the new batch
    recall_drop: float | None = None  # fit - new
    probe: dict | None = None  # {"k", "rows", "queries", "baseline"}
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "mean_shift": self.mean_shift,
            "retained_var_fit": self.retained_var_fit,
            "retained_var_new": self.retained_var_new,
            "retained_var_drop": self.retained_var_drop,
            "stale": self.stale,
            "recall_fit": self.recall_fit,
            "recall_new": self.recall_new,
            "recall_drop": self.recall_drop,
            "probe": self.probe,
            "reason": self.reason,
        }


#: The drift probe: recall@k of an index's quantizer on a sample of rows, the
#: first ``queries`` of them querying the rest, scored in the index's metric.
_PROBE_K = 10
_PROBE_MAX_ROWS = 1000
#: Rows of build data whose probe recall is stored, for an index that keeps no
#: originals (with originals, the baseline is measured at the batch's size).
_PROBE_STORED_ROWS = 300


def _probe_shape(rows: int) -> tuple[int, int] | None:
    """``(rows, queries)`` for a probe over ``rows`` rows, or None if too few."""
    rows = min(int(rows), _PROBE_MAX_ROWS)
    queries = min(100, rows // 4)
    if queries < 2 or rows - queries < 2 * _PROBE_K:
        return None
    return rows, queries


def _drift_probe_from_meta(meta: dict) -> dict | None:
    """The stored build-time drift probe, checked; None in older files."""
    p = meta.get("drift_probe")
    if p is None:
        return None
    ok = (
        isinstance(p, dict)
        and all(isinstance(p.get(f), int) for f in ("k", "rows", "queries"))
        and isinstance(p.get("recall"), (int, float))
        and 0 < p["queries"] < p["rows"]
        and 0 < p["k"] <= p["rows"] - p["queries"]
        and 0.0 <= p["recall"] <= 1.0
        and isinstance(p.get("se"), (int, float))
        and 0.0 <= p["se"] <= 1.0
    )
    if not ok:
        raise IndexCorruptionError(f"meta drift_probe is malformed: {p!r}")
    return {f: p[f] for f in ("k", "rows", "queries", "recall", "se")}


def _codebook_from_meta(meta: dict) -> str:
    """The codebook an index's codes refer to; refuses an inconsistent file."""
    name = meta["quant"].get("codebook", LEGACY)
    if name != LEGACY and meta["format_version"] < CODEBOOK_VERSION:
        raise ValueError(
            f"index declares codebook={name!r} in a version "
            f"{meta['format_version']} file; a non-legacy codebook requires "
            f"version {CODEBOOK_VERSION}"
        )
    return check_codebook(name)


class TQEIndex:
    """A persisted, compressed Track-1 search index with a full lifecycle."""

    def __init__(
        self,
        pca: PCAMatryoshka,
        *,
        bits: int,
        seed: int,
        rotation: str,
        metric: str,
        fit_retained_var: float,
        format_version: int = CURRENT_VERSION,
        codebook: str = LEGACY,
    ):
        check_codebook(codebook)
        if codebook != LEGACY:
            format_version = max(format_version, CODEBOOK_VERSION)
        self._pca = pca
        self._bits = int(bits)
        self._seed = int(seed)
        self._rotation = rotation
        self._codebook = codebook
        self._metric = metric
        self._fit_retained_var = float(fit_retained_var)
        self._format_version = format_version
        self._created_utc = _utc_now()

        self._pipeline = pca.with_quantizer(
            bits=bits, seed=seed, rotation=rotation, codebook=codebook
        )
        self._adc = ADCIndex(self._pipeline, metric=metric)
        # Row-parallel state.
        self._ids = np.zeros(0, dtype=np.int64)
        self._tomb = np.zeros(0, dtype=np.uint8)
        self._originals: np.ndarray | None = None
        self._next_id = 0
        self._id_pos: dict[int, int] | None = {}
        self._mmap = False  # True when opened memory-mapped (read/search only)
        # Build-time drift-probe recall (stored in meta; see drift()).
        self._drift_probe: dict | None = None
        # The last search's scorer provenance (turboquant_pro.scorer.provenance).
        self.last_scorer: dict | None = None

    # ------------------------------------------------------------------ #
    # Construction                                                       #
    # ------------------------------------------------------------------ #
    @classmethod
    def create(
        cls,
        embeddings: np.ndarray,
        *,
        output_dim: int | None = None,
        bits: int = 3,
        seed: int = 42,
        rotation: str = "qr",
        whiten: bool = False,
        metric: str = "cosine",
        keep_originals: bool = True,
        ids: np.ndarray | None = None,
        train_cap: int = 200_000,
        codebook: str = LEGACY,
    ) -> TQEIndex:
        """Fit the PCA basis on ``embeddings`` and build the index."""
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"embeddings must be 2-D (n, dim), got {x.shape}")
        n, dim = x.shape
        out = dim if output_dim is None else min(int(output_dim), dim)
        pca = PCAMatryoshka(input_dim=dim, output_dim=out, whiten=whiten)
        fit = pca.fit(x[: min(n, train_cap)])
        retained = float(fit.total_variance_explained)
        idx = cls(
            pca,
            bits=bits,
            seed=seed,
            rotation=rotation,
            metric=metric,
            fit_retained_var=retained,
            codebook=codebook,
        )
        idx._append(x, ids, keep_originals=keep_originals)
        shape = _probe_shape(min(n, _PROBE_STORED_ROWS))
        if shape is not None:
            rows, queries = shape
            recall, se = idx._probe_recall(x, rows, queries)
            idx._drift_probe = {
                "k": _PROBE_K,
                "rows": rows,
                "queries": queries,
                "recall": recall,
                "se": se,
            }
        return idx

    # ------------------------------------------------------------------ #
    # Persistence                                                        #
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        """Write the index to ``path`` (atomic, CRC-checked container)."""
        from . import __version__  # local: avoid an __init__ circular import

        arrays: dict[str, dict] = {}
        sections: list[tuple[str, bytes]] = []

        def add_array(name: str, a: np.ndarray) -> None:
            blob, spec = _arr_bytes(a)
            arrays[name] = spec
            sections.append((name, blob))

        # PCA basis (enough to recompress queries + new vectors, no refit).
        add_array("pca_mean", self._pca._mean)
        add_array("pca_components", self._pca._components)
        add_array("pca_eigenvalues", self._pca._eigenvalues)
        add_array("pca_all_eigenvalues", self._pca._all_eigenvalues)
        # The ADC payload. v3 stores the codes bit-packed (2 codes/byte at
        # 3-4 bits) — the dominant section of a --no-originals index; the memmap
        # search path unpacks only the rows a probe touches (PackedCodes).
        codes = self._adc._codes
        if codes is not None:
            codes = np.asarray(codes)  # materializes a PackedCodes view if mmap
        codes_packed_meta = None
        slot = slot_bits_for(self._bits)
        if self._format_version >= 3 and slot < 8 and codes is not None:
            dim = int(codes.shape[1])
            add_array("codes", pack_rows(codes, slot))
            codes_packed_meta = {"slot_bits": slot, "dim": dim}
        else:
            add_array("codes", codes)
        add_array("cnorm", self._adc._cnorm)
        add_array("vrnorm", self._adc._vrnorm)
        # v3 elides ids + tombstones when they are trivially reconstructible
        # (contiguous arange, nothing deleted) — 9 B/row on disk for nothing.
        ids = np.asarray(self._ids)
        ids_start = int(ids[0]) if len(ids) else 0
        ids_implicit = (
            self._format_version >= 3
            and int(np.asarray(self._tomb).sum()) == 0
            and np.array_equal(
                ids, np.arange(ids_start, ids_start + len(ids), dtype=np.int64)
            )
        )
        if self._format_version >= 2 and not ids_implicit:
            add_array("ids", self._ids)
            add_array("tombstones", self._tomb)
        has_originals = self._originals is not None
        if has_originals:
            add_array("originals", self._originals)

        meta = {
            "format_version": self._format_version,
            "tool_version": __version__,
            "created_utc": self._created_utc,
            "metric": self._metric,
            "pca": {
                "input_dim": int(self._pca.input_dim),
                "output_dim": int(self._pca.output_dim),
                "whiten": bool(self._pca.whiten),
            },
            "quant": {
                "bits": self._bits,
                "seed": self._seed,
                "rotation": self._rotation,
                # Present only for a non-legacy codebook (a v4 file), so legacy
                # metadata stays byte-identical to earlier releases.
                **({"codebook": self._codebook} if self._codebook != LEGACY else {}),
            },
            "n_rows": int(self._adc.size),
            "n_live": int(self.n_live),
            "next_id": int(self._next_id),
            "fit_retained_var": self._fit_retained_var,
            **({"drift_probe": self._drift_probe} if self._drift_probe else {}),
            "has_originals": has_originals,
            "arrays": arrays,
        }
        if codes_packed_meta is not None:
            meta["codes_packed"] = codes_packed_meta
        if ids_implicit:
            meta["ids_arange_start"] = ids_start
        meta_blob = json.dumps(meta).encode("utf-8")
        # meta first so a reader can learn the layout up front.
        write_container(path, self._format_version, [("meta", meta_blob), *sections])

    def quantizer_fingerprint(self) -> dict:
        """What two indexes must share for their scores to be comparable: the
        metric, bit width, seed, rotation, codebook and a hash of the PCA basis.
        Shards of one sharded index must all carry the same fingerprint."""
        import hashlib

        h = hashlib.sha256()
        for a in (self._pca._mean, self._pca._components):
            h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
        return {
            "metric": self._metric,
            "bits": self._bits,
            "seed": self._seed,
            "rotation": self._rotation,
            "codebook": self._codebook,
            "basis_sha256": h.hexdigest()[:16],
        }

    @classmethod
    def open(cls, path: str, mmap: bool = False, verify: bool = False) -> TQEIndex:
        """Load an index from ``path`` (verifies every section's CRC32).

        With ``mmap=True`` the large arrays (codes, cnorm, vrnorm, originals,
        ids, tombstones) are **memory-mapped** instead of read into RAM, so the
        process footprint stays bounded regardless of index size — for search
        over indexes too large to load. A memmap-opened index is read/search
        only: mutations (``add``/``delete``/``compact``) raise; reopen without
        ``mmap`` to modify. The small PCA basis + metadata are always read in.

        **What a memory-mapped open checks.** The small sections' CRCs, the
        section layout (every section inside the file, none overlapping) and
        that each mapped array's declared shape fills its section exactly. It
        does not read the large sections, so it cannot see flipped bytes inside
        them; pass ``verify=True`` to check their CRCs at open (one streaming
        read of the file), or run ``tqp index verify``. A RAM open always checks
        every CRC.
        """
        if mmap and verify:
            verify_sections(path)
        try:
            return cls._open_mmap(path) if mmap else cls._open_ram(path)
        except (KeyError, TypeError, IndexError, AttributeError) as e:
            # A CRC-valid meta that does not describe an index (a hostile or
            # foreign writer): report it as corruption, not as a crash inside
            # the loader (issue #367).
            raise IndexCorruptionError(
                f"{path}: meta does not describe an index " f"({type(e).__name__}: {e})"
            ) from e

    @classmethod
    def _open_ram(cls, path: str) -> TQEIndex:
        """Read every section into RAM, every CRC checked (see :meth:`open`)."""
        version, sections = read_container(path)
        if version not in _SUPPORTED:
            raise ValueError(
                f"unsupported index format version {version}; "
                f"supported: {_SUPPORTED}"
            )
        meta = load_meta(sections["meta"])
        arrays = meta["arrays"]

        def arr(name: str) -> np.ndarray:
            return _arr_from(sections[name], arrays[name], name)

        pca = PCAMatryoshka(
            input_dim=meta["pca"]["input_dim"],
            output_dim=meta["pca"]["output_dim"],
            whiten=meta["pca"]["whiten"],
        )
        pca._mean = arr("pca_mean")
        pca._components = arr("pca_components")
        pca._eigenvalues = arr("pca_eigenvalues")
        pca._all_eigenvalues = arr("pca_all_eigenvalues")

        idx = cls(
            pca,
            bits=meta["quant"]["bits"],
            seed=meta["quant"]["seed"],
            rotation=meta["quant"]["rotation"],
            metric=meta["metric"],
            fit_retained_var=meta.get("fit_retained_var", 0.0),
            format_version=meta["format_version"],
            codebook=_codebook_from_meta(meta),
        )
        idx._created_utc = meta.get("created_utc", idx._created_utc)
        idx._drift_probe = _drift_probe_from_meta(meta)
        # Restore the ADC payload directly — no recompute. A RAM open unpacks
        # v3 packed codes fully (the kernel + mutation paths want uint8/dim).
        codes = np.ascontiguousarray(arr("codes"))
        cp = meta.get("codes_packed")
        if cp is not None:
            codes = unpack_rows(codes, cp["dim"], cp["slot_bits"])
        idx._adc._codes = codes
        idx._adc._cnorm = arr("cnorm").copy()
        idx._adc._vrnorm = arr("vrnorm").copy()
        n_rows = idx._adc.size
        if int(meta.get("n_rows", n_rows)) != n_rows:
            raise IndexCorruptionError(
                f"meta n_rows is {meta['n_rows']} but the codes hold {n_rows} rows"
            )
        if "ids_arange_start" in meta:
            # v3 implicit form: contiguous arange ids, nothing tombstoned.
            start = int(meta["ids_arange_start"])
            idx._ids = np.arange(start, start + n_rows, dtype=np.int64)
            idx._tomb = np.zeros(n_rows, dtype=np.uint8)
        elif version >= 2:
            idx._ids = arr("ids").copy()
            idx._tomb = arr("tombstones").copy()
        else:
            # v1: ids were implicit positional, no tombstones.
            idx._ids = np.arange(n_rows, dtype=np.int64)
            idx._tomb = np.zeros(n_rows, dtype=np.uint8)
        idx._originals = arr("originals").copy() if meta["has_originals"] else None
        idx._next_id = int(meta.get("next_id", n_rows))
        idx._reindex_ids()
        idx._mmap = False
        return idx

    @classmethod
    def _open_mmap(cls, path: str) -> TQEIndex:
        """Memory-mapped open (see :meth:`open`). Small sections are read in and
        CRC-checked; the large arrays are mapped (their CRC is not verified at
        open, since that would read them fully — call :func:`index_file.read_container`
        for a full integrity check)."""
        version, refs = read_directory(path)
        ref = {r.name: r for r in refs}
        if version not in _SUPPORTED:
            raise ValueError(f"unsupported index format version {version}")
        meta = load_meta(read_section(path, ref["meta"]))
        arrays = meta["arrays"]

        def small(name: str) -> np.ndarray:
            return _arr_from(read_section(path, ref[name]), arrays[name], name)

        def big(name: str) -> np.ndarray:
            return _memmap_section(path, ref[name], arrays[name])

        pca = PCAMatryoshka(
            input_dim=meta["pca"]["input_dim"],
            output_dim=meta["pca"]["output_dim"],
            whiten=meta["pca"]["whiten"],
        )
        pca._mean = small("pca_mean")
        pca._components = small("pca_components")
        pca._eigenvalues = small("pca_eigenvalues")
        pca._all_eigenvalues = small("pca_all_eigenvalues")

        idx = cls(
            pca,
            bits=meta["quant"]["bits"],
            seed=meta["quant"]["seed"],
            rotation=meta["quant"]["rotation"],
            metric=meta["metric"],
            fit_retained_var=meta.get("fit_retained_var", 0.0),
            format_version=meta["format_version"],
            codebook=_codebook_from_meta(meta),
        )
        idx._created_utc = meta.get("created_utc", idx._created_utc)
        idx._drift_probe = _drift_probe_from_meta(meta)
        idx._mmap = True
        # Big arrays stay memory-mapped; search reads slices on demand. v3
        # packed codes stay packed on disk behind a PackedCodes view — a probe
        # reads (and unpacks) only the rows it gathers, halving code I/O.
        cp = meta.get("codes_packed")
        if cp is not None:
            idx._adc._codes = PackedCodes(big("codes"), cp["dim"], cp["slot_bits"])
        else:
            idx._adc._codes = big("codes")
        idx._adc._cnorm = big("cnorm")
        idx._adc._vrnorm = big("vrnorm")
        n_rows = idx._adc.size
        if int(meta.get("n_rows", n_rows)) != n_rows:
            raise IndexCorruptionError(
                f"meta n_rows is {meta['n_rows']} but the codes hold {n_rows} rows"
            )
        if "ids_arange_start" in meta:
            start = int(meta["ids_arange_start"])
            idx._ids = np.arange(start, start + n_rows, dtype=np.int64)
            idx._tomb = np.zeros(n_rows, dtype=np.uint8)
        elif version >= 2:
            idx._ids = big("ids")
            idx._tomb = big("tombstones")
        else:
            idx._ids = np.arange(n_rows, dtype=np.int64)
            idx._tomb = np.zeros(n_rows, dtype=np.uint8)
        idx._originals = big("originals") if meta["has_originals"] else None
        idx._next_id = int(meta.get("next_id", n_rows))
        # No id->pos dict under mmap (it would be O(n) RAM, defeating the point);
        # delete-by-id is unavailable until reopened in RAM.
        idx._id_pos = None
        return idx

    # ------------------------------------------------------------------ #
    # Mutations                                                          #
    # ------------------------------------------------------------------ #
    def _append(
        self,
        x: np.ndarray,
        ids: np.ndarray | None,
        *,
        keep_originals: bool,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self._adc.input_dim:
            raise ValueError(
                f"embeddings must have shape (n, {self._adc.input_dim}), got {x.shape}"
            )
        if not np.isfinite(x).all():
            raise ValueError("embeddings contain NaN or infinite values")
        m = len(x)
        if ids is None:
            new_ids = np.arange(self._next_id, self._next_id + m, dtype=np.int64)
        else:
            new_ids = _check_new_ids(ids, m)
            if self._id_pos:
                dup = [i for i in new_ids.tolist() if i in self._id_pos]
                if dup:
                    raise ValueError(f"ids already present: {sorted(dup)[:5]}")
        n0 = len(self._ids)
        self._adc.add(x)
        # Each add() is a chunk; fuse small trailing chunks so many small adds do
        # not leave thousands of padded chunks behind (issue #352).
        self._adc.merge_small_chunks()
        self._ids = self._extend("ids", self._ids, new_ids)
        self._tomb = self._extend("tomb", self._tomb, np.zeros(m, dtype=np.uint8))
        # Originals are all-or-nothing for the index's lifetime.
        if keep_originals:
            self._originals = self._extend("originals", self._originals, x)
        if m:
            self._next_id = max(self._next_id, int(new_ids.max()) + 1)
        if self._id_pos is None:
            self._reindex_ids()
        else:
            self._id_pos.update(zip(new_ids.tolist(), range(n0, n0 + m)))
        return new_ids

    def _extend(self, name: str, cur: np.ndarray | None, new: np.ndarray):
        """``cur`` with ``new`` appended, in a buffer with spare capacity so a run
        of small adds costs amortized O(rows added), not a full copy each time.
        The returned array is a view of the buffer's filled prefix."""
        bufs = self.__dict__.setdefault("_bufs", {})
        n = 0 if cur is None else len(cur)
        need = n + len(new)
        buf = bufs.get(name)
        if (
            buf is None
            or cur is None
            or cur.base is not buf
            or buf.shape[0] < need
            or buf.shape[1:] != new.shape[1:]
        ):
            # Exact on the first fill (a bulk create holds no slack); 25% slack
            # after, which keeps appends amortized O(1) per row.
            cap = need if n == 0 else need + max(need // 4, 1024)
            buf = np.empty((cap,) + new.shape[1:], dtype=new.dtype)
            if n:
                buf[:n] = cur
            bufs[name] = buf
        buf[n:need] = new
        return buf[:need]

    def _require_mutable(self) -> None:
        if self._mmap:
            raise RuntimeError(
                "index is memory-mapped (read/search only); "
                "reopen with TQEIndex.open(path) to mutate"
            )

    def add(self, embeddings: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        """Append new vectors, compressed by the existing basis; returns ids."""
        self._require_mutable()
        keep = self._originals is not None
        x = np.asarray(embeddings, dtype=np.float32)
        return self._append(x, ids, keep_originals=keep)

    def delete(self, ids) -> int:
        """Tombstone the rows for ``ids``. Returns how many were newly deleted."""
        self._require_mutable()
        deleted = 0
        for i in np.atleast_1d(np.asarray(ids, dtype=np.int64)):
            pos = self._id_pos.get(int(i))
            if pos is not None and not self._tomb[pos]:
                self._tomb[pos] = 1
                deleted += 1
        return deleted

    def compact(self) -> int:
        """Physically drop tombstoned rows. Returns rows reclaimed."""
        self._require_mutable()
        live = self._tomb == 0
        reclaimed = int((~live).sum())
        if reclaimed == 0:
            return 0
        self._adc._codes = np.ascontiguousarray(self._adc._codes[live])
        self._adc._cnorm = self._adc._cnorm[live].copy()
        self._adc._vrnorm = self._adc._vrnorm[live].copy()
        self._ids = self._ids[live].copy()
        self._tomb = np.zeros(len(self._ids), dtype=np.uint8)
        if self._originals is not None:
            self._originals = self._originals[live].copy()
        self._reindex_ids()
        return reclaimed

    def migrate(self, to_version: int) -> None:
        """Upgrade the on-disk format version in place."""
        self._require_mutable()
        if to_version not in _SUPPORTED:
            raise ValueError(f"unknown target version {to_version}; {_SUPPORTED}")
        if to_version < self._format_version:
            raise ValueError(f"cannot downgrade {self._format_version} -> {to_version}")
        # v1 -> v2 materializes explicit ids + tombstones; both already exist in
        # memory (open() synthesized them for v1), so the upgrade is a version bump
        # whose effect is that save() now writes those sections. v2 -> v3 is
        # likewise a bump: save() then bit-packs the codes and elides
        # arange-reconstructible ids/tombstones.
        self._format_version = to_version

    # ------------------------------------------------------------------ #
    # Queries                                                            #
    # ------------------------------------------------------------------ #
    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        rerank: int = 0,
        policy=None,
        block: int | None = None,
        exact: bool = False,
        mode: str | None = None,
        filter=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-``k`` external ids per query, excluding tombstoned rows.

        ``filter`` restricts the search to a set of rows: pass the external ids
        that may be returned (any iterable of ints; ids the index does not hold
        are ignored), or a boolean array with one entry per stored row, true
        where the row may be returned. The scan itself leaves out every other
        row, and every deleted row, before it keeps its top candidates. So a
        filtered search returns ``k`` rows whenever ``k`` live rows pass the
        filter, and neither a narrow filter nor a large number of deletions
        widens the candidate list. Where fewer than ``k`` rows qualify the
        remaining slots are id ``-1`` with score ``NaN``.

        With ``rerank > 0`` the top ``k * rerank`` ADC candidates are rescored
        exactly in the index's metric (against stored originals if kept, else the
        compressed reconstruction) — the high-recall two-stage path.

        Pass a :class:`~turboquant_pro.TQPRuntimePolicy` as ``policy`` for
        **adaptive** retrieval: single-pass by default, but if the top-k score
        boundary is tied (a fragile ranking) the policy escalates to an exact
        rerank automatically — cheap where margins are wide, conservative where
        they are not.

        **Which scorer runs is the caller's choice, and every search says which
        one did.** ``mode`` names it:

        * ``mode="exact"`` scores in numpy at full float precision: the
          reference semantics, bit for bit the same in RAM, memory-mapped and at
          any ``block``. Use it wherever a run has to be comparable to another
          run whose storage you do not control: certificate anchors, claim
          replay, a recorded plan re-run.
        * ``mode="fast"`` (the default) scores through the compiled kernel when
          it can. The kernel quantizes its per-dim table to 255 levels, which is
          what makes it fast and makes it *approximate*: its score sits within
          that resolution of the reference (measured at 0.5% to 2.3% of the
          top-k score spread across shapes) and it only reorders neighbours
          whose reference scores lie inside that margin. Where the kernel
          cannot run (no kernel built, a memory-mapped index, a ``block``, a
          metric or code width it does not scan) the reference scorer runs
          instead, and the provenance says why.

        ``exact=True`` is the older spelling of ``mode="exact"``, deprecated: it
        warns (``DeprecationWarning``) and will be removed in a later release.

        After the call, :attr:`last_scorer` holds the search's provenance (the
        mode asked for, the first-stage scorer that ran and its kernel
        parameters, the rerank width and basis, and any fallback reason); a
        trace records the same dict as ``scorer``. :meth:`scorer` answers the
        same question before searching. Rankings are reproducible bit for bit
        within a scorer, not across scorers, so compare only results whose
        provenance names the same first-stage scorer, or rerank against the
        originals, which lands both on nearly the same neighbours.

        See ``docs/DESIGN_fast_adc.md`` section 3b for the contract and the
        measurement behind the numbers.

        With a tracer active (:mod:`turboquant_pro.telemetry`) the call records one
        ``TQEIndex.search`` trace: the scan path, a ``scan`` stage (which includes
        encoding the queries) and, when reranking, a ``rerank`` stage that names its
        basis. Results are compared as approximate against exact only when the
        rerank read stored originals; a rerank of reconstructions is not exact.
        """
        if exact:
            # The Stable-API promise is a deprecation before a change (#375).
            warnings.warn(
                "TQEIndex.search(exact=True) is deprecated; pass mode='exact'",
                DeprecationWarning,
                stacklevel=2,
            )
        mode = _scorer.resolve_mode(mode, exact)
        k = _args.check_k(k)
        rerank = _args.check_rerank(rerank)
        q = _args.as_queries(queries, self._adc.input_dim)
        n_rows = self._adc.size
        if n_rows == 0:
            raise RuntimeError("index is empty")
        tr = _trace.begin(
            "TQEIndex.search",
            q,
            self._trace_identity(),
            k=k,
            rerank=rerank,
            block=block,
            mode=mode,
            policy=None if policy is None else type(policy).__name__,
        )
        n_dead = int(np.asarray(self._tomb).sum())
        # The scan skips deleted and filtered-out rows itself (#380), so the
        # candidate list is k * rerank however many rows are deleted.
        skip = self._skip_mask(filter, n_dead)
        want = k * max(rerank, 1)
        fetch = min(n_rows, want)
        # The scorer is the caller's (mode), not a side effect of storage: the
        # kernel and the reference are not interchangeable at the top-k
        # boundary (issue #171). "fast" falls back to the reference only where
        # the kernel cannot run, and says so.
        kernel, reason = self._fast_scorer(block)
        blocked = self._mmap or block is not None or mode == _scorer.EXACT
        if blocked:
            cand_pos, cand_sc = self._candidate_search(q, fetch, block or 262_144, skip)
            # The blocked scan scores in numpy at full float precision.
            path = "exact" if mode == _scorer.EXACT else "numpy"
        else:
            with _trace.quiet():  # this call's trace, not a second ADCIndex one
                cand_pos, cand_sc = self._adc.search(q, k=fetch, skip=skip)
            path = "kernel" if kernel else "numpy"
        rr_src = self._originals if (rerank and self._originals is not None) else None
        if path == "kernel":
            first_stage = _scorer.kernel_scorer(self._adc._kernel)
        else:
            first_stage = _scorer.EXACT_FLOAT
        self.last_scorer = _scorer.provenance(
            mode,
            first_stage,
            reason if mode == _scorer.FAST else None,
            kernel=self._adc._kernel,
            rerank_width=want if rerank else 0,
            rerank_basis="originals" if rr_src is not None else "reconstruction",
        )
        if tr:
            tr.set(scan_path=path, scorer=self.last_scorer)
            tr.lap(
                "scan",
                candidates=int(fetch),
                rows=int(n_rows),
                tombstoned=n_dead,
                filtered=filter is not None,
                blocked=bool(blocked),
            )

        out_ids = np.full((len(q), k), -1, dtype=np.int64)
        out_sc = np.full((len(q), k), np.nan, dtype=np.float32)
        # Rerank in the index's own metric, not raw dot: the corpus need not be
        # unit-norm.
        tomb = self._tomb
        first = None  # the first query's live candidates, for the trace
        for r in range(len(q)):
            pos = cand_pos[r]
            sc = cand_sc[r]
            live = (pos >= 0) & (np.asarray(tomb[pos]) == 0)
            keep = pos[live]
            ksc = sc[live]
            if r == 0:
                first = (self._ids[keep], ksc)
            if rerank and len(keep):
                # Reconstruct only the candidate rows — never the whole corpus.
                cand = (
                    np.asarray(rr_src[keep])
                    if rr_src is not None
                    else self._reconstruct_rows(keep)
                )
                rescored = exact_scores(q[r : r + 1], cand, self._metric)[0]
                order = np.argsort(-rescored, kind="stable")[:k]
                sel = keep[order]
                sels = rescored[order].astype(np.float32)
            else:
                sel = keep[:k]
                sels = ksc[:k]
            out_ids[r, : len(sel)] = self._ids[sel]
            out_sc[r, : len(sels)] = sels
        if tr and rerank:
            tr.lap(
                "rerank",
                candidates=int(want),
                basis="originals" if rr_src is not None else "reconstruction",
            )

        # Adaptive fallback: if a policy is given and this was a single-pass
        # search, escalate to exact rerank when the top-k boundary is tied.
        if policy is not None and rerank == 0 and self._originals is not None:
            finite = np.isfinite(out_sc).all(axis=1)
            if finite.sum() >= 1 and out_sc.shape[1] >= 2:
                decision = policy.evaluate_retrieval(out_sc[finite])
                if decision.conservative:
                    oversample = decision.params.get("oversample", 10)
                    with _trace.quiet():  # the escalation belongs to this trace
                        esc_ids, esc_sc = self.search(
                            queries,
                            k=k,
                            rerank=oversample,
                            block=block,
                            mode=mode,
                            filter=filter,
                        )
                    if tr:
                        tr.lap(
                            "rerank",
                            candidates=int(k * oversample),
                            basis="originals",
                            escalated=True,
                        )
                        tr.results(out_ids[:1], out_sc[:1], esc_ids[:1], esc_sc[0], k=k)
                        tr.finish()
                    return esc_ids, esc_sc
        if tr:
            self._trace_results(tr, first, out_ids, out_sc, k, rerank, rr_src)
        return out_ids, out_sc

    def _skip_mask(self, filter, n_dead: int) -> np.ndarray | None:
        """One uint8 per stored row, nonzero where a search must not return the
        row: deleted, or outside ``filter``. ``None`` when every row qualifies."""
        if filter is None:
            return np.asarray(self._tomb, dtype=np.uint8) if n_dead else None
        n = int(self._adc.size)
        if isinstance(filter, (str, bytes)):
            raise ValueError("filter must be integer ids or a boolean array")
        try:
            f = filter if isinstance(filter, np.ndarray) else np.asarray(list(filter))
        except TypeError:
            raise ValueError(
                "filter must be an iterable of integer ids or a boolean array "
                "over the stored rows"
            ) from None
        if f.dtype == np.bool_:
            if f.shape != (n,):
                raise ValueError(
                    f"a boolean filter needs one entry per stored row, ({n},); "
                    f"got shape {tuple(f.shape)}"
                )
            skip = (~f).astype(np.uint8)
        else:
            if f.ndim != 1 or (f.size and f.dtype.kind not in "iu"):
                raise ValueError(
                    "filter must be a 1-D sequence of integer ids or a boolean "
                    f"array over the stored rows; got dtype {f.dtype}, "
                    f"shape {tuple(f.shape)}"
                )
            if self._id_pos is None:  # memory-mapped: no id dictionary is built
                skip = (~np.isin(np.asarray(self._ids), f)).astype(np.uint8)
            else:
                skip = np.ones(n, dtype=np.uint8)
                get = self._id_pos.get
                pos = [p for p in (get(int(i)) for i in f.tolist()) if p is not None]
                if pos:
                    skip[np.asarray(pos, dtype=np.int64)] = 0
        if n_dead:
            skip |= np.asarray(self._tomb, dtype=np.uint8)
        return skip

    def _trace_results(self, tr, first, out_ids, out_sc, k, rerank, rr_src) -> None:
        """Record the first query's results and finish the trace. Approximate
        against exact only when the rerank read stored originals: a rerank of
        reconstructions is itself approximate, so its output is reported as the
        approximate list and no agreement is claimed."""
        if rerank and rr_src is not None and first is not None:
            tr.results(
                first[0][None, :], first[1][None, :], out_ids[:1], out_sc[0], k=k
            )
        else:
            tr.results(out_ids[:1], out_sc[:1], k=k)
        tr.finish()

    def _fast_scorer(self, block: int | None) -> tuple[bool, str | None]:
        """Can ``mode="fast"`` use the kernel here, and if not, why not."""
        if self._adc._kernel is None:
            return False, "no compiled kernel is built"
        if self._mmap:
            return False, "memory-mapped index: the kernel scans RAM only"
        if block is not None:
            return False, "block given: the bounded-memory scan is the reference"
        if not self._adc._kernel_scan():
            return False, (
                f"the kernel does not scan this index (metric {self._metric}, "
                f"{self._bits}-bit codes)"
            )
        return True, None

    def scorer(self, mode: str = "fast", block: int | None = None) -> dict:
        """The scorer provenance a search with ``mode`` and ``block`` would have,
        without searching (the rerank part is left out; it depends on the call).
        """
        mode = _scorer.resolve_mode(mode, False)
        kernel, reason = self._fast_scorer(block)
        use_kernel = mode == _scorer.FAST and kernel
        return _scorer.provenance(
            mode,
            (
                _scorer.kernel_scorer(self._adc._kernel)
                if use_kernel
                else _scorer.EXACT_FLOAT
            ),
            reason if mode == _scorer.FAST else None,
            kernel=self._adc._kernel,
        )

    def _trace_identity(self) -> dict:
        """What a trace needs to name this index (no payload)."""
        return {
            "kind": "TQEIndex",
            "rows": int(self.n_rows),
            "dim": int(self._pca.input_dim),
            "metric": self._metric,
            "bits": self._bits,
            "codebook": self._codebook,
            "format_version": self._format_version,
            "mmap": bool(self._mmap),
            "has_originals": self._originals is not None,
            "kernel": bool(self._adc.uses_kernel and not self._mmap),
        }

    def certify(
        self, sample: int = 512, n_anchors: int = 200, seed: int = 0
    ) -> RankCertificate:
        """Distribution-free rank certificate over a sample of live vectors.

        Requires stored originals (``keep_originals=True`` at create): the
        certificate compares the exact ranking to the compressed reconstruction's
        ranking. Acceptance is the Kendall-tau / Spearman floor, never cosine.
        """
        if self._originals is None:
            raise ValueError(
                "certify needs the original vectors; rebuild with keep_originals=True"
            )
        live = np.flatnonzero(self._tomb == 0)
        if len(live) == 0:
            raise RuntimeError("no live vectors to certify")
        rng = np.random.default_rng(seed)
        if len(live) <= sample:
            take = live
        else:
            take = rng.choice(live, size=sample, replace=False)
        orig = self._originals[take]
        codes = self._pipeline.compress_batch(orig)
        recon = np.asarray(self._pipeline.decompress_batch(codes))
        return certificate_from_embeddings(
            orig,
            recon,
            n_anchors=min(n_anchors, len(take)),
            metric=self._metric,
            seed=seed,
        )

    def _probe_recall(
        self, x: np.ndarray, rows: int, queries: int, k: int = _PROBE_K
    ) -> tuple[float, float]:
        """``(recall, standard error)``: recall@k of this index's quantizer on
        ``rows`` rows of ``x`` (a fixed sample), the first ``queries`` querying
        the rest; exact neighbours against neighbours among the reconstructed
        rows, in the index's metric. The error is over queries."""
        if len(x) > rows:
            pick = np.sort(np.random.default_rng(0).choice(len(x), rows, replace=False))
            x = x[pick]
        x = np.asarray(x, dtype=np.float32)
        q, c = x[:queries], x[queries:rows]
        recon = np.asarray(
            self._pipeline.decompress_batch(self._pipeline.compress_batch(c)),
            dtype=np.float32,
        )
        exact = exact_scores(q, c, self._metric)
        approx = exact_scores(q, recon, self._metric)
        te = np.argpartition(-exact, k - 1, axis=1)[:, :k]
        ta = np.argpartition(-approx, k - 1, axis=1)[:, :k]
        per_query = np.array(
            [len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(te, ta)]
        )
        se = float(per_query.std(ddof=1) / np.sqrt(len(per_query)))
        return float(per_query.mean()), se

    def drift(
        self,
        embeddings: np.ndarray,
        var_drop_threshold: float = 0.05,
        max_recall_drop: float = 0.05,
    ) -> DriftReport:
        """Does the index still retrieve well on ``embeddings``?

        ``stale`` is decided on recall, not variance (issue #354): recall@10 of
        the index's quantizer on a sample of the new batch (up to 1,000 rows, a
        quarter of them, at most 100, querying the rest) against the same probe
        on the build data. The baseline is measured now on stored originals
        when the index keeps them, at the batch's own sample size; otherwise it
        is the probe stored at build time (300 rows), and the batch needs at
        least that many rows. ``stale`` is True when recall falls by more than
        ``max_recall_drop`` plus two standard errors of the difference, False
        when it falls by less than the allowance minus that margin, and
        ``None`` (with ``reason``) otherwise or when the probe cannot run:
        never a silent "not stale". Larger batches narrow the margin.

        Retained variance and mean shift are reported as diagnostics;
        ``var_drop_threshold`` is kept for callers and no longer decides.
        """
        x = np.asarray(embeddings, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self._pca.input_dim:
            raise ValueError(
                f"embeddings must be (n, {self._pca.input_dim}), got {x.shape}"
            )
        centered = x - self._pca._mean
        total_var = float((centered**2).sum(axis=1).mean())
        proj = centered @ self._pca._components.T  # (n, out)
        kept_var = float((proj**2).sum(axis=1).mean())
        retained_new = kept_var / max(total_var, 1e-12)
        mean_shift = float(
            np.linalg.norm(x.mean(axis=0) - self._pca._mean)
            / max(np.linalg.norm(self._pca._mean), 1e-12)
        )
        diag = dict(
            mean_shift=mean_shift,
            retained_var_fit=self._fit_retained_var,
            retained_var_new=retained_new,
            retained_var_drop=self._fit_retained_var - retained_new,
        )

        base: float | None = None
        base_se = 0.0
        shape = None
        baseline = ""
        if self._originals is not None:
            live = np.flatnonzero(self._tomb == 0)
            shape = _probe_shape(min(len(x), len(live)))
            if shape is not None:
                # Gather only the sampled rows (originals may be memory-mapped).
                sel = live
                if len(live) > shape[0]:
                    rng = np.random.default_rng(0)
                    sel = np.sort(rng.choice(live, shape[0], replace=False))
                base, base_se = self._probe_recall(
                    np.asarray(self._originals[sel]), *shape
                )
                baseline = "stored originals"
        elif self._drift_probe is not None:
            p = self._drift_probe
            if len(x) >= p["rows"]:
                shape, base = (p["rows"], p["queries"]), float(p["recall"])
                base_se = float(p["se"])
                baseline = "build-time probe"
            else:
                return DriftReport(
                    **diag,
                    stale=None,
                    reason=(
                        f"the build-time probe used {p['rows']} rows; the batch "
                        f"has {len(x)}: pass at least {p['rows']} rows"
                    ),
                )
        if base is None or shape is None:
            why = (
                "too few rows to probe recall"
                if self._originals is not None
                else "the index keeps no originals and stores no build-time "
                "probe (written before drift probes): rebuild it to check drift"
            )
            return DriftReport(**diag, stale=None, reason=why)

        rows, queries = shape
        new, new_se = self._probe_recall(x, rows, queries)
        drop = base - new
        # The bar is in noise units: stale or fresh only when the drop clears
        # the allowance by two standard errors; in between, undetermined.
        margin = 2.0 * float(np.hypot(base_se, new_se))
        if drop - margin > max_recall_drop:
            stale: bool | None = True
        elif drop + margin <= max_recall_drop:
            stale = False
        else:
            stale = None
        reason = (
            f"recall@{_PROBE_K} {base:.3f} ({baseline}) -> {new:.3f} (new batch): "
            f"drop {drop:.3f} +/- {margin:.3f} against an allowance of "
            f"{max_recall_drop}"
        )
        if stale is None:
            reason += f"; too close to call on {rows} rows: pass more rows"
        return DriftReport(
            **diag,
            stale=stale,
            recall_fit=round(base, 6),
            recall_new=round(new, 6),
            recall_drop=round(drop, 6),
            probe={
                "k": _PROBE_K,
                "rows": rows,
                "queries": queries,
                "baseline": baseline,
                "max_recall_drop": max_recall_drop,
                "margin": round(margin, 6),
            },
            reason=reason,
        )

    # ------------------------------------------------------------------ #
    # Introspection                                                      #
    # ------------------------------------------------------------------ #
    @property
    def n_live(self) -> int:
        return int((self._tomb == 0).sum())

    @property
    def n_rows(self) -> int:
        return int(self._adc.size)

    def stats(self) -> dict:
        # Stored code bytes per row: v3 packs sub-byte codes (2/byte at 3-4 bit).
        if self._adc.size:
            dim = self._adc._codes.shape[1]
            slot = slot_bits_for(self._bits)
            bytes_per_vec = packed_cols(dim, slot) if self._format_version >= 3 else dim
        else:
            bytes_per_vec = 0
        return {
            "format_version": self._format_version,
            "n_rows": self.n_rows,
            "n_live": self.n_live,
            "n_tombstoned": self.n_rows - self.n_live,
            "input_dim": int(self._pca.input_dim),
            "output_dim": int(self._pca.output_dim),
            "bits": self._bits,
            "codebook": self._codebook,
            "code_bytes_per_vec": int(bytes_per_vec),
            "has_originals": self._originals is not None,
            "compression_ratio": round(float(self._pipeline.compression_ratio), 3),
            "metric": self._metric,
            "fit_retained_var": self._fit_retained_var,
        }

    # ------------------------------------------------------------------ #
    # Internals                                                          #
    # ------------------------------------------------------------------ #
    def _reindex_ids(self) -> None:
        self._id_pos = {int(i): p for p, i in enumerate(self._ids)}

    def _reconstruct_all(self) -> np.ndarray:
        """Reconstruct every stored vector into the input space (whiten=False)."""
        if self._pca.whiten:
            raise ValueError(
                "reconstruction-from-codes needs whiten=False; "
                "rebuild with keep_originals=True for exact rerank under whitening"
            )
        cc = self._adc._cent[self._adc._codes]  # (N, out) rotated unit dirs
        unrot = self._pipeline.quantizer._unrotate(cc)
        xp = self._adc._cnorm[:, None] * unrot
        return np.asarray(self._pca.inverse_transform(xp), dtype=np.float32)

    def _reconstruct_rows(self, positions: np.ndarray) -> np.ndarray:
        """Reconstruct just ``positions`` into the input space (whiten=False) —
        the bounded-memory rerank basis when originals are not stored."""
        if self._pca.whiten:
            raise ValueError(
                "reconstruction-from-codes needs whiten=False; "
                "rebuild with keep_originals=True for exact rerank under whitening"
            )
        cc = self._adc._cent[np.asarray(self._adc._codes[positions])]
        unrot = self._pipeline.quantizer._unrotate(cc)
        xp = np.asarray(self._adc._cnorm[positions])[:, None] * unrot
        return np.asarray(self._pca.inverse_transform(xp), dtype=np.float32)

    def _candidate_search(self, q: np.ndarray, kk: int, block: int, skip=None):
        """Blocked ADC top-``kk`` over the (possibly memory-mapped) codes. Rows
        whose ``skip`` byte is nonzero are left out and, when fewer than ``kk``
        other rows exist, the missing slots come back as index ``-1``.

        Streams the code array in row-blocks and keeps a running top-``kk``, so
        peak memory is ``O(n_queries * block)`` regardless of how many vectors
        the index holds. Returns ``(indices, scores)`` like ``ADCIndex.search``.
        """
        q_rot, qbias = self._adc._query_terms(q)
        cent, codes = self._adc._cent, self._adc._codes
        cnorm, vrnorm = self._adc._cnorm, self._adc._vrnorm
        n, nq = len(codes), len(q_rot)
        kk = min(kk, n)
        # Cap the block so n_queries * block stays bounded even for many queries.
        block = max(4096, min(block, 50_000_000 // max(nq, 1)))
        best_sc = np.full((nq, 0), -np.inf, dtype=np.float32)
        best_ix = np.full((nq, 0), -1, dtype=np.int64)
        for s in range(0, n, block):
            e = min(s + block, n)
            cc = cent[np.asarray(codes[s:e])]  # (B, out) float32
            adc = q_rot @ cc.T  # (nq, B)
            sc = score_block(
                self._metric,
                adc,
                qbias,
                np.asarray(cnorm[s:e]),
                np.asarray(vrnorm[s:e]),
            )
            sc = sc.astype(np.float32)
            if skip is not None:
                sc[:, skip[s:e] != 0] = -np.inf
            ix = np.broadcast_to(np.arange(s, e, dtype=np.int64), (nq, e - s))
            csc = np.concatenate([best_sc, sc], axis=1)
            cix = np.concatenate([best_ix, ix], axis=1)
            if csc.shape[1] > kk:
                part = np.argpartition(-csc, kk - 1, axis=1)[:, :kk]
                best_sc = np.take_along_axis(csc, part, axis=1)
                best_ix = np.take_along_axis(cix, part, axis=1)
            else:
                best_sc, best_ix = csc, cix
        order = np.argsort(-best_sc, axis=1)
        out_ix = np.take_along_axis(best_ix, order, axis=1)
        out_sc = np.take_along_axis(best_sc, order, axis=1)
        if skip is not None:
            out_ix = np.where(np.isneginf(out_sc), -1, out_ix)
        return out_ix, out_sc


def index_info(path: str) -> dict:
    """Cheap header/section summary without loading payloads (``tqp index info``)."""
    version, refs = read_directory(path)
    return {
        "path": path,
        "container_version": version,
        "sections": {r.name: {"length": r.length, "crc32": r.crc32} for r in refs},
    }
