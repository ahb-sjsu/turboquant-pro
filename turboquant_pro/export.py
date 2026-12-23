# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""
Cross-framework vector database export for TurboQuant-compressed embeddings.

Provides adapters for exporting TurboQuant-compressed embeddings to popular
vector databases.  Each adapter produces dicts (or dict-like structures)
that are ready for the target DB's upsert / insert API.

By default every exported record carries **both** the decompressed float32
vector (so the DB can use it for native ANN indexing) **and** the compressed
bytes as a base64 string (for bulk transfer or cold storage). The target then
stores a full float32 vector plus the payload, so nothing is saved there
(issue #381). Two options change that:

- ``vector="original"`` sends the rows as given instead of their lossy
  reconstruction, so a target that quantizes natively does not quantize an
  already-quantized vector;
- ``compressed=False`` leaves the base64 payload out.

:func:`native_quantization` returns the setting each target documents for
storing vectors quantized on its side.

Supported targets:

  - **Milvus**    — float list vectors, binary data as base64 strings
  - **Qdrant**    — named vectors with arbitrary payloads
  - **Weaviate**  — string UUIDs, properties dict
  - **Pinecone**  — string IDs with metadata
  - **Generic**   — portable JSON-serializable format

Usage::

    from turboquant_pro.export import export_compressed

    records = export_compressed(ids, embeddings, tq, format="qdrant")
    # -> list of dicts ready for qdrant_client.upsert()
"""

from __future__ import annotations

import base64
import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .pgvector import TurboQuantPGVector

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Abstract base                                                       #
# ------------------------------------------------------------------ #

VECTOR_CHOICES = ("reconstructed", "original")


def _rows(embeddings, tq, vector: str, compressed: bool):
    """Per row: ``(float list, base64 payload or None, CompressedEmbedding or None)``.

    Nothing is compressed when neither the reconstruction nor the payload is
    asked for."""
    if vector not in VECTOR_CHOICES:
        raise ValueError(f"vector must be one of {VECTOR_CHOICES}, got {vector!r}")
    x = np.asarray(embeddings, dtype=np.float32)
    need = compressed or vector == "reconstructed"
    comps = tq.compress_batch(x) if need else [None] * len(x)
    out = []
    for i, comp in enumerate(comps):
        vec = tq.decompress_embedding(comp) if vector == "reconstructed" else x[i]
        b64 = (
            base64.b64encode(comp.to_pgbytea()).decode("ascii") if compressed else None
        )
        out.append((vec.tolist(), b64, comp))
    return out


class VectorDBExporter(ABC):
    """Abstract base for vector DB export adapters."""

    @abstractmethod
    def export_batch(
        self,
        ids: list,
        embeddings: np.ndarray,
        tq: TurboQuantPGVector,
        *,
        vector: str = "reconstructed",
        compressed: bool = True,
    ) -> list[dict]:
        """Convert embeddings to the target DB's format.

        Args:
            ids: List of vector IDs.
            embeddings: (n, dim) float32 array of original embeddings.
            tq: TurboQuantPGVector instance for compression parameters.
            vector: ``"reconstructed"`` (default) sends the decompressed
                vector; ``"original"`` sends the rows as given.
            compressed: include the compressed bytes as base64 (default).

        Returns:
            List of dicts ready for the target DB's upsert API.
        """

    @abstractmethod
    def format_name(self) -> str:
        """Return the target format name."""


# ------------------------------------------------------------------ #
# Concrete adapters                                                   #
# ------------------------------------------------------------------ #


class MilvusExporter(VectorDBExporter):
    """Export as Milvus-compatible dicts.

    Milvus uses float lists for vectors and binary data as base64 strings.
    """

    def format_name(self) -> str:
        return "milvus"

    def export_batch(
        self, ids, embeddings, tq, *, vector="reconstructed", compressed=True
    ) -> list[dict]:
        records: list[dict] = []
        for i, (vec, b64, _) in enumerate(_rows(embeddings, tq, vector, compressed)):
            rec = {"id": ids[i], "vector": vec}
            if compressed:
                rec["compressed_bytes"] = b64
            records.append(rec)
        return records


class QdrantExporter(VectorDBExporter):
    """Export as Qdrant-compatible point dicts.

    Qdrant uses named vectors with arbitrary payloads.
    """

    def format_name(self) -> str:
        return "qdrant"

    def export_batch(
        self, ids, embeddings, tq, *, vector="reconstructed", compressed=True
    ) -> list[dict]:
        records: list[dict] = []
        for i, (vec, b64, comp) in enumerate(_rows(embeddings, tq, vector, compressed)):
            payload = {}
            if compressed:
                payload = {
                    "tq_compressed": b64,
                    "tq_bits": comp.bits,
                    "tq_dim": comp.dim,
                }
            records.append(
                {"id": ids[i], "vector": {"default": vec}, "payload": payload}
            )
        return records


class WeaviateExporter(VectorDBExporter):
    """Export as Weaviate-compatible objects.

    Weaviate uses string UUIDs and a properties dict.
    """

    def format_name(self) -> str:
        return "weaviate"

    def export_batch(
        self, ids, embeddings, tq, *, vector="reconstructed", compressed=True
    ) -> list[dict]:
        records: list[dict] = []
        for i, (vec, b64, comp) in enumerate(_rows(embeddings, tq, vector, compressed)):
            props = {}
            if compressed:
                props = {"tq_compressed": b64, "tq_bits": comp.bits}
            records.append({"id": str(ids[i]), "vector": vec, "properties": props})
        return records


class PineconeExporter(VectorDBExporter):
    """Export as Pinecone-compatible upsert dicts.

    Pinecone uses string IDs with metadata.
    """

    def format_name(self) -> str:
        return "pinecone"

    def export_batch(
        self, ids, embeddings, tq, *, vector="reconstructed", compressed=True
    ) -> list[dict]:
        records: list[dict] = []
        for i, (vec, b64, comp) in enumerate(_rows(embeddings, tq, vector, compressed)):
            meta = {}
            if compressed:
                meta = {
                    "tq_compressed": b64,
                    "tq_bits": comp.bits,
                    "tq_dim": comp.dim,
                }
            records.append({"id": str(ids[i]), "values": vec, "metadata": meta})
        return records


class GenericExporter(VectorDBExporter):
    """Export a portable JSON-serializable format.

    Includes the full float32 vector, compressed bytes as base64, the
    original norm, dimension, and bit width.
    """

    def format_name(self) -> str:
        return "generic"

    def export_batch(
        self, ids, embeddings, tq, *, vector="reconstructed", compressed=True
    ) -> list[dict]:
        records: list[dict] = []
        for i, (vec, b64, comp) in enumerate(_rows(embeddings, tq, vector, compressed)):
            rec = {"id": ids[i], "vector_f32": vec}
            if compressed:
                rec.update(
                    compressed_b64=b64, norm=comp.norm, dim=comp.dim, bits=comp.bits
                )
            records.append(rec)
        return records


# ------------------------------------------------------------------ #
# Exporter registry                                                   #
# ------------------------------------------------------------------ #

_EXPORTERS: dict[str, type[VectorDBExporter]] = {
    "milvus": MilvusExporter,
    "qdrant": QdrantExporter,
    "weaviate": WeaviateExporter,
    "pinecone": PineconeExporter,
    "generic": GenericExporter,
}


# ------------------------------------------------------------------ #
# Native quantization settings of the targets                         #
# ------------------------------------------------------------------ #

#: When the settings below were read from each target's documentation.
NATIVE_QUANTIZATION_CHECKED = "2026-12-23"

# Each entry: where the setting goes, the setting, the bit widths the target's
# documentation lists (None when it lists none), the version its documentation
# gives, and the page. Read from the documentation only; none was run against
# a live server.
_NATIVE: dict[str, dict[str, dict]] = {
    "qdrant": {
        "turbo": {
            "where": "quantization_config of the collection (create or PATCH)",
            "config": lambda bits: {
                "turbo": {"bits": "bits" + str(bits).replace(".", "_")}
            },
            "bits": {1: "1", 1.5: "1.5", 2: "2", 4: "4", 8: "8"},
            "default_bits": 4,
            "since": "Qdrant 1.18 (8 bits: 1.20)",
            "source": "https://qdrant.tech/documentation/manage-data/quantization/",
        },
        "scalar": {
            "where": "quantization_config of the collection (create or PATCH)",
            "config": lambda bits: {"scalar": {"type": "int8"}},
            "bits": {8: "8"},
            "default_bits": 8,
            "since": "Qdrant 1.1",
            "source": "https://qdrant.tech/documentation/manage-data/quantization/",
        },
    },
    "milvus": {
        "hnsw_sq": {
            "where": "index_params of the vector field (add metric_type)",
            "config": lambda bits: {
                "index_type": "HNSW_SQ",
                "params": {"sq_type": f"SQ{bits}" if bits != 4 else "SQ4U"},
            },
            "bits": {4: "4", 6: "6", 8: "8"},
            "default_bits": 8,
            "since": "the page gives no minimum version (SQ4U: Milvus 2.6.8)",
            "source": "https://milvus.io/docs/hnsw-sq.md",
        },
        "ivf_rabitq": {
            "where": "index_params of the vector field (add metric_type)",
            "config": lambda bits: {
                "index_type": "IVF_RABITQ",
                "params": {"nlist": 1024},
            },
            "bits": None,
            "default_bits": None,
            "since": "Milvus 2.6",
            "source": "https://milvus.io/docs/ivf-rabitq.md",
        },
    },
    "weaviate": {
        "rq": {
            "where": "quantizer of the vector index, Python v4 client: "
            "Configure.VectorIndex.Quantizer.rq(bits=...)",
            "config": lambda bits: {"quantizer": "rq", "bits": bits},
            "bits": {1: "1", 4: "4", 8: "8"},
            "default_bits": 8,
            "since": "Weaviate 1.32 (1 bit: 1.33; 4 bits, hnsw only: 1.40)",
            "source": "https://docs.weaviate.io/weaviate/configuration/"
            "compression/rq-compression",
        },
        "sq": {
            "where": "quantizer of the vector index, Python v4 client: "
            "Configure.VectorIndex.Quantizer.sq()",
            "config": lambda bits: {"quantizer": "sq"},
            "bits": {8: "8"},
            "default_bits": 8,
            "since": "the page gives no minimum version",
            "source": "https://docs.weaviate.io/weaviate/configuration/"
            "compression/sq-compression",
        },
    },
}


def native_quantization(
    format: str,  # noqa: A002
    method: str | None = None,
    bits: float | None = None,
) -> dict:
    """The setting that makes a target store vectors quantized on its side.

    The exporters hand a target float32 vectors; whether it keeps them at
    four bytes a dimension is the target's setting, not the export's. This
    returns that setting as the target's documentation gives it::

        native_quantization("qdrant", "turbo", bits=2)
        # {"target": "qdrant", "method": "turbo",
        #  "config": {"turbo": {"bits": "bits2"}}, "where": ..., ...}

    ``method=None`` lists the methods known for the target. With native
    quantization, export with ``vector="original"`` so the target quantizes
    the rows and not their reconstruction.

    The settings were read from the documentation on
    :data:`NATIVE_QUANTIZATION_CHECKED` and were **not** run against a live
    server; ``source`` is the page to check. Pinecone and the generic format
    have no entry: no user-set quantization was found in Pinecone's index
    documentation.
    """
    if format not in _EXPORTERS:
        raise ValueError(
            f"Unknown export format {format!r}; choose from {supported_formats()}"
        )
    methods = _NATIVE.get(format, {})
    if method is None:
        return {"target": format, "methods": sorted(methods)}
    if method not in methods:
        raise ValueError(
            f"no native quantization {method!r} recorded for {format!r}; "
            f"known: {sorted(methods) or 'none'}"
        )
    m = methods[method]
    if m["bits"] is None:
        if bits is not None:
            raise ValueError(f"{format} {method} takes no bit width")
    else:
        bits = m["default_bits"] if bits is None else bits
        if isinstance(bits, float) and bits.is_integer():
            bits = int(bits)
        if bits not in m["bits"]:
            raise ValueError(
                f"{format} {method} documents {sorted(m['bits'])} bits, got {bits!r}"
            )
    return {
        "target": format,
        "method": method,
        "bits": bits,
        "config": m["config"](bits),
        "where": m["where"],
        "since": m["since"],
        "source": m["source"],
        "checked": NATIVE_QUANTIZATION_CHECKED,
        "verified_against_server": False,
    }


# ------------------------------------------------------------------ #
# Convenience helpers                                                 #
# ------------------------------------------------------------------ #


def supported_formats() -> list[str]:
    """Return the list of supported export format names."""
    return sorted(_EXPORTERS.keys())


def export_compressed(
    ids: list,
    embeddings: np.ndarray,
    tq: TurboQuantPGVector,
    format: str = "generic",  # noqa: A002
    *,
    vector: str = "reconstructed",
    compressed: bool = True,
) -> list[dict]:
    """Convenience function: export compressed embeddings in one call.

    Creates the appropriate exporter for *format* and calls
    :meth:`VectorDBExporter.export_batch`.

    Args:
        ids: List of vector IDs.
        embeddings: (n, dim) float32 array of original embeddings.
        tq: TurboQuantPGVector instance for compression parameters.
        format: Target format name (see :func:`supported_formats`).
        vector: ``"reconstructed"`` (default) sends the decompressed vector;
            ``"original"`` sends the rows as given, for a target that
            quantizes on its side (see :func:`native_quantization`).
        compressed: include the compressed bytes as base64 (default).

    Returns:
        List of dicts ready for the target DB's upsert API.

    Raises:
        ValueError: If *format* is not one of the supported names.
    """
    if format not in _EXPORTERS:
        raise ValueError(
            f"Unknown export format {format!r}; choose from {supported_formats()}"
        )
    exporter = _EXPORTERS[format]()
    return exporter.export_batch(
        ids, embeddings, tq, vector=vector, compressed=compressed
    )
