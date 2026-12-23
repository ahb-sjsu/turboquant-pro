"""
Unit tests for cross-framework vector database export.

Tests the VectorDBExporter adapters for Milvus, Qdrant, Weaviate,
Pinecone, and the generic portable format.

Usage:
    pytest tests/test_export.py -v
"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from turboquant_pro.export import (
    GenericExporter,
    MilvusExporter,
    PineconeExporter,
    QdrantExporter,
    WeaviateExporter,
    export_compressed,
    native_quantization,
    supported_formats,
)
from turboquant_pro.pgvector import CompressedEmbedding, TurboQuantPGVector

# ------------------------------------------------------------------ #
# Helpers                                                             #
# ------------------------------------------------------------------ #

DIM = 128
BITS = 3
SEED = 42
N = 5


@pytest.fixture()
def tq() -> TurboQuantPGVector:
    return TurboQuantPGVector(dim=DIM, bits=BITS, seed=SEED)


@pytest.fixture()
def embeddings() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((N, DIM)).astype(np.float32)


@pytest.fixture()
def ids() -> list[int]:
    return list(range(N))


# ------------------------------------------------------------------ #
# GenericExporter                                                     #
# ------------------------------------------------------------------ #


class TestGenericExporter:
    """Tests for the portable generic export format."""

    def test_export_batch_length(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """Correct number of results."""
        exporter = GenericExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        assert len(records) == N

    def test_export_fields_present(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """Each record has id, vector_f32, compressed_b64, norm, dim, bits."""
        exporter = GenericExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            assert "id" in rec
            assert "vector_f32" in rec
            assert "compressed_b64" in rec
            assert "norm" in rec
            assert "dim" in rec
            assert "bits" in rec

    def test_roundtrip_via_base64(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """Decode base64, from_pgbytea, decompress matches export vector."""
        exporter = GenericExporter()
        records = exporter.export_batch(ids, embeddings, tq)

        for rec in records:
            bytea = base64.b64decode(rec["compressed_b64"])
            comp = CompressedEmbedding.from_pgbytea(bytea, rec["dim"], rec["bits"])
            decompressed = tq.decompress_embedding(comp)
            np.testing.assert_allclose(
                decompressed, np.array(rec["vector_f32"], dtype=np.float32), atol=1e-6
            )


# ------------------------------------------------------------------ #
# MilvusExporter                                                      #
# ------------------------------------------------------------------ #


class TestMilvusExporter:
    """Tests for the Milvus export adapter."""

    def test_format_name(self) -> None:
        assert MilvusExporter().format_name() == "milvus"

    def test_export_fields(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """id, vector, compressed_bytes present."""
        exporter = MilvusExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            assert "id" in rec
            assert "vector" in rec
            assert "compressed_bytes" in rec

    def test_vector_is_list(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """vector field is a Python list of floats."""
        exporter = MilvusExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            assert isinstance(rec["vector"], list)
            assert all(isinstance(v, float) for v in rec["vector"])


# ------------------------------------------------------------------ #
# QdrantExporter                                                      #
# ------------------------------------------------------------------ #


class TestQdrantExporter:
    """Tests for the Qdrant export adapter."""

    def test_format_name(self) -> None:
        assert QdrantExporter().format_name() == "qdrant"

    def test_named_vector(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """vector["default"] is a list."""
        exporter = QdrantExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            assert isinstance(rec["vector"], dict)
            assert "default" in rec["vector"]
            assert isinstance(rec["vector"]["default"], list)

    def test_payload_metadata(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """payload has tq_compressed, tq_bits, tq_dim."""
        exporter = QdrantExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            payload = rec["payload"]
            assert "tq_compressed" in payload
            assert "tq_bits" in payload
            assert "tq_dim" in payload
            assert payload["tq_bits"] == BITS
            assert payload["tq_dim"] == DIM


# ------------------------------------------------------------------ #
# WeaviateExporter                                                    #
# ------------------------------------------------------------------ #


class TestWeaviateExporter:
    """Tests for the Weaviate export adapter."""

    def test_format_name(self) -> None:
        assert WeaviateExporter().format_name() == "weaviate"

    def test_string_id(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """id is a string."""
        exporter = WeaviateExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            assert isinstance(rec["id"], str)

    def test_properties(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """properties has tq_compressed, tq_bits."""
        exporter = WeaviateExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            props = rec["properties"]
            assert "tq_compressed" in props
            assert "tq_bits" in props
            assert props["tq_bits"] == BITS


# ------------------------------------------------------------------ #
# PineconeExporter                                                    #
# ------------------------------------------------------------------ #


class TestPineconeExporter:
    """Tests for the Pinecone export adapter."""

    def test_format_name(self) -> None:
        assert PineconeExporter().format_name() == "pinecone"

    def test_string_id(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """id is a string."""
        exporter = PineconeExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            assert isinstance(rec["id"], str)

    def test_metadata(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """metadata has tq_compressed, tq_bits, tq_dim."""
        exporter = PineconeExporter()
        records = exporter.export_batch(ids, embeddings, tq)
        for rec in records:
            meta = rec["metadata"]
            assert "tq_compressed" in meta
            assert "tq_bits" in meta
            assert "tq_dim" in meta
            assert meta["tq_bits"] == BITS
            assert meta["tq_dim"] == DIM


# ------------------------------------------------------------------ #
# Convenience functions                                               #
# ------------------------------------------------------------------ #


class TestConvenienceFunction:
    """Tests for the module-level helper functions."""

    def test_supported_formats(self) -> None:
        """Returns all 5 format names."""
        formats = supported_formats()
        assert len(formats) == 5
        for name in ["generic", "milvus", "pinecone", "qdrant", "weaviate"]:
            assert name in formats

    def test_export_compressed_generic(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """Works with format='generic'."""
        records = export_compressed(ids, embeddings, tq, format="generic")
        assert len(records) == N
        assert "vector_f32" in records[0]

    def test_export_compressed_all_formats(
        self, ids: list[int], embeddings: np.ndarray, tq: TurboQuantPGVector
    ) -> None:
        """Works with each supported format."""
        for fmt in supported_formats():
            records = export_compressed(ids, embeddings, tq, format=fmt)
            assert len(records) == N, f"format={fmt!r} returned wrong count"


# ------------------------------------------------------------------ #
# Exporting for a target that quantizes on its side (issue #381)      #
# ------------------------------------------------------------------ #

_VECTOR_KEY = {
    "generic": lambda r: r["vector_f32"],
    "milvus": lambda r: r["vector"],
    "qdrant": lambda r: r["vector"]["default"],
    "weaviate": lambda r: r["vector"],
    "pinecone": lambda r: r["values"],
}


@pytest.mark.parametrize("fmt", sorted(_VECTOR_KEY))
def test_original_vectors_without_the_payload(fmt, ids, embeddings, tq):
    """``vector="original"`` sends the rows as given, and ``compressed=False``
    leaves the base64 copy out, so nothing is compressed at all."""

    class NoCompress:
        def compress_batch(self, x):
            raise AssertionError("nothing should be compressed")

    recs = export_compressed(
        ids, embeddings, NoCompress(), format=fmt, vector="original", compressed=False
    )
    assert len(recs) == N
    for r, row in zip(recs, embeddings):
        np.testing.assert_array_equal(
            np.asarray(_VECTOR_KEY[fmt](r), dtype=np.float32), row
        )
        assert "tq_compressed" not in str(r) and "compressed_b" not in str(r)


@pytest.mark.parametrize("fmt", sorted(_VECTOR_KEY))
def test_default_export_is_unchanged(fmt, ids, embeddings, tq):
    """The default still sends the reconstruction and the payload."""
    recs = export_compressed(ids, embeddings, tq, format=fmt)
    orig = export_compressed(ids, embeddings, tq, format=fmt, vector="original")
    first = np.asarray(_VECTOR_KEY[fmt](recs[0]), dtype=np.float32)
    expect = tq.decompress_embedding(tq.compress_batch(embeddings)[0])
    np.testing.assert_array_equal(first, expect)
    assert not np.array_equal(first, embeddings[0])  # 3 bits is lossy
    np.testing.assert_array_equal(
        np.asarray(_VECTOR_KEY[fmt](orig[0]), dtype=np.float32), embeddings[0]
    )
    assert "compressed" in str(recs[0]) and "compressed" in str(orig[0])


def test_export_refuses_an_unknown_vector_choice(ids, embeddings, tq):
    with pytest.raises(ValueError, match="vector must be one of"):
        export_compressed(ids, embeddings, tq, format="qdrant", vector="float16")


def test_native_quantization_settings():
    assert native_quantization("qdrant")["methods"] == ["scalar", "turbo"]
    assert native_quantization("pinecone")["methods"] == []
    q = native_quantization("qdrant", "turbo", bits=2)
    assert q["config"] == {"turbo": {"bits": "bits2"}}
    assert q["verified_against_server"] is False and q["source"].startswith("https://")
    assert native_quantization("qdrant", "turbo")["config"] == {
        "turbo": {"bits": "bits4"}
    }
    assert native_quantization("qdrant", "turbo", bits=1.5)["config"] == {
        "turbo": {"bits": "bits1_5"}
    }
    assert native_quantization("qdrant", "turbo", bits=2.0)["bits"] == 2
    assert native_quantization("qdrant", "scalar")["config"] == {
        "scalar": {"type": "int8"}
    }
    m = native_quantization("milvus", "hnsw_sq", bits=4)
    assert m["config"] == {"index_type": "HNSW_SQ", "params": {"sq_type": "SQ4U"}}
    assert native_quantization("milvus", "hnsw_sq")["config"]["params"] == {
        "sq_type": "SQ8"
    }
    assert native_quantization("milvus", "ivf_rabitq")["bits"] is None
    assert native_quantization("weaviate", "rq", bits=1)["config"] == {
        "quantizer": "rq",
        "bits": 1,
    }


@pytest.mark.parametrize(
    "args,match",
    [
        (("faiss",), "Unknown export format"),
        (("qdrant", "pq"), "no native quantization 'pq'"),
        (("pinecone", "turbo"), "known: none"),
        (("qdrant", "turbo", 3), "documents"),
        (("weaviate", "rq", 2), "documents"),
        (("milvus", "ivf_rabitq", 1), "takes no bit width"),
    ],
)
def test_native_quantization_refuses_what_is_not_documented(args, match):
    with pytest.raises(ValueError, match=match):
        native_quantization(*args)
