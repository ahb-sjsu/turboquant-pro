# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""
TurboQuant Pro: Embedding compression for LLM inference and vector databases.

Features:
- PCA-Matryoshka dimension reduction (PCAMatryoshka, PCAMatryoshkaPipeline)
- TurboQuant scalar quantization (2/3/4-bit) with bit-packing
- KV cache compression for LLM inference (TurboQuantKVCache) with per-channel KEY
  quantization (PerChannelKV) + PolarQuant values -- the correct asymmetric architecture
- pgvector embedding compression (TurboQuantPGVector)
- NATS message bus transport compression (TurboQuantNATSCodec)

Typical usage::

    from turboquant_pro import PCAMatryoshka

    pca = PCAMatryoshka(input_dim=1024, output_dim=384)
    pca.fit(sample_embeddings)
    pipeline = pca.with_quantizer(bits=3)  # ~27x compression
    compressed = pipeline.compress(embedding)
"""

from .a2_probe import (
    A2ProbeResult,
    displacement_decomposition,
    probe_quotient,
    recommend_key_quantizer,
    tangential_fraction,
)
from .adc_index import ADCIndex
from .agent_tools import (
    best_compression_at_recall,
    certify_ranking,
    list_tools,
    recommend_kv_key_quantizer,
)
from .ans_codec import ANSCodec
from .auto_compress import AutoCompressResult, auto_compress
from .autoconfig import AutoConfig
from .autotune import run_autotune
from .backend import to_numpy, torch_decode
from .behavioral_agreement import (
    BehavioralReport,
    FlipResult,
    NoiseFloor,
    behavioral_agreement,
    correctness_agreement,
    evaluate,
    flip_rate,
    noise_floor,
)
from .cache_adapter import CompressedEmbeddingCache, InMemoryCacheBackend
from .calibration import calibrate_key_quantizer
from .consumers import (
    ConsumerSpec,
    available_consumers,
    create_consumer,
    register_consumer,
)
from .core import CompressedKV, TurboQuantKV, TurboQuantKVCache
from .distributed import (
    Router,
    ShardServer,
    build_cell_placement,
    partition_manifest,
    scatter_gather,
    scatter_gather_routed,
)
from .export import (
    GenericExporter,
    MilvusExporter,
    PineconeExporter,
    QdrantExporter,
    VectorDBExporter,
    WeaviateExporter,
    export_compressed,
    supported_formats,
)
from .false_clear import (
    FalseClearReport,
    false_clear,
    false_clear_from_scores,
)
from .hardware import HardwareInfo, HardwareProfile, detect_gpu, get_hardware_profile
from .hnsw import CompressedHNSW
from .index import (
    DriftReport,
    TQEIndex,
    index_info,
)
from .index_file import IndexCorruptionError
from .ivf import IVFIndex
from .modality import (
    ModalityPreset,
    get_modality_preset,
    get_presets_by_modality,
    list_modality_presets,
)
from .monitor import QualityMonitor
from .nats_codec import TurboQuantNATSCodec
from .nats_transport import (
    NatsShardServer,
    NatsTransport,
    nats_transport,
    shard_pool_manifest,
)
from .operator_sensitivity import (
    RoutingSensitivity,
    StateDecaySensitivity,
    decay_gain,
    decay_sensitivity,
    decay_time_constant,
    differential_fraction,
    predict_routing_flips,
    quantize_decay,
    routing_margins,
    routing_sensitivity,
    state_decay_sensitivity,
)
from .operator_trace import (
    OperatorPlan,
    OperatorRegime,
    QuantizationDiscipline,
    QuantTarget,
    TensorRegime,
    discipline_for,
    recommend_quantization,
    trace_operators,
)
from .pca import (
    EigenweightedPipeline,
    PCACompressedEmbedding,
    PCAFitResult,
    PCAMatryoshka,
    PCAMatryoshkaPipeline,
)
from .per_channel_kv import CompressedPerChannelKV, PerChannelKV
from .pgvector import CompressedEmbedding, TurboQuantPGVector
from .planner import (
    ABSTAIN,
    Artifact,
    Budget,
    CompressionPlan,
    CompressionPlanner,
    QualityFloor,
    QuantizationControlPlane,
    WorkloadSpec,
    replay_plan,
)
from .plugin_conformance import (
    ConformanceReport,
    assert_conformance,
    run_conformance,
)
from .plugins import (
    PluginSpec,
    available_plugins,
)
from .plugins import (
    create as create_quantizer,
)
from .plugins import (
    register as register_plugin,
)
from .rank_certificate import (
    RankCertificate,
    certificate_from_embeddings,
    certify,
    max_certifiable_kappa,
    measure_kappa,
    mu_hat,
)
from .rerank_tier import NpyOriginalStore, rerank_candidates
from .runtime_policy import RuntimeDecision, TQPRuntimePolicy
from .sharded_index import ShardedIndex
from .vllm_plugin import TurboQuantKVManager

__all__ = [
    "ADCIndex",
    "ANSCodec",
    "AutoCompressResult",
    "AutoConfig",
    "auto_compress",
    "best_compression_at_recall",
    "certify_ranking",
    "recommend_kv_key_quantizer",
    "list_tools",
    "behavioral_agreement",
    "BehavioralReport",
    "correctness_agreement",
    "evaluate",
    "flip_rate",
    "FlipResult",
    "noise_floor",
    "NoiseFloor",
    "CompressedKV",
    "to_numpy",
    "torch_decode",
    "CompressedPerChannelKV",
    "PerChannelKV",
    "calibrate_key_quantizer",
    "PluginSpec",
    "available_plugins",
    "create_quantizer",
    "register_plugin",
    "ConformanceReport",
    "run_conformance",
    "assert_conformance",
    "CompressedEmbedding",
    "CompressedEmbeddingCache",
    "CompressedHNSW",
    "GenericExporter",
    "detect_gpu",
    "EigenweightedPipeline",
    "export_compressed",
    "get_hardware_profile",
    "HardwareInfo",
    "HardwareProfile",
    "InMemoryCacheBackend",
    "MilvusExporter",
    "PCACompressedEmbedding",
    "PineconeExporter",
    "PCAFitResult",
    "PCAMatryoshka",
    "PCAMatryoshkaPipeline",
    "QdrantExporter",
    "QualityMonitor",
    "A2ProbeResult",
    "displacement_decomposition",
    "probe_quotient",
    "recommend_key_quantizer",
    "tangential_fraction",
    "OperatorRegime",
    "QuantTarget",
    "QuantizationDiscipline",
    "TensorRegime",
    "OperatorPlan",
    "discipline_for",
    "trace_operators",
    "recommend_quantization",
    "routing_margins",
    "differential_fraction",
    "predict_routing_flips",
    "routing_sensitivity",
    "RoutingSensitivity",
    "decay_gain",
    "decay_time_constant",
    "decay_sensitivity",
    "quantize_decay",
    "state_decay_sensitivity",
    "StateDecaySensitivity",
    "TQEIndex",
    "ShardedIndex",
    "ShardServer",
    "scatter_gather",
    "scatter_gather_routed",
    "partition_manifest",
    "build_cell_placement",
    "Router",
    "NatsShardServer",
    "NatsTransport",
    "nats_transport",
    "shard_pool_manifest",
    "NpyOriginalStore",
    "rerank_candidates",
    "IVFIndex",
    "DriftReport",
    "index_info",
    "IndexCorruptionError",
    "TQPRuntimePolicy",
    "RuntimeDecision",
    "RankCertificate",
    "certificate_from_embeddings",
    "certify",
    "max_certifiable_kappa",
    "measure_kappa",
    "mu_hat",
    "ABSTAIN",
    "Artifact",
    "Budget",
    "CompressionPlan",
    "CompressionPlanner",
    "QualityFloor",
    "QuantizationControlPlane",
    "WorkloadSpec",
    "replay_plan",
    "ConsumerSpec",
    "available_consumers",
    "create_consumer",
    "register_consumer",
    "FalseClearReport",
    "false_clear",
    "false_clear_from_scores",
    "TurboQuantKV",
    "TurboQuantKVCache",
    "TurboQuantNATSCodec",
    "supported_formats",
    "TurboQuantPGVector",
    "VectorDBExporter",
    "run_autotune",
    "TurboQuantKVManager",
    "WeaviateExporter",
    "ModalityPreset",
    "get_modality_preset",
    "get_presets_by_modality",
    "list_modality_presets",
]

# Optional integrations load on first use, not at ``import turboquant_pro``:
# importing hf_cache pulls in torch and transformers (5.2 of the 6.0 s the
# package took to import where they are installed, issue #375), and faiss_index
# and cuda_search need FAISS and CuPy. An integration whose dependency is
# missing raises an AttributeError naming the failed import when the name is
# used, instead of being hidden by a blanket ``except``. They are not in
# ``__all__``, so a star import does not load them.
_LAZY = {
    "TurboQuantCache": "hf_cache",
    "TurboQuantLayer": "hf_cache",
    "enable_turboquant_cache": "hf_cache",
    "TurboQuantFAISS": "faiss_index",
    "GPUADCCorpus": "cuda_search",
    "gpu_adc_search": "cuda_search",
    "gpu_hamming_search": "cuda_search",
    "gpu_l2_search": "cuda_search",
    "pack_binary": "cuda_search",
}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'turboquant_pro' has no attribute {name!r}")
    import importlib

    try:
        mod = importlib.import_module(f".{module}", __name__)
    except ImportError as e:
        # AttributeError, as when the name was simply absent before, so that
        # hasattr() and tools that walk dir() (pydoc, IDEs, Sphinx) still work;
        # the message and the chained error say what is missing.
        raise AttributeError(
            f"turboquant_pro.{name} is unavailable: importing "
            f"turboquant_pro.{module} failed ({e})"
        ) from e
    value = getattr(mod, name)
    globals()[name] = value  # later lookups skip __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


__version__ = "2.0.0a3"
