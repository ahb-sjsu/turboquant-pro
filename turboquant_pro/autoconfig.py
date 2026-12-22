# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""
Unified auto-configuration for TurboQuant KV cache compression.

Reads a HuggingFace model configuration and automatically selects the
best compression parameters — asymmetric K/V bit allocation, RoPE-aware
boosting, and target-based presets — so that users get optimal results
without manual tuning.

Usage::

    from turboquant_pro.autoconfig import AutoConfig

    # From a HuggingFace model name (requires transformers)
    cfg = AutoConfig.from_pretrained("meta-llama/Llama-3-8B")

    # From a local config dict
    cfg = AutoConfig.from_dict({
        "head_dim": 128,
        "num_key_value_heads": 8,
        "num_hidden_layers": 32,
        "rope_theta": 500000.0,
        "max_position_embeddings": 8192,
    })

    # Get a configured TurboQuantKV
    tq = cfg.build_quantizer()

    # Get a configured TurboQuantKVCache
    cache = cfg.build_cache(hot_window=512)

    # Get a configured RoPEAwareQuantizer
    rq = cfg.build_rope_quantizer()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from . import rope_geometry as _rg

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Known model registry                                                 #
# ------------------------------------------------------------------ #

_MODEL_REGISTRY: dict[str, dict] = {
    "llama-3-8b": dict(
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=32,
        rope_theta=500000.0,
        max_position_embeddings=8192,
    ),
    "llama-3-70b": dict(
        head_dim=128,
        num_attention_heads=64,
        num_key_value_heads=8,
        num_hidden_layers=80,
        rope_theta=500000.0,
        max_position_embeddings=8192,
    ),
    "gemma-2-27b": dict(
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=16,
        num_hidden_layers=46,
        rope_theta=10000.0,
        max_position_embeddings=8192,
        sliding_window=4096,  # alternate layers are local
    ),
    "gemma-2-9b": dict(
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_hidden_layers=42,
        rope_theta=10000.0,
        max_position_embeddings=8192,
        sliding_window=4096,
    ),
    "gemma-4-27b-a4b": dict(
        head_dim=256,
        num_attention_heads=8,
        num_key_value_heads=1,
        num_hidden_layers=48,
        rope_theta=10000.0,
        max_position_embeddings=262144,
    ),
    "qwen2.5-7b": dict(
        head_dim=128,
        num_attention_heads=28,
        num_key_value_heads=4,
        num_hidden_layers=28,
        rope_theta=1000000.0,
        max_position_embeddings=131072,
    ),
    "qwen2.5-72b": dict(
        head_dim=128,
        num_attention_heads=64,
        num_key_value_heads=8,
        num_hidden_layers=80,
        rope_theta=1000000.0,
        max_position_embeddings=131072,
    ),
    "mistral-7b": dict(
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=32,
        rope_theta=10000.0,
        max_position_embeddings=32768,
        sliding_window=4096,  # v0.1
    ),
    # Added 2026-12-21 from the published config.json files (issue #359).
    "llama-3.1-8b": dict(
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=32,
        rope_theta=500000.0,
        max_position_embeddings=131072,
        rope_scaling=dict(
            rope_type="llama3",
            factor=8.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            original_max_position_embeddings=8192,
        ),
    ),
    "qwen3-8b": dict(
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=36,
        rope_theta=1000000.0,
        max_position_embeddings=40960,
    ),
    "phi-2": dict(
        hidden_size=2560,
        num_attention_heads=32,
        num_key_value_heads=32,
        num_hidden_layers=32,
        rope_theta=10000.0,
        max_position_embeddings=2048,
        partial_rotary_factor=0.4,  # 32 of each head's 80 channels rotate
    ),
}

# Aliases: map common HuggingFace model name patterns to registry keys
_MODEL_ALIASES: dict[str, str] = {
    "meta-llama/llama-3-8b": "llama-3-8b",
    "meta-llama/meta-llama-3-8b": "llama-3-8b",
    "meta-llama/llama-3-70b": "llama-3-70b",
    "meta-llama/meta-llama-3-70b": "llama-3-70b",
    "google/gemma-2-27b": "gemma-2-27b",
    "google/gemma-2-9b": "gemma-2-9b",
    "google/gemma-4-27b-a4b": "gemma-4-27b-a4b",
    "qwen/qwen2.5-7b": "qwen2.5-7b",
    "qwen/qwen2.5-72b": "qwen2.5-72b",
    "mistralai/mistral-7b-v0.1": "mistral-7b",
    "mistralai/mistral-7b": "mistral-7b",
    "meta-llama/llama-3.1-8b": "llama-3.1-8b",
    "meta-llama/meta-llama-3.1-8b": "llama-3.1-8b",
    "qwen/qwen3-8b": "qwen3-8b",
    "microsoft/phi-2": "phi-2",
}


# ------------------------------------------------------------------ #
# Target presets                                                       #
# ------------------------------------------------------------------ #
#
# Keys default to 4-bit. Attention scores are softmax(QK^T/sqrt(d)), so key
# quantization error is amplified through the softmax: on real Qwen2.5-7B
# activations, 4-bit keys roughly halve the per-layer attention-output error vs
# 3-bit (~5% vs ~12% median with an fp16 sink+hot window) -- see
# benchmarks/RESULTS_longbench.md. Values are far less sensitive and carry the
# compression. Only the explicit ``extreme`` preset drops keys below 4-bit.

_TARGETS: dict[str, dict] = {
    "quality": {
        "key_bits": 4,
        "value_bits": 4,
        "rope_aware": True,
        "description": "Maximum reconstruction quality (K4/V4 + RoPE boost)",
    },
    "balanced": {
        "key_bits": 4,
        "value_bits": 3,
        "rope_aware": True,
        "description": "Best quality/compression tradeoff (K4/V3 + RoPE boost)",
    },
    "compression": {
        "key_bits": 4,
        "value_bits": 2,
        "rope_aware": True,
        "description": "Maximum compression at safe key quality (K4/V2 + RoPE boost)",
    },
    "extreme": {
        "key_bits": 2,
        "value_bits": 2,
        "rope_aware": False,
        "description": "Extreme compression, lower quality (K2/V2; below the 4-bit "
        "key default -- opt in knowingly)",
    },
}


# ------------------------------------------------------------------ #
# AutoConfig                                                           #
# ------------------------------------------------------------------ #


@dataclass
class AutoConfig:
    """Unified auto-configuration for TurboQuant KV cache compression.

    Encapsulates model architecture parameters and compression target,
    producing fully configured compressor instances via ``build_*()``
    methods.

    Attributes:
        head_dim: Dimension per attention head.
        n_kv_heads: Number of key-value attention heads per layer.
        n_layers: Number of transformer layers.
        rope_theta: RoPE base frequency.
        max_seq_len: Maximum position embeddings (context length).
        key_bits: Quantisation bits for keys.
        value_bits: Quantisation bits for values.
        rope_aware: Whether to apply RoPE-aware bit boosting.
        target: Name of the target preset used.
        model_name: Model name (if resolved from registry/HF).
        key_zero_point: asym-NF4 key zero-point mode ("auto" | "calibrated" |
            "sparse" | "bias"); "auto" resolves per family at build time.
        rotary_dim: key channels that rotate (``None`` = all; Phi-2 rotates 40%).
        rope_layout: ``"half"`` (Hugging Face / vLLM for Llama, Qwen, Mistral,
            Gemma) or ``"interleaved"`` (GPT-J).
        rope_scaling: the config's RoPE scaling (``rope_type`` and its
            parameters), or ``None``.
        layer_problems: layers that are not plain full attention (sliding,
            hybrid, chunked), which the caches built here do not handle.
    """

    head_dim: int = 128
    n_kv_heads: int = 8
    n_layers: int = 32
    rope_theta: float = 10000.0
    max_seq_len: int = 8192
    key_bits: int = 4
    value_bits: int = 3
    rope_aware: bool = True
    target: str = "balanced"
    model_name: str = ""
    # asym-NF4 key zero-point mode: "auto" resolves to "bias" for the Qwen
    # family when a k_proj bias is supplied to build_cache (LongBench-validated:
    # 43.36 qasper vs 42.35 calibrated on Qwen2.5-7B; zero calibration data,
    # zero stored zero-point metadata), and to "calibrated" otherwise.
    key_zero_point: str = "auto"
    rotary_dim: int | None = None
    rope_layout: str = _rg.HALF
    rope_scaling: dict | None = None
    layer_problems: tuple = field(default_factory=tuple)

    @property
    def rope_geometry(self) -> _rg.RotaryGeometry:
        """The keys' rotary geometry: pair layout, rotary dimension, and the
        frequencies after any RoPE scaling the config describes."""
        geom = _rg.RotaryGeometry(
            float(self.rope_theta),
            None if self.rotary_dim in (None, self.head_dim) else self.rotary_dim,
            self.rope_layout,
        )
        if self.rope_scaling:
            cfg = {
                "head_dim": self.head_dim,
                "rope_theta": self.rope_theta,
                "rope_scaling": self.rope_scaling,
                "rotary_dim": geom.rotary(self.head_dim),
                "rope_interleave": self.rope_layout == _rg.INTERLEAVED,
            }
            geom = _rg.RotaryGeometry.from_config(cfg, self.head_dim)[0]
        return geom

    # ------------------------------------------------------------------ #
    # Factory methods                                                     #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_dict(
        cls,
        config: dict,
        target: str = "balanced",
        **overrides,
    ) -> AutoConfig:
        """Create an AutoConfig from a configuration dictionary.

        Accepts HuggingFace-style config keys (``num_key_value_heads``,
        ``num_hidden_layers``, ``rope_theta``, etc.) and maps them to
        TurboQuant parameters. Multimodal configs are read from their
        ``text_config``; transformers 5's ``rope_parameters`` is read as well
        as ``rope_theta`` / ``rope_scaling``; missing fields are logged, not
        silently defaulted. Shapes the caches cannot hold (multi-head latent
        attention, key and value head sizes that differ) raise
        :class:`~turboquant_pro.rope_geometry.UnsupportedArchitecture`;
        sliding-window and hybrid layers are recorded in ``layer_problems``
        and logged.

        Args:
            config: Model configuration dictionary.
            target: Compression target preset — ``"quality"``,
                ``"balanced"``, ``"compression"``, or ``"extreme"``.
            **overrides: Override any auto-selected parameter.
        """
        if target not in _TARGETS:
            raise ValueError(
                f"Unknown target '{target}'. " f"Choose from: {sorted(_TARGETS)}"
            )
        preset = _TARGETS[target]

        model_type = _rg.as_dict(config).get("model_type", "")
        config = _rg.text_config(config)
        problems = _rg.shape_problems(config)
        if problems:
            raise _rg.UnsupportedArchitecture(
                "AutoConfig cannot describe this model's KV cache: "
                + "; ".join(problems)
            )
        defaulted = []

        def get(key, default):
            value = config.get(key)
            if value is None:
                defaulted.append(f"{key}={default}")
                return default
            return value

        # Extract model parameters, handling various naming conventions
        head_dim = _rg.head_dims(config)[0]
        if head_dim is None:
            head_dim = 128
            defaulted.append("head_dim=128")
        n_kv_heads = config.get("num_key_value_heads") or get("num_attention_heads", 32)
        n_layers = get("num_hidden_layers", 32)
        rope = _rg.rope_parameters(config)
        rope_theta = rope.get("rope_theta")
        if rope_theta is None:
            rope_theta = 10000.0
            defaulted.append("rope_theta=10000.0")
        max_seq_len = get("max_position_embeddings", 8192)
        scaling = {k: v for k, v in rope.items() if k not in ("rope_theta", "type")}
        rope_scaling = scaling if scaling.get("rope_type") != "default" else None
        r = _rg.rotary_dim(config, int(head_dim))
        layer_problems = tuple(_rg.layer_problems(config))
        if defaulted:
            logger.warning(
                "AutoConfig: the config does not give %s; using defaults",
                ", ".join(defaulted),
            )
        if layer_problems:
            logger.warning(
                "AutoConfig: %s. The caches built here keep every token of every "
                "layer as full attention; TurboQuantCache refuses this model",
                "; ".join(layer_problems),
            )

        # Apply target preset, then overrides
        kwargs = dict(
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            n_layers=n_layers,
            rope_theta=rope_theta,
            max_seq_len=max_seq_len,
            key_bits=preset["key_bits"],
            value_bits=preset["value_bits"],
            rope_aware=preset["rope_aware"],
            target=target,
            model_name=config.get("model_type") or model_type,
            rotary_dim=None if r == head_dim else r,
            rope_layout=_rg.rope_layout(config),
            rope_scaling=rope_scaling,
            layer_problems=layer_problems,
        )
        kwargs.update(overrides)

        cfg = cls(**kwargs)
        for note in _rg.RotaryGeometry.from_config(
            {
                "head_dim": cfg.head_dim,
                "rope_theta": cfg.rope_theta,
                "rope_scaling": cfg.rope_scaling,
            }
        )[1]:
            logger.warning("AutoConfig: %s", note)

        logger.info(
            "AutoConfig: %s target=%s key=%d-bit value=%d-bit "
            "rope_aware=%s head_dim=%d n_kv_heads=%d n_layers=%d",
            cfg.model_name or "custom",
            target,
            cfg.key_bits,
            cfg.value_bits,
            cfg.rope_aware,
            cfg.head_dim,
            cfg.n_kv_heads,
            cfg.n_layers,
        )
        return cfg

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        target: str = "balanced",
        **overrides,
    ) -> AutoConfig:
        """Create an AutoConfig from a model name or HuggingFace path.

        Tries, in order:

        1. The built-in model registry (no network required).
        2. ``transformers.AutoConfig.from_pretrained()`` (requires the
           ``transformers`` package and may download from HF Hub).

        Args:
            model_name_or_path: A model name like ``"llama-3-8b"`` or a
                HuggingFace path like ``"meta-llama/Llama-3-8B"``.
            target: Compression target preset.
            **overrides: Override any auto-selected parameter.
        """
        key = model_name_or_path.lower().strip("/")

        # 1. Try built-in registry
        if key in _MODEL_REGISTRY:
            config = _MODEL_REGISTRY[key]
            cfg = cls.from_dict(config, target=target, **overrides)
            cfg.model_name = key
            return cfg

        # 2. Try aliases
        if key in _MODEL_ALIASES:
            config = _MODEL_REGISTRY[_MODEL_ALIASES[key]]
            cfg = cls.from_dict(config, target=target, **overrides)
            cfg.model_name = _MODEL_ALIASES[key]
            return cfg

        # 3. Try HuggingFace transformers
        try:
            from transformers import AutoConfig as HFAutoConfig

            hf_cfg = HFAutoConfig.from_pretrained(model_name_or_path)
            config = hf_cfg.to_dict()
            cfg = cls.from_dict(config, target=target, **overrides)
            cfg.model_name = model_name_or_path
            return cfg
        except ImportError:
            pass
        except _rg.UnsupportedArchitecture:
            raise
        except Exception as e:
            logger.warning(
                "Failed to load HF config for '%s': %s",
                model_name_or_path,
                e,
            )

        raise ValueError(
            f"Could not resolve model '{model_name_or_path}'. "
            f"Known models: {sorted(_MODEL_REGISTRY)}. "
            f"Install 'transformers' for HuggingFace Hub lookup, "
            f"or pass a config dict via AutoConfig.from_dict()."
        )

    # ------------------------------------------------------------------ #
    # Builder methods                                                     #
    # ------------------------------------------------------------------ #

    def build_quantizer(
        self,
        use_gpu: bool = False,
        seed: int | None = None,
    ):
        """Build a configured TurboQuantKV instance.

        Returns:
            TurboQuantKV with asymmetric K/V bits from this config.
        """
        from .core import TurboQuantKV

        return TurboQuantKV(
            head_dim=self.head_dim,
            n_heads=self.n_kv_heads,
            bits=self.value_bits,  # default = value (lower)
            key_bits=self.key_bits,
            value_bits=self.value_bits,
            use_gpu=use_gpu,
            seed=seed,
        )

    # ------------------------------------------------------------------ #
    # Key zero-point resolution                                           #
    # ------------------------------------------------------------------ #

    @property
    def is_qwen_family(self) -> bool:
        """True for Qwen-family models (registry key or HF model_type)."""
        return "qwen" in (self.model_name or "").lower()

    def resolve_key_zero_point(self, has_k_bias: bool) -> str:
        """Resolve ``key_zero_point`` for a concrete build.

        ``"auto"`` becomes ``"bias"`` for the Qwen family when the k_proj bias
        is supplied (the family default: LongBench-qasper 43.36 vs 42.35
        calibrated on Qwen2.5-7B, at zero calibration data and zero stored
        zero-point metadata) and ``"calibrated"`` otherwise. An explicit
        ``"bias"`` without a bias is an error; ``"auto"`` degrades gracefully.
        """
        mode = self.key_zero_point
        if mode == "auto":
            if self.is_qwen_family and has_k_bias:
                return "bias"
            if self.is_qwen_family and not has_k_bias:
                logger.info(
                    "Qwen-family model: pass k_bias="
                    "AutoConfig.extract_k_biases(model)[layer] to build_cache "
                    "to enable the metadata-free 'bias' zero-point "
                    "(falling back to 'calibrated')."
                )
            return "calibrated"
        if mode == "bias" and not has_k_bias:
            raise ValueError(
                'key_zero_point="bias" requires k_bias (per-layer k_proj '
                "bias; see AutoConfig.extract_k_biases)"
            )
        return mode

    @staticmethod
    def extract_k_biases(model) -> list:
        """Per-layer key-projection biases from a loaded HF-style model.

        Duck-typed: walks ``model.model.layers[i].self_attn.k_proj.bias`` and
        returns one float32 numpy array (or ``None`` for bias-free layers)
        per layer. Use with ``build_cache(k_bias=...[layer_idx])``.
        """
        import numpy as np

        out = []
        for lay in model.model.layers:
            b = lay.self_attn.k_proj.bias
            if b is None:
                out.append(None)
                continue
            if hasattr(b, "detach"):  # torch tensor
                b = b.detach().float().cpu().numpy()
            out.append(np.asarray(b, dtype=np.float32))
        return out

    def build_cache(
        self,
        hot_window: int = 512,
        use_gpu: bool = False,
        seed: int | None = None,
        robust: bool = True,
        outlier_frac: float = 0.02,
        k_bias=None,
    ):
        """Build a configured TurboQuantKVCache instance.

        By default this returns the **architecture-robust** cache: asymmetric
        (zero-point) NF4 keys + dense-sparse fp16 outliers. This is the
        recommended calibration-free default for unknown / high-GQA models --
        plain symmetric NF4 silently collapses on high-GQA models (e.g.
        Qwen2.5, qasper 43.8 -> 4.7), whereas asym-NF4 recovers it to ~fp16 at
        no extra bit cost (see ``benchmarks/kvquant_matrix/``). Pass
        ``robust=False`` to fall back to the bare uniform/value-bit codebook.

        For the Qwen family, supplying this layer's ``k_bias`` (see
        ``extract_k_biases``) upgrades the zero-point to the metadata-free
        ``"bias"`` mode by default (``key_zero_point="auto"``).

        Args:
            k_bias: this layer's k_proj bias, shape ``(n_kv_heads * head_dim,)``
                or ``(n_kv_heads, head_dim)``; enables the "bias" zero-point.

        Returns:
            TurboQuantKVCache with asymmetric K/V bits.
        """
        from .core import TurboQuantKVCache

        zp = self.resolve_key_zero_point(k_bias is not None) if robust else "calibrated"
        return TurboQuantKVCache(
            head_dim=self.head_dim,
            n_heads=self.n_kv_heads,
            bits=self.value_bits,
            key_bits=self.key_bits,
            value_bits=self.value_bits,
            hot_window=hot_window,
            use_gpu=use_gpu,
            seed=seed,
            key_nf4_asym=robust,
            key_outlier_frac=outlier_frac if robust else 0.0,
            key_zero_point=zp,
            key_rope_theta=self.rope_theta if zp != "calibrated" else None,
            key_k_bias=k_bias if zp == "bias" else None,
            key_rope=self.rope_geometry if zp != "calibrated" else None,
        )

    def build_rope_quantizer(
        self,
        use_gpu: bool = False,
        seed: int | None = None,
    ):
        """Build a RoPE-aware quantizer if RoPE boosting is enabled.

        Falls back to a standard TurboQuantKV if ``rope_aware=False``.

        Returns:
            RoPEAwareQuantizer or TurboQuantKV.
        """
        if not self.rope_aware:
            return self.build_quantizer(use_gpu=use_gpu, seed=seed)

        from .rope import RoPEAwareQuantizer

        return RoPEAwareQuantizer(
            head_dim=self.head_dim,
            n_heads=self.n_kv_heads,
            default_bits=self.value_bits,
            boost_bits=self.key_bits,
            rope_base=self.rope_theta,
            max_seq_len=self.max_seq_len,
            use_gpu=use_gpu,
            seed=seed,
            layout=self.rope_layout,
            rotary_dim=self.rotary_dim,
            inv_freq=self.rope_geometry.inv_freq,
        )

    def build_manager(
        self,
        hot_window: int = 512,
        use_gpu: bool = False,
    ):
        """Build a configured TurboQuantKVManager for all layers.

        Returns:
            TurboQuantKVManager with asymmetric K/V bits.
        """
        from .vllm_plugin import TurboQuantKVManager

        return TurboQuantKVManager(
            n_layers=self.n_layers,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            bits=self.value_bits,
            key_bits=self.key_bits,
            value_bits=self.value_bits,
            hot_window=hot_window,
            use_gpu=use_gpu,
        )

    # ------------------------------------------------------------------ #
    # Hardware-aware tuning                                                #
    # ------------------------------------------------------------------ #

    def hardware_profile(self, device_id: int = 0):
        """Detect GPU and return a HardwareProfile with recommendations.

        If the hardware profile recommends different bit-widths than
        the current config (e.g., Blackwell recommends K4/V4), the
        returned profile contains the hardware-optimal values.

        Returns:
            HardwareProfile from :mod:`turboquant_pro.hardware`.
        """
        from .hardware import get_hardware_profile

        return get_hardware_profile(device_id=device_id)

    def with_hardware_tuning(self, device_id: int = 0) -> AutoConfig:
        """Return a new AutoConfig with hardware-optimized parameters.

        Adjusts ``key_bits`` and ``value_bits`` based on the detected
        GPU architecture.  For example, Blackwell's native NVFP4
        makes 4-bit nearly free, so the profile upgrades to K4/V4.

        Returns:
            New AutoConfig instance (does not mutate ``self``).
        """
        from .hardware import get_hardware_profile

        profile = get_hardware_profile(device_id=device_id)

        return AutoConfig(
            head_dim=self.head_dim,
            n_kv_heads=self.n_kv_heads,
            n_layers=self.n_layers,
            rope_theta=self.rope_theta,
            max_seq_len=self.max_seq_len,
            key_bits=profile.recommended_key_bits,
            value_bits=profile.recommended_value_bits,
            rope_aware=self.rope_aware,
            target=self.target,
            model_name=self.model_name,
        )

    # ------------------------------------------------------------------ #
    # Memory estimation                                                    #
    # ------------------------------------------------------------------ #

    def estimate_memory(
        self,
        seq_len: int | None = None,
        original_dtype: str = "float16",
        hot_window: int = 512,
        robust: bool = True,
        outlier_frac: float = 0.02,
        has_k_bias: bool = False,
    ) -> dict[str, float]:
        """Estimate KV cache memory for the cache :meth:`build_cache` builds
        with the same arguments: per-channel keys in blocks of half the hot
        window, each with its fp32 scale and mean per channel (the scale
        alone with the ``"bias"`` zero-point), ``outlier_frac`` of key
        entries kept exactly (robust mode), PolarQuant values, and the hot
        window in fp16.

        Args:
            seq_len: Context length.  Defaults to ``max_seq_len``.
            original_dtype: Original storage dtype.
            hot_window, robust, outlier_frac: as in :meth:`build_cache`.
            has_k_bias: whether ``build_cache`` gets the layer's k_proj bias.

        Returns:
            Dict with ``original_gb``, ``compressed_gb``, ``ratio``,
            ``saved_gb``.
        """
        from .core import TurboQuantKV

        if seq_len is None:
            seq_len = self.max_seq_len

        zp = self.resolve_key_zero_point(has_k_bias) if robust else "calibrated"
        # The cache's flush policy: past hot_window tokens it compresses the
        # oldest (hot_window + 1) // 2 as one block, so the hot window cycles.
        w = max(int(hot_window), 0)
        block = max((w + 1) // 2, 1)
        hot = seq_len if seq_len <= w else (w + 1 - block) + (seq_len - w - 1) % block
        return TurboQuantKV.estimate_memory(
            n_layers=self.n_layers,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            seq_len=seq_len,
            key_bits=self.key_bits,
            value_bits=self.value_bits,
            bit_packed=True,
            original_dtype=original_dtype,
            key_block_tokens=block,
            key_outlier_frac=outlier_frac if robust else 0.0,
            key_meta_bytes=4 if zp == "bias" else 8,
            hot_tokens=hot,
        )

    # ------------------------------------------------------------------ #
    # Display                                                              #
    # ------------------------------------------------------------------ #

    def summary(self) -> dict:
        """Return a human-readable summary of the configuration."""
        preset = _TARGETS.get(self.target, {})
        mem = self.estimate_memory()
        return {
            "model": self.model_name or "custom",
            "target": self.target,
            "target_description": preset.get("description", ""),
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
            "n_layers": self.n_layers,
            "max_seq_len": self.max_seq_len,
            "key_bits": self.key_bits,
            "value_bits": self.value_bits,
            "rope_aware": self.rope_aware,
            "rope_theta": self.rope_theta,
            "rope_layout": self.rope_layout,
            "rotary_dim": self.rotary_dim or self.head_dim,
            "rope_scaling": self.rope_scaling,
            "layer_problems": list(self.layer_problems),
            "estimated_kv_cache_gb": mem["compressed_gb"],
            "compression_ratio": mem["ratio"],
            "saved_gb": mem["saved_gb"],
        }

    def __repr__(self) -> str:
        name = self.model_name or "custom"
        return (
            f"AutoConfig({name}, target={self.target!r}, "
            f"K{self.key_bits}/V{self.value_bits}, "
            f"rope_aware={self.rope_aware}, "
            f"head_dim={self.head_dim}, "
            f"n_kv_heads={self.n_kv_heads}, "
            f"n_layers={self.n_layers})"
        )


# ------------------------------------------------------------------ #
# Convenience functions                                                #
# ------------------------------------------------------------------ #


def list_models() -> list[str]:
    """Return the names of all known models in the built-in registry."""
    return sorted(_MODEL_REGISTRY)


def list_targets() -> dict[str, str]:
    """Return available target presets with descriptions."""
    return {k: v["description"] for k, v in _TARGETS.items()}
