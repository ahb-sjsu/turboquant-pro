# TurboQuant Pro: HuggingFace `transformers` drop-in KV cache.
# Copyright (c) 2026 Andrew H. Bond. MIT License.
"""One-line HuggingFace drop-in for TurboQuant asym-NF4 KV-cache compression.

Use TurboQuant's calibration-free, architecture-robust KV compression inside any
``model.generate(...)`` call with a single line::

    from turboquant_pro import TurboQuantCache
    out = model.generate(**inputs, past_key_values=TurboQuantCache(hot_window=512))

or, even shorter, patch the model so *every* ``generate`` uses it::

    from turboquant_pro import enable_turboquant_cache
    enable_turboquant_cache(model, hot_window=512)
    out = model.generate(**inputs)   # now compressed transparently

Design (tiered hot/cold, calibration-free)
-------------------------------------------
Each transformer layer keeps the most-recent ``hot_window`` tokens uncompressed in
the model's native dtype (a rolling fp16/fp32 buffer) so recent-token attention is
lossless. Older "cold" tokens are spilled into a compressed store using the shipped
quantizers (we do **not** reinvent them):

* **keys**  -> :class:`turboquant_pro.per_channel_kv.PerChannelKV` with asymmetric
  (zero-point) NF4 + ``outlier_frac`` dense-sparse fp16 outliers, the key codebook
  of :meth:`TurboQuantKVCache.robust`. The codebook tied NF4 on Llama/Mistral and
  recovered the Qwen2.5 collapse in a different setup (32-token groups, sink
  tokens, 128-token hot window, prefill quantized once). This cache with its
  defaults was then measured on LongBench qasper, 200 questions, under bars
  registered before the run (issue #365, ``benchmarks/kv365/RESULTS.md``):
  42.42 against 43.82 for fp16 on Qwen2.5-7B (difference -1.39, SE 0.91) and
  46.29 against 45.49 on Llama-3.1-8B (+0.80, SE 1.05). Neither difference is
  detectable at two standard errors; a loss under about 2.5 F1 points would
  not have shown. Generated tokens stayed in the hot window in that run.
* **values** -> :class:`turboquant_pro.core.TurboQuantKV` (PolarQuant: random
  rotation + per-vector norm + Lloyd-Max), bit-packed, per-token.

On every ``update`` the layer returns the **full** per-layer K/V (cold dequantized,
concatenated with the hot fp16 window along the sequence axis) so the attention op
sees an ordinary dense tensor and nothing downstream needs to change.

This targets the v5 ``transformers`` Cache contract: a :class:`Cache` is a thin
container delegating to one ``CacheLayerMixin`` per layer; the layer implements
``lazy_initialization``, ``update``, ``get_seq_length``, ``get_mask_sizes`` and
``get_max_cache_shape`` (plus ``crop`` / ``reset`` / ``reorder_cache`` and the batch
helpers used by generation).
"""

from __future__ import annotations

from functools import partial

import numpy as np

# Optional transformers import -- keep the package importable without transformers,
# matching the repo's optional-import pattern (see vllm_plugin.py / faiss_index.py).
try:
    import torch
    from transformers.cache_utils import Cache, CacheLayerMixin

    _HAS_TRANSFORMERS = True
except Exception:  # pragma: no cover - exercised only when deps are absent
    torch = None  # type: ignore[assignment]
    _HAS_TRANSFORMERS = False

    # Minimal stand-ins so the rest of the module can still be imported / introspected
    # without transformers installed. The real classes are required to actually use it.
    class Cache:  # type: ignore[no-redef]
        pass

    class CacheLayerMixin:  # type: ignore[no-redef]
        pass


from .core import TurboQuantKV
from .per_channel_kv import PerChannelKV

__all__ = ["TurboQuantCache", "TurboQuantLayer", "enable_turboquant_cache"]


class _Rows(list):
    """One spilled block: a compressed chunk per batch row.

    Rows are compressed separately so that beam search and batch selection only
    permute chunks. Decoding the whole cache and compressing it again on every
    reorder or crop re-quantized already-quantized values, and the error grew
    with each call (issue #358)."""

    def nbytes(self) -> int:
        return sum(c.nbytes() for c in self)


def _row_indices(idx, batch: int) -> list[int]:
    """Batch indices as Python ints from a tensor, array, list or boolean mask."""
    if hasattr(idx, "detach"):
        idx = idx.detach().cpu().numpy()
    a = np.asarray(idx)
    if a.dtype == bool:
        if a.shape != (batch,):
            raise ValueError(f"boolean batch mask must have shape ({batch},)")
        a = np.nonzero(a)[0]
    return [int(i) for i in a.reshape(-1)]


class TurboQuantLayer(CacheLayerMixin):
    """One layer's tiered hot/cold TurboQuant cache.

    Keeps the most recent ``hot_window`` tokens uncompressed (native dtype) and
    compresses spilled older tokens with asym-NF4 per-channel keys + PolarQuant
    per-token values. Implements the v5 ``CacheLayerMixin`` contract.

    Spilling happens in blocks: tokens past ``hot_window`` accumulate until there
    are ``spill_block`` of them, then all of them are compressed as one block, so
    the hot store holds between ``hot_window`` and ``hot_window + spill_block - 1``
    tokens. Compressing a token at a time is worse than not compressing: the key
    codec's per-channel statistics and its 2% fp16 outliers (at least one per
    channel) are per block, so a 1-token block stores every element as an outlier
    and takes about 7x the fp16 bytes; a 64-token block takes about a third of them.
    The default, ``max(hot_window // 2, 64)``, mirrors the numpy cache's half-window
    flush and never compresses fewer than 64 tokens at once.
    """

    is_compileable = False
    is_sliding = False

    def __init__(
        self,
        hot_window: int = 512,
        key_bits: int = 4,
        value_bits: int = 4,
        outlier_frac: float = 0.02,
        seed: int = 0,
        spill_block: int | None = None,
    ) -> None:
        super().__init__()
        if hot_window < 1:
            raise ValueError("hot_window must be >= 1")
        self.hot_window = int(hot_window)
        self.spill_block = (
            max(self.hot_window // 2, 64) if spill_block is None else int(spill_block)
        )
        if self.spill_block < 1:
            raise ValueError("spill_block must be >= 1")
        self.key_bits = int(key_bits)
        self.value_bits = int(value_bits)
        self.outlier_frac = float(outlier_frac)
        self.seed = int(seed)

        # Set in lazy_initialization (once shapes/device/dtype are known).
        self.head_dim: int | None = None
        self.n_kv_heads: int | None = None
        self._kq: PerChannelKV | None = None  # key quantizer (per-channel asym-NF4)
        self._vq: TurboQuantKV | None = None  # value quantizer (PolarQuant)

        # Hot window: dense tensors [B, H, hot_len, D] in native dtype.
        self._hot_keys = None
        self._hot_values = None
        # Cold store: parallel lists of compressed chunks + their token lengths.
        self._cold_keys: list = []
        self._cold_values: list = []
        self._cold_lengths: list[int] = []
        self._seq_len: int = 0

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #
    def lazy_initialization(self, key_states, value_states) -> None:
        """Record device/dtype/shape and build the quantizers (calibration-free)."""
        self.dtype, self.device = key_states.dtype, key_states.device
        b, h, _s, d = key_states.shape
        self.n_kv_heads, self.head_dim = int(h), int(d)

        # Keys: per-channel asymmetric NF4 + dense-sparse outliers (the robust recipe).
        self._kq = PerChannelKV(
            head_dim=self.head_dim,
            n_heads=self.n_kv_heads,
            bits=self.key_bits,
            nf4_asym=True,
            outlier_frac=self.outlier_frac,
        )
        # Values: PolarQuant (random rotation + per-vector norm + Lloyd-Max), packed.
        self._vq = TurboQuantKV(
            head_dim=self.head_dim,
            n_heads=self.n_kv_heads,
            bits=self.value_bits,
            value_bits=self.value_bits,
            use_gpu=False,
            seed=self.seed,
        )

        empty = key_states.new_zeros((b, h, 0, d))
        self._hot_keys = empty
        self._hot_values = empty.clone()
        self._cold_keys = []
        self._cold_values = []
        self._cold_lengths = []
        self._seq_len = 0
        self.is_initialized = True

    # ------------------------------------------------------------------ #
    # numpy <-> torch bridges                                             #
    # ------------------------------------------------------------------ #
    def _to_numpy(self, t):
        return t.detach().to("cpu", torch.float32).numpy()

    def _to_torch(self, arr: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(
            device=self.device, dtype=self.dtype
        )

    # ------------------------------------------------------------------ #
    # Core update                                                         #
    # ------------------------------------------------------------------ #
    def update(self, key_states, value_states, *args, **kwargs):
        """Append new K/V, spill over-capacity tokens, return the full K/V."""
        if key_states.shape[:-1] != value_states.shape[:-1] or (
            key_states.shape[-1] != value_states.shape[-1]
        ):
            from .rope_geometry import UnsupportedArchitecture

            raise UnsupportedArchitecture(
                f"TurboQuantCache needs keys and values of one shape; got keys "
                f"{tuple(key_states.shape)} and values {tuple(value_states.shape)} "
                "(multi-head latent attention, as in DeepSeek, is not supported)"
            )
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        self._ingest(key_states, value_states)
        return self._full()

    def _ingest(self, key_states, value_states) -> None:
        """Append to the hot window; once ``spill_block`` tokens are past it, compress
        all of them (the oldest) as one block."""
        self._hot_keys = torch.cat([self._hot_keys, key_states], dim=-2)
        self._hot_values = torch.cat([self._hot_values, value_states], dim=-2)
        self._seq_len += int(key_states.shape[-2])

        overflow = self._hot_keys.shape[-2] - self.hot_window
        if overflow >= self.spill_block:
            spill_k = self._to_numpy(self._hot_keys[:, :, :overflow, :])
            spill_v = self._to_numpy(self._hot_values[:, :, :overflow, :])
            # Keys -> per-channel asym-NF4 (+outliers); values -> PolarQuant.
            # Packed, one chunk per batch row (see _Rows).
            self._cold_keys.append(
                _Rows(
                    self._kq.compress(spill_k[b : b + 1], packed=True)
                    for b in range(spill_k.shape[0])
                )
            )
            self._cold_values.append(
                _Rows(
                    self._vq.compress(spill_v[b : b + 1], packed=True, kind="value")
                    for b in range(spill_v.shape[0])
                )
            )
            self._cold_lengths.append(int(overflow))
            self._hot_keys = self._hot_keys[:, :, overflow:, :].contiguous()
            self._hot_values = self._hot_values[:, :, overflow:, :].contiguous()

    def _full(self):
        """Return (keys, values) over the whole cache: cold dequantized + hot."""
        if not self._cold_keys:
            return self._hot_keys, self._hot_values

        key_parts = [self._decode(self._kq, rows) for rows in self._cold_keys]
        val_parts = [self._decode(self._vq, rows) for rows in self._cold_values]
        key_parts.append(self._hot_keys)
        val_parts.append(self._hot_values)
        return torch.cat(key_parts, dim=-2), torch.cat(val_parts, dim=-2)

    def _decode(self, codec, rows: _Rows):
        """One spilled block, dequantized, as a [B, H, len, D] tensor."""
        return self._to_torch(np.concatenate([codec.decompress(c) for c in rows], 0))

    # ------------------------------------------------------------------ #
    # Contract: sizes / masks                                            #
    # ------------------------------------------------------------------ #
    def get_seq_length(self) -> int:
        if not self.is_initialized:
            return 0
        return self._seq_len

    def get_mask_sizes(self, cache_position) -> tuple[int, int]:
        """(kv_length, kv_offset) for mask construction (called pre-update).

        ``cache_position`` is the 1-D position tensor of the incoming query tokens
        (the ``CacheLayerMixin`` contract, transformers >= 4.56); its length is the
        query length. A plain int is also accepted and used as the query length
        directly. Both sizes are returned as Python ints: ``masking_utils`` feeds
        ``kv_length`` to ``torch.arange``, which rejects a 0-d tensor.
        """
        if isinstance(cache_position, (int, np.integer)):
            query_length = int(cache_position)
        else:
            query_length = int(cache_position.shape[0])
        return int(self.get_seq_length()) + query_length, 0

    def get_max_cache_shape(self) -> int:
        """Dynamic cache: no fixed maximum length."""
        return -1

    # ------------------------------------------------------------------ #
    # Contract: mutation (generation utilities)                          #
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Reset to empty while preserving the layer object and quantizers."""
        if not self.is_initialized:
            return
        self._hot_keys = self._hot_keys[:, :, :0, :].contiguous()
        self._hot_values = self._hot_values[:, :, :0, :].contiguous()
        self._cold_keys = []
        self._cold_values = []
        self._cold_lengths = []
        self._seq_len = 0

    def crop(self, max_length: int) -> None:
        """Crop to ``max_length`` tokens (negative => drop that many from the end).

        Spilled blocks before the cut are kept as they are; a block the cut
        falls inside is dequantized once and its kept tokens go back to the
        hot window. A cut inside the hot window (the usual case, a rejected
        speculative draft) only slices it.
        """
        if not self.is_initialized:
            return
        seq_len = self.get_seq_length()
        if max_length < 0:
            max_length = seq_len - abs(max_length)
        max_length = max(int(max_length), 0)
        if seq_len <= max_length:
            return
        cold_total = sum(self._cold_lengths)
        if max_length >= cold_total:
            keep = max_length - cold_total
            self._hot_keys = self._hot_keys[:, :, :keep, :].contiguous()
            self._hot_values = self._hot_values[:, :, :keep, :].contiguous()
            self._seq_len = max_length
            return
        pos = 0
        for i, n in enumerate(self._cold_lengths):
            if pos + n > max_length:
                keep = max_length - pos
                k = self._decode(self._kq, self._cold_keys[i])[:, :, :keep, :]
                v = self._decode(self._vq, self._cold_values[i])[:, :, :keep, :]
                del self._cold_keys[i:], self._cold_values[i:], self._cold_lengths[i:]
                self._hot_keys = k.contiguous()
                self._hot_values = v.contiguous()
                break
            pos += n
        self._seq_len = max_length

    def _select_rows(self, rows: list[int]) -> None:
        """Keep batch rows ``rows`` (in that order, repeats allowed) everywhere."""
        idx = torch.as_tensor(rows, dtype=torch.long, device=self._hot_keys.device)
        self._hot_keys = self._hot_keys.index_select(0, idx).contiguous()
        self._hot_values = self._hot_values.index_select(0, idx).contiguous()
        self._cold_keys = [_Rows(blk[r] for r in rows) for blk in self._cold_keys]
        self._cold_values = [_Rows(blk[r] for r in rows) for blk in self._cold_values]

    def reorder_cache(self, beam_idx) -> None:
        """Reorder the batch dim for beam search (no re-quantization)."""
        if not self.is_initialized or self.get_seq_length() == 0:
            return
        self._select_rows(_row_indices(beam_idx, self._hot_keys.shape[0]))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if not self.is_initialized or self.get_seq_length() == 0:
            return
        b = self._hot_keys.shape[0]
        self._select_rows([i for i in range(b) for _ in range(int(repeats))])

    def batch_select_indices(self, indices) -> None:
        if not self.is_initialized or self.get_seq_length() == 0:
            return
        self._select_rows(_row_indices(indices, self._hot_keys.shape[0]))

    # Offloading is a no-op here (compressed cold store already lives on CPU/numpy).
    def offload(self) -> None:  # pragma: no cover - GPU/offload path
        pass

    def prefetch(self) -> None:  # pragma: no cover - GPU/offload path
        pass


class TurboQuantCache(Cache):
    """Drop-in ``transformers`` Cache with TurboQuant asym-NF4 KV compression.

    Pass it straight to ``generate``::

        model.generate(**inputs, past_key_values=TurboQuantCache(hot_window=512))

    Args:
        hot_window: recent tokens kept uncompressed per layer (default 512).
        key_bits: key quantization width (asym-NF4 requires 4; default 4).
        value_bits: value (PolarQuant) quantization width (default 4).
        outlier_frac: per-channel fraction of key entries kept in fp16 (default 0.02).
        seed: rotation seed for the value quantizer (determinism).
        spill_block: tokens compressed together once they are past the hot window
            (default ``max(hot_window // 2, 64)``; see :class:`TurboQuantLayer`).
        config: the model's config (an HF ``PretrainedConfig`` or a dict). When
            given, models this cache cannot serve are refused here, by name:
            multi-head latent attention, key and value head sizes that differ,
            and sliding-window, hybrid or chunked layers (every layer here keeps
            every token as full attention).
            :func:`enable_turboquant_cache` passes ``model.config``.
    """

    def __init__(
        self,
        hot_window: int = 512,
        key_bits: int = 4,
        value_bits: int = 4,
        outlier_frac: float = 0.02,
        seed: int = 0,
        spill_block: int | None = None,
        config=None,
    ) -> None:
        if not _HAS_TRANSFORMERS:  # pragma: no cover - dependency guard
            raise ImportError(
                "TurboQuantCache requires `transformers` (>= 4.56) and `torch`. "
                "Install them to use the HuggingFace drop-in cache."
            )
        if config is not None:
            from .rope_geometry import require_kv_cache_support

            require_kv_cache_support(config, "TurboQuantCache")
        self.hot_window = int(hot_window)
        self.key_bits = int(key_bits)
        self.value_bits = int(value_bits)
        self.outlier_frac = float(outlier_frac)
        self.seed = int(seed)
        self.spill_block = spill_block
        # Lazily replicate one TurboQuantLayer per model layer as `update` is called.
        layer_factory = partial(
            TurboQuantLayer,
            hot_window=self.hot_window,
            key_bits=self.key_bits,
            value_bits=self.value_bits,
            outlier_frac=self.outlier_frac,
            seed=self.seed,
            spill_block=self.spill_block,
        )
        super().__init__(layer_class_to_replicate=layer_factory)


def enable_turboquant_cache(model, **kwargs):
    """Make ``model.generate`` use a :class:`TurboQuantCache` by default.

    Wraps ``model.generate`` so that calls without an explicit ``past_key_values``
    transparently get a fresh ``TurboQuantCache(**kwargs)``. Returns the model.
    A model the cache cannot serve (see ``TurboQuantCache``'s ``config``) is
    refused here, before ``generate`` is touched.

    Example::

        enable_turboquant_cache(model, hot_window=512)
        out = model.generate(**inputs)            # compressed
        model.generate(**inputs, past_key_values=other)  # respects explicit cache
    """
    if not _HAS_TRANSFORMERS:  # pragma: no cover - dependency guard
        raise ImportError(
            "enable_turboquant_cache requires `transformers` and `torch`."
        )

    config = getattr(model, "config", None)
    if config is not None:
        from .rope_geometry import require_kv_cache_support

        require_kv_cache_support(config, "TurboQuantCache")

    if getattr(model, "_turboquant_generate_patched", False):
        model._turboquant_cache_kwargs = dict(kwargs)
        return model

    original_generate = model.generate
    model._turboquant_cache_kwargs = dict(kwargs)

    def generate(*args, **gen_kwargs):
        use_cache = gen_kwargs.get("use_cache", True)
        if use_cache and gen_kwargs.get("past_key_values") is None:
            gen_kwargs["past_key_values"] = TurboQuantCache(
                **model._turboquant_cache_kwargs
            )
        return original_generate(*args, **gen_kwargs)

    model.generate = generate
    model._turboquant_generate_patched = True
    return model
