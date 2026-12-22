# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""A model's attention geometry, read once from its config.

Rotary position embeddings rotate pairs of key channels, each pair at its own
frequency. Which channels form a pair depends on the implementation:

- ``"half"`` (rotate-half, the GPT-NeoX convention that Hugging Face and vLLM
  use for Llama, Qwen, Mistral, Gemma and Phi): channel ``j`` pairs with
  ``j + r/2``, both at frequency index ``j``, where ``r`` is the rotary
  dimension.
- ``"interleaved"`` (the GPT-J convention): channels ``2i`` and ``2i + 1``
  pair at frequency index ``i``.

Frequency index ``i`` turns at ``theta ** (-2i / r)`` radians per position:
small ``i`` turns fast, large ``i`` slowly. Some models rotate only the first
``r < head_dim`` channels (Phi-2's ``partial_rotary_factor`` is 0.4); the rest
never turn, so their wavelength is infinite here.

Configs keep these fields in different places across model families and
transformers versions: multimodal wrappers nest the decoder's fields under
``text_config``; transformers 5 moves ``rope_theta`` and ``rope_scaling`` into
``rope_parameters``. Every module that needs the geometry reads it here, so
they cannot disagree (issue #362), and the attention shapes the KV caches
cannot represent are refused by name instead of crashing or being guessed
(issue #359).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

HALF = "half"
INTERLEAVED = "interleaved"
LAYOUTS = (HALF, INTERLEAVED)

# Model types whose Hugging Face implementation rotates interleaved pairs
# (``rotate_every_two``). DeepSeek-style configs say so with ``rope_interleave``.
_INTERLEAVED_MODEL_TYPES = frozenset({"gptj", "codegen"})
_NESTED_TEXT_KEYS = ("text_config", "language_config", "llm_config")


class UnsupportedArchitecture(ValueError):
    """The model's attention has a shape this code cannot represent."""


# ------------------------------------------------------------------ #
# Reading a config                                                    #
# ------------------------------------------------------------------ #


def as_dict(config) -> dict:
    """A config as a plain dict: a mapping, an HF ``PretrainedConfig`` (via
    ``to_dict``), or any object with attributes."""
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    # any other object: its public data attributes, class-level ones included
    out = {}
    for name in dir(config):
        if not name.startswith("_"):
            value = getattr(config, name, None)
            if not callable(value):
                out[name] = value
    return out


def text_config(config) -> dict:
    """The decoder's own fields. Multimodal wrappers (Gemma 3, Llama 4,
    Mistral 3, Qwen-VL) nest them under ``text_config`` or a similar key, and
    their top level has none of them."""
    cfg = as_dict(config)
    for key in _NESTED_TEXT_KEYS:
        sub = as_dict(cfg.get(key))
        if sub:
            return sub
    return cfg


def rope_parameters(config) -> dict:
    """RoPE theta and scaling as one dict with ``rope_type`` always set.

    Reads transformers 5's ``rope_parameters`` and the 4.x pair
    ``rope_theta`` / ``rope_scaling`` (``rope_parameters`` wins where both
    exist). A per-layer-type set (``{"full_attention": {...}, ...}``) gives
    the full-attention entry.
    """
    cfg = text_config(config)
    out: dict = {}
    rp = cfg.get("rope_parameters")
    if isinstance(rp, Mapping) and rp:
        if all(isinstance(v, Mapping) for v in rp.values()):
            rp = rp.get("full_attention") or next(iter(rp.values()))
        out.update(rp)
    scaling = cfg.get("rope_scaling")
    if isinstance(scaling, Mapping):
        for k, v in scaling.items():
            out.setdefault(k, v)
    if cfg.get("rope_theta") is not None:
        out.setdefault("rope_theta", cfg["rope_theta"])
    if "rope_type" not in out and "type" in out:  # transformers < 4.45 spelling
        out["rope_type"] = out["type"]
    out.setdefault("rope_type", "default")
    return out


def head_dims(config) -> tuple[int | None, int | None]:
    """``(key head_dim, value head_dim)`` from the config; ``None`` where the
    config does not say. MLA configs give ``qk_nope + qk_rope`` and
    ``v_head_dim``."""
    cfg = text_config(config)
    k = cfg.get("head_dim")
    if cfg.get("qk_nope_head_dim") is not None or cfg.get("qk_rope_head_dim"):
        k = int(cfg.get("qk_nope_head_dim") or 0) + int(
            cfg.get("qk_rope_head_dim") or 0
        )
    if k is None:
        hidden, heads = cfg.get("hidden_size"), cfg.get("num_attention_heads")
        if hidden and heads:
            k = int(hidden) // int(heads)
    v = cfg.get("v_head_dim", k)
    return (None if k is None else int(k)), (None if v is None else int(v))


def rotary_dim(config, head_dim: int) -> int:
    """How many leading channels of each head rotate (the rest never do)."""
    cfg = text_config(config)
    if cfg.get("rotary_dim"):  # GPT-J, CodeGen
        r = int(cfg["rotary_dim"])
    else:
        frac = cfg.get("partial_rotary_factor")
        if frac is None:
            frac = rope_parameters(cfg).get("partial_rotary_factor")
        if frac is None:
            frac = cfg.get("rotary_pct")  # GPT-NeoX
        r = head_dim if frac is None else int(head_dim * float(frac))
    if r <= 0 or r > head_dim or r % 2:
        raise UnsupportedArchitecture(
            f"rotary dimension {r} for head_dim {head_dim}: it must be even and "
            "between 2 and head_dim"
        )
    return r


def rope_layout(config) -> str:
    """``"interleaved"`` for GPT-J-style rotation, else ``"half"``."""
    cfg = text_config(config)
    if cfg.get("rope_interleave"):
        return INTERLEAVED
    if cfg.get("model_type") in _INTERLEAVED_MODEL_TYPES:
        return INTERLEAVED
    return HALF


# ------------------------------------------------------------------ #
# What the KV caches can represent                                    #
# ------------------------------------------------------------------ #


def shape_problems(config) -> list[str]:
    """Attention shapes no KV cache here can hold: an empty list when none."""
    cfg = text_config(config)
    out = []
    if cfg.get("kv_lora_rank"):
        out.append(
            "multi-head latent attention (kv_lora_rank is set, as in DeepSeek "
            "V2/V3): keys and values are a shared low-rank latent, not per-head "
            "vectors"
        )
    k, v = head_dims(cfg)
    if k is not None and v is not None and k != v:
        out.append(f"key head_dim {k} differs from value head_dim {v}")
    if k is None and not cfg.get("num_attention_heads"):
        out.append("the config names no attention heads (not an attention model?)")
    return out


def layer_problems(config) -> list[str]:
    """Layers that are not plain full attention: sliding-window, hybrid or
    chunked. The caches here keep every token of every layer, which these
    layers do not expect."""
    cfg = text_config(config)
    out = []
    types = cfg.get("layer_types")
    if types:
        other = sorted(set(types) - {"full_attention"})
        if other:
            out.append(f"layer types {other} besides full attention")
    else:
        window = cfg.get("sliding_window")
        if window and cfg.get("use_sliding_window", True) is not False:
            max_pos = cfg.get("max_position_embeddings")
            if max_pos is None or int(window) < int(max_pos):
                out.append(f"sliding-window attention (window {window})")
    if cfg.get("attention_chunk_size"):
        out.append(f"chunked attention (chunk {cfg['attention_chunk_size']})")
    return out


def require_kv_cache_support(config, what: str = "this KV cache") -> None:
    """Raise :class:`UnsupportedArchitecture` naming every reason ``what``
    cannot serve the model; return when it can."""
    reasons = shape_problems(config) + layer_problems(config)
    if reasons:
        raise UnsupportedArchitecture(
            f"{what} does not support this model: " + "; ".join(reasons)
        )


# ------------------------------------------------------------------ #
# Rotary geometry                                                     #
# ------------------------------------------------------------------ #


def _llama3_inv_freq(inv: np.ndarray, p: Mapping) -> np.ndarray:
    """Llama 3.1's frequency-dependent scaling (as in transformers'
    ``_compute_llama3_parameters``)."""
    factor = float(p["factor"])
    low = float(p.get("low_freq_factor", 1.0))
    high = float(p.get("high_freq_factor", 4.0))
    old = float(p["original_max_position_embeddings"])
    wavelen = 2 * math.pi / inv
    out = np.where(wavelen > old / low, inv / factor, inv)
    smooth = (old / wavelen - low) / (high - low)
    smoothed = (1 - smooth) * out / factor + smooth * out
    medium = (wavelen >= old / high) & (wavelen <= old / low)
    return np.where(medium, smoothed, out)


@dataclass(frozen=True)
class RotaryGeometry:
    """Which key channels rotate, in which pairs, at which frequencies.

    Args:
        theta: RoPE base.
        rotary_dim: channels that rotate; ``None`` means all of them.
        layout: ``"half"`` (Hugging Face / vLLM default) or ``"interleaved"``.
        inv_freq: per-frequency-index angular speed, when it is not
            ``theta ** (-2i / r)`` (RoPE scaling); ``rotary_dim / 2`` values.
    """

    theta: float = 10000.0
    rotary_dim: int | None = None
    layout: str = HALF
    inv_freq: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {self.layout!r}")
        if not (math.isfinite(self.theta) and self.theta > 1.0):
            raise ValueError(f"theta must be finite and > 1, got {self.theta}")
        if self.rotary_dim is not None and (
            self.rotary_dim <= 0 or self.rotary_dim % 2
        ):
            raise ValueError(f"rotary_dim must be even and positive: {self.rotary_dim}")
        if self.inv_freq is not None:
            object.__setattr__(self, "inv_freq", tuple(float(f) for f in self.inv_freq))

    @classmethod
    def from_config(cls, config, head_dim: int | None = None):
        """``(geometry, notes)`` from an HF config (dict or object). ``notes``
        say what could not be modelled; callers should log them."""
        cfg = text_config(config)
        if head_dim is None:
            head_dim = head_dims(cfg)[0]
            if head_dim is None:
                raise UnsupportedArchitecture("the config gives no head_dim")
        params = rope_parameters(cfg)
        notes = []
        theta = params.get("rope_theta")
        if theta is None:
            theta = 10000.0
            notes.append("no rope_theta in the config; assuming 10000")
        r = rotary_dim(cfg, head_dim)
        geom = cls(float(theta), None if r == head_dim else r, rope_layout(cfg))
        kind = params.get("rope_type", "default")
        base = geom.pair_inv_freq(head_dim)
        try:
            if kind == "linear":
                return geom.with_inv_freq(base / float(params["factor"])), notes
            if kind == "llama3":
                return geom.with_inv_freq(_llama3_inv_freq(base, params)), notes
        except KeyError as e:
            notes.append(
                f"rope_type {kind!r} without {e.args[0]!r}; using unscaled frequencies"
            )
            return geom, notes
        if kind == "dynamic":
            notes.append(
                "dynamic NTK RoPE scaling depends on the sequence length; using "
                "the frequencies of the trained length"
            )
        elif kind != "default":
            notes.append(
                f"rope_type {kind!r} is not modelled from the config; using "
                "unscaled frequencies (pass the model's inv_freq buffer for the "
                "exact ones)"
            )
        return geom, notes

    def with_inv_freq(self, inv_freq) -> RotaryGeometry:
        return RotaryGeometry(self.theta, self.rotary_dim, self.layout, tuple(inv_freq))

    def rotary(self, head_dim: int) -> int:
        r = head_dim if self.rotary_dim is None else self.rotary_dim
        if r > head_dim:
            raise ValueError(f"rotary_dim {r} exceeds head_dim {head_dim}")
        return r

    def pair_inv_freq(self, head_dim: int) -> np.ndarray:
        """Angular speed of each frequency index, ``(rotary_dim // 2,)``."""
        r = self.rotary(head_dim)
        if self.inv_freq is not None:
            inv = np.asarray(self.inv_freq, dtype=np.float64)
            if inv.shape != (r // 2,):
                raise ValueError(
                    f"inv_freq has {inv.shape[0]} values; rotary_dim {r} needs {r // 2}"
                )
            return inv
        return self.theta ** (-2.0 * np.arange(r // 2, dtype=np.float64) / r)

    def channel_inv_freq(self, head_dim: int) -> np.ndarray:
        """Angular speed of each channel, ``(head_dim,)``; 0 where it never turns."""
        r = self.rotary(head_dim)
        inv = self.pair_inv_freq(head_dim)
        out = np.zeros(head_dim, dtype=np.float64)
        if self.layout == HALF:
            out[: r // 2] = inv
            out[r // 2 : r] = inv
        else:
            out[0:r:2] = inv
            out[1:r:2] = inv
        return out

    def channel_wavelengths(self, head_dim: int) -> np.ndarray:
        """Positions per full turn of each channel; ``inf`` where it never turns."""
        inv = self.channel_inv_freq(head_dim)
        with np.errstate(divide="ignore"):
            return np.where(inv > 0, 2.0 * np.pi / np.where(inv > 0, inv, 1.0), np.inf)

    def long_wavelength_mask(self, head_dim: int, window: float) -> np.ndarray:
        """Channels that do not finish a turn within ``window`` positions."""
        return self.channel_wavelengths(head_dim) > float(window)

    def rotate_half(self, x: np.ndarray) -> np.ndarray:
        """The partner term of the rotation: ``x @ R(pi/2)`` per pair, so a
        rotation by angle ``a`` is ``x cos(a) + rotate_half(x) sin(a)``.
        Channels that never turn get 0."""
        x = np.asarray(x)
        d = x.shape[-1]
        r = self.rotary(d)
        out = np.zeros_like(x)
        if self.layout == HALF:
            h = r // 2
            out[..., :h] = -x[..., h:r]
            out[..., h:r] = x[..., :h]
        else:
            out[..., 0:r:2] = -x[..., 1:r:2]
            out[..., 1:r:2] = x[..., 0:r:2]
        return out

    def rotate(self, x: np.ndarray, positions) -> np.ndarray:
        """``x`` (..., n, head_dim) rotated to ``positions`` (n,), as the model
        applies RoPE to keys."""
        x = np.asarray(x)
        inv = self.channel_inv_freq(x.shape[-1])
        ang = np.asarray(positions, dtype=np.float64)[:, None] * inv[None, :]
        return x * np.cos(ang) + self.rotate_half(x) * np.sin(ang)

    def averaged_rotation(self, b: np.ndarray, start: int, n: int) -> np.ndarray:
        """``b`` (..., head_dim) rotated to each position in
        ``[start, start + n)`` and averaged, in float32."""
        b = np.asarray(b, dtype=np.float32)
        inv = self.channel_inv_freq(b.shape[-1])
        pos = np.arange(start, start + n, dtype=np.float64)
        ang = pos[:, None] * inv[None, :]
        mc = np.cos(ang).mean(axis=0).astype(np.float32)
        ms = np.sin(ang).mean(axis=0).astype(np.float32)
        return b * mc + self.rotate_half(b) * ms
