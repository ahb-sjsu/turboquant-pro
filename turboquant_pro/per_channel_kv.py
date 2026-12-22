# TurboQuant Pro: per-channel KV quantizer for *keys*.
# Copyright (c) 2026 Andrew H. Bond. MIT License.
"""Per-channel quantizer for KV-cache **keys**.

TurboQuant's :class:`~turboquant_pro.core.TurboQuantKV` (PolarQuant: random rotation +
per-vector L2 normalization + Lloyd-Max codebook) is excellent for **values** but
**catastrophic for keys**. It preserves each key vector's *norm* and quantizes its
*direction*, discarding the per-channel scale structure that attention's
``softmax(Q @ K^T)`` depends on. Measured on Qwen2.5 (post-RoPE keys, perplexity):

    PolarQuant keys (K4):   ppl ~ 10^4   (recon 0.095)   <- generation destroyed
    per-channel keys (K4):  ppl ~ 15     (recon 0.062)   <- near-fp16

Note lower reconstruction error does not mean lower perplexity: PolarQuant's 0.095
beats per-channel NUQ K3's 0.148, yet its perplexity is 675x higher. So
cosine-similarity benchmarks cannot detect the failure -- only generation
(perplexity) can.

``PerChannelKV`` quantizes each head-dim **channel** with its own asymmetric scale
computed over the token axis. Three calibration-free quality boosters (the KVQuant
recipe, *without* its Fisher/K-means calibration) are available:

* ``nuq`` / ``nf4`` -- **non-uniform** levels (per-channel quantiles, or NormalFloat-4).
* ``outlier_frac`` -- **dense-and-sparse**: the top ``outlier_frac`` magnitude entries
  per channel are kept in fp16 (the outlier *key channels* dominate attention; uniform
  4-bit crushes them). **2% is the sweet spot** (3% regresses slightly + costs storage).
* ``zero_point`` -- how the asym-NF4 zero-point is obtained. The key DC offset is
  RoPE-frequency-structured (96--99% of its mass in channels whose rotary wavelength
  exceeds the window; ``benchmarks/RESULTS_rope_offsets.md``), which validates two
  calibration-lean modes measured to *beat* dense calibration on LongBench-qasper
  (Qwen2.5-7B, 200 samples: calibrated 42.35, ``"sparse"`` 42.66, ``"bias"`` 43.36;
  fp16 43.77; symmetric NF4 4.69):

  - ``"calibrated"`` (default) -- per-channel mean of the block (stored, fp32/channel).
  - ``"sparse"``     -- calibrated mean only on the config-identified DC channels
                        (wavelength > block length); stores ~1/3 less zero-point
                        metadata, needs ``rope_theta``.
  - ``"bias"``       -- the model's ``k_proj`` bias pushed through the position-averaged
                        rotation: **zero calibration data and zero stored zero-point
                        metadata** (recomputed at decode from the instance's ``k_bias``
                        and ``rope_theta``). Requires a model with key-projection biases
                        (the Qwen family); bias-free models keep the other modes.

Measured on LongBench (Llama-2-7B-chat, full 200-sample splits, qasper is the
outlier-sensitive task):

    fp16                                         qasper 22.06
    KVQuant nuq4-1% (Fisher + K-means)           qasper 21.06
    per-channel uniform 4-bit                    qasper 14.38   <- outlier channels lost
    per-channel NF4 + 2% outliers + sink         qasper 20.82   <- calibration-free

Use this for keys; keep ``TurboQuantKV`` for values (see
:class:`~turboquant_pro.core.TurboQuantKVCache`, which wires both).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_SUPPORTED_BITS = (2, 3, 4)

# 4-bit NormalFloat (NF4) levels (QLoRA). Calibration-free non-uniform codebook,
# scaled per channel by abs-max. Only used when ``nf4=True`` (implies 4-bit).
_NF4 = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)


# NOTE: this is deliberately NOT ``turboquant_pro.packed_codes.pack_bits`` (the
# canonical packer for TQE1 / pgvector / index v3 / ``CompressedKV``). Both put
# value ``j`` at stream bits ``[j*bits, (j+1)*bits)`` with the value's low bit
# first, but this layout fills each byte MSB-first (``np.packbits`` default
# order -- byte = bit-reversal of the canonical byte) and pads the stream to
# ``ceil(n*bits/8)`` bytes, whereas the canonical stream fills bytes LSB-first
# and pads 3-bit codes to 8-value (3-byte) groups. ``CompressedPerChannelKV``
# containers and the ``volta_kernels`` packed CUDA kernels (which decode this
# layout in-register) already exist against these bytes, so they must not
# change; ``tests/test_bitpack_identity.py`` pins both layouts.


def _pack_indices(idx: np.ndarray, bits: int) -> np.ndarray:
    """Bit-pack a uint8 index array (values < 2**bits) into a flat byte array.

    Layout: MSB-first within each byte, ``ceil(n*bits/8)`` bytes (see the note
    above; not interchangeable with ``packed_codes.pack_bits``).
    """
    flat = np.ascontiguousarray(idx).reshape(-1).astype(np.uint8)
    bitmat = np.unpackbits(flat[:, None], axis=1, bitorder="little")[
        :, :bits
    ]  # LSB-first low bits
    return np.packbits(bitmat.reshape(-1))


def _unpack_indices(packed: np.ndarray, n_values: int, bits: int) -> np.ndarray:
    """Inverse of :func:`_pack_indices` (also the ``volta_kernels`` CPU fallback)."""
    bitstream = np.unpackbits(packed)[: n_values * bits].reshape(n_values, bits)
    weights = 1 << np.arange(bits, dtype=np.uint16)
    return (bitstream.astype(np.uint16) * weights).sum(axis=1).astype(np.uint8)


@dataclass
class CompressedPerChannelKV:
    """Container for a per-channel-quantized key tensor."""

    indices: np.ndarray  # uint8 (packed bytes if `packed`, else (B,H,S,D))
    scale: np.ndarray  # float32 (B,H,1,D) -- per channel (None when nuq/nf4)
    zero: np.ndarray  # float32 (B,H,1,D) -- per channel min (None when nuq/nf4)
    bits: int
    shape: tuple[int, ...]  # original (B,H,S,D)
    packed: bool = False
    levels: np.ndarray | None = None  # float32 (B,H,D,2**bits) data-fit (nuq) levels
    # compact NF4 / asym-NF4: store per-channel scalars, rebuild fixed grid on decode
    nf4_scale: np.ndarray | None = None  # float32 (B,H,D) abs-max of (centered) channel
    nf4_mean: np.ndarray | None = None  # float32 (B,H,D) per-channel mean (asym only)
    original_dtype: np.dtype = field(default_factory=lambda: np.dtype("float32"))
    # dense-and-sparse outliers (kept fp16); None when outlier_frac == 0
    # flat indices into (B,H,S,D): int32, or int64 past 2**31 - 1 elements
    outlier_idx: np.ndarray | None = None
    outlier_val: np.ndarray | None = None  # float16 original values at those indices
    # asym-NF4 zero-point mode metadata (see PerChannelKV ``zero_point``):
    #   "calibrated" -- nf4_mean is the full (B,H,D) array (legacy layout);
    #   "sparse"     -- nf4_mean holds only the DC channels (B,H,n_dc); the mask is
    #                   rebuilt at decode from rope_theta and the block length;
    #   "bias"       -- nf4_mean is None; the zero-point is recomputed at decode from
    #                   the quantizer's k_bias/rope_theta and position_start.
    zp_mode: str = "calibrated"
    rope_theta: float | None = None
    position_start: int = 0

    def nbytes(self) -> int:
        n = self.indices.nbytes + (self.scale.nbytes if self.scale is not None else 0)
        n += self.zero.nbytes if self.zero is not None else 0
        n += self.levels.nbytes if self.levels is not None else 0
        n += self.nf4_scale.nbytes if self.nf4_scale is not None else 0
        n += self.nf4_mean.nbytes if self.nf4_mean is not None else 0
        n += self.outlier_idx.nbytes if self.outlier_idx is not None else 0
        n += self.outlier_val.nbytes if self.outlier_val is not None else 0
        return n

    def compression_ratio(self, head_dim: int) -> float:
        orig = int(np.prod(self.shape)) * self.original_dtype.itemsize
        return orig / max(self.nbytes(), 1)


class PerChannelKV:
    """Per-channel asymmetric (optionally non-uniform / dense-sparse) key quantizer.

    Args:
        head_dim: per-head dimension D.
        n_heads:  number of KV heads (informational; inferred from the input shape).
        bits:     2, 3, or 4.
        nuq:      per-channel non-uniform (quantile) levels instead of uniform.
        nf4:      use NormalFloat-4 levels (calibration-free; implies 4-bit). Overrides
                  ``nuq``. Most of the non-uniform benefit with a fixed codebook.
        nf4_asym: **asymmetric / zero-point NF4** (implies ``nf4``). Subtract the
                  per-channel mean before applying the NF4 grid, so the codebook is
                  centered on the data instead of on zero. Symmetric NF4 (``nf4=True``)
                  scales by abs-max about 0 and **silently collapses on models whose KV
                  has a large DC offset amplified by high-ratio GQA** (e.g. Qwen2.5-7B:
                  qasper 43.8 fp16 -> 4.7 with symmetric NF4 -> 41.9 with nf4_asym).
                  ``nf4_asym`` keeps NF4's nonlinear levels (so it ties NF4 on Llama /
                  Mistral) AND absorbs the offset (so it does not collapse on Qwen). It
                  is the **recommended robust default** for keys; see the cross-model
                  matrix in ``benchmarks/kvquant_matrix/``.
        outlier_frac: fraction (e.g. ``0.01``) of highest-magnitude entries **per
                  channel** to keep in fp16 (dense-and-sparse). Fixes the outlier
                  channel loss that uniform low-bit quantization inflicts on keys.
        zero_point: asym-NF4 zero-point mode: ``"calibrated"`` (default),
                  ``"sparse"`` (calibrated mean on config-identified DC channels
                  only), or ``"bias"`` (RoPE-averaged ``k_bias``; zero calibration,
                  zero stored zero-point metadata). Non-default modes require
                  ``nf4_asym=True``; see the module docstring for measured quality.
        rope_theta: the model's RoPE base (e.g. ``1e6`` for Qwen2.5, ``1e4`` for
                  Llama/Mistral). Required by ``"sparse"`` and ``"bias"``.
        k_bias:   the model's key-projection bias, shape ``(n_heads * head_dim,)``
                  or ``(n_heads, head_dim)``. Required by ``"bias"``.
        rope:     the rest of the model's rotary geometry, a
                  :class:`~turboquant_pro.rope_geometry.RotaryGeometry` (rotary
                  dimension, pair layout, scaled frequencies); its ``theta`` is
                  replaced by ``rope_theta``. ``None`` means full rotary in the
                  rotate-half layout Hugging Face uses for Llama, Qwen, Mistral
                  and Gemma. Read it with ``RotaryGeometry.from_config``.
    """

    _ZP_MODES = ("calibrated", "sparse", "bias")

    def __init__(
        self,
        head_dim: int = 128,
        n_heads: int = 32,
        bits: int = 4,
        nuq: bool = False,
        nf4: bool = False,
        nf4_asym: bool = False,
        outlier_frac: float = 0.0,
        zero_point: str = "calibrated",
        rope_theta: float | None = None,
        k_bias: np.ndarray | None = None,
        rope=None,
    ):
        if bits not in _SUPPORTED_BITS:
            raise ValueError(f"bits must be one of {_SUPPORTED_BITS}, got {bits}")
        if nf4_asym:
            nf4 = True  # asymmetric NF4 implies the NF4 codebook
        if nf4 and bits != 4:
            raise ValueError("nf4=True requires bits=4")
        if not (0.0 <= outlier_frac < 1.0):
            raise ValueError("outlier_frac must be in [0, 1)")
        if zero_point not in self._ZP_MODES:
            raise ValueError(f"zero_point must be one of {self._ZP_MODES}")
        if zero_point != "calibrated":
            if not nf4_asym:
                raise ValueError(f"zero_point={zero_point!r} requires nf4_asym=True")
            if rope_theta is None:
                raise ValueError(f"zero_point={zero_point!r} requires rope_theta")
        if zero_point == "bias":
            if k_bias is None:
                raise ValueError('zero_point="bias" requires k_bias')
            k_bias = np.asarray(k_bias, dtype=np.float32).reshape(n_heads, head_dim)
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.bits = bits
        self.nuq = nuq or nf4
        self.nf4 = nf4
        self.nf4_asym = nf4_asym
        self.outlier_frac = outlier_frac
        self.zero_point = zero_point
        # opt-in data-fit codebook from PerChannelKV.calibrate(); None = the
        # zero-calibration default (per-block quantiles / NF4). Shape (H,D,L) or (D,L).
        self.calibrated_levels: np.ndarray | None = None
        self.rope_theta = rope_theta
        self.rope = rope
        self.k_bias = k_bias
        self.qmax = 2**bits - 1

    # ------------------------------------------------------------------ #
    # RoPE geometry helpers (config-only; see rope_geometry)              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def dc_channel_mask(
        rope_theta: float, head_dim: int, window: int, rope=None
    ) -> np.ndarray:
        """Boolean ``(head_dim,)`` mask of channels whose rotary wavelength exceeds
        ``window`` -- the channels that carry the key DC offset (96--99% of its
        mass, measured), and any channels that never rotate. Derived from the
        config alone; ``rope`` (a ``RotaryGeometry``) gives the layout, rotary
        dimension and scaling, default full rotary in the rotate-half layout."""
        from .rope_geometry import RotaryGeometry

        if rope is None:
            geom = RotaryGeometry(float(rope_theta))
        else:
            geom = RotaryGeometry(
                float(rope_theta), rope.rotary_dim, rope.layout, rope.inv_freq
            )
        return geom.long_wavelength_mask(head_dim, window)

    @staticmethod
    def rope_averaged_bias(
        k_bias: np.ndarray,
        rope_theta: float,
        head_dim: int,
        start: int,
        n: int,
        rope=None,
    ) -> np.ndarray:
        """Position-averaged rotation of ``k_bias`` over ``[start, start + n)``.

        Returns ``(n_heads, head_dim)`` float32: the deterministic asym-NF4
        zero-point (validated: matches calibrated means on WikiText-2 ppl and
        beats them on LongBench-qasper). ``k_bias`` is ``(n_heads, head_dim)``;
        ``rope`` as in :meth:`dc_channel_mask`.
        """
        from .rope_geometry import RotaryGeometry

        if rope is None:
            geom = RotaryGeometry(float(rope_theta))
        else:
            geom = RotaryGeometry(
                float(rope_theta), rope.rotary_dim, rope.layout, rope.inv_freq
            )
        b = np.asarray(k_bias, dtype=np.float32)
        if b.shape[-1] != head_dim:
            raise ValueError(
                f"k_bias has {b.shape[-1]} channels, head_dim is {head_dim}"
            )
        return geom.averaged_rotation(b, start, n)

    def _outliers(self, x: np.ndarray):
        """Per-channel top-``outlier_frac`` magnitude entries (dense-sparse):
        ``(flat indices, fp16 values, mask)``, all ``None`` without outliers.

        The dense codebook is then fit to the inliers only (the mask), as
        KVQuant does: outliers are stored exactly, so letting them set the
        range would only coarsen the grid for everything else (issue #363).
        """
        if self.outlier_frac <= 0.0:
            return None, None, None
        B, H, S, D = x.shape
        k = max(1, int(round(S * self.outlier_frac)))
        if k >= S:
            mask = np.ones(x.shape, dtype=bool)
        else:
            absx = np.abs(x)
            kth = np.partition(absx, S - k, axis=2)[:, :, S - k : S - k + 1, :]
            mask = absx >= kth
        # int32 halves the index cost; a block past 2**31 - 1 elements needs int64
        itype = np.int32 if x.size <= np.iinfo(np.int32).max else np.int64
        idx = np.flatnonzero(mask).astype(itype)
        val = x.reshape(-1)[idx].astype(np.float16)
        return idx, val, mask

    @staticmethod
    def _inlier_min_max(x: np.ndarray, mask):
        """Per-channel (min, max) over tokens, outliers excluded; a channel with
        no inliers falls back to all of its entries."""
        if mask is None:
            return x.min(axis=2, keepdims=True), x.max(axis=2, keepdims=True)
        mn = np.where(mask, np.inf, x).min(axis=2, keepdims=True)
        mx = np.where(mask, -np.inf, x).max(axis=2, keepdims=True)
        empty = ~np.isfinite(mn)
        if empty.any():
            mn = np.where(empty, x.min(axis=2, keepdims=True), mn)
            mx = np.where(empty, x.max(axis=2, keepdims=True), mx)
        return mn, mx

    @staticmethod
    def _inlier_mean(x: np.ndarray, mask) -> np.ndarray:
        """Per-channel mean over tokens, outliers excluded, ``(B,H,D)``."""
        if mask is None:
            return x.mean(axis=2)
        n = (~mask).sum(axis=2)
        tot = np.where(mask, 0.0, x).sum(axis=2)
        return np.where(n > 0, tot / np.maximum(n, 1), x.mean(axis=2)).astype(
            np.float32
        )

    @staticmethod
    def _inlier_absmax(a: np.ndarray, mask) -> np.ndarray:
        """Per-channel max of ``|a|`` over tokens, outliers excluded, ``(B,H,D)``."""
        absa = np.abs(a)
        if mask is None:
            return absa.max(axis=2)
        return np.where(mask, 0.0, absa).max(axis=2)

    def compress(
        self,
        x: np.ndarray,
        packed: bool = False,
        position_start: int = 0,
    ) -> CompressedPerChannelKV:
        """Compress a ``(B, H, S, D)`` key tensor (per-channel over tokens).

        ``position_start`` is the absolute position of the block's first token
        (0 for a prefill block); used only by ``zero_point="bias"``.

        Statistics are per channel over the block's tokens, so a block of very
        few tokens is close to stored exactly: one token's channel range is the
        token, and with ``outlier_frac > 0`` at least one entry per channel is
        kept in fp16. Compress many tokens at once (the caches here use blocks of
        half the hot window).
        """
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 4:
            raise ValueError(f"expected (B,H,S,D), got shape {x.shape}")
        shape = x.shape
        B, H, S, D = shape
        outlier_idx, outlier_val, inl_mask = self._outliers(x)

        if not self.nuq:
            mn, mx = self._inlier_min_max(x, inl_mask)
            scale = np.maximum(mx - mn, 1e-8) / self.qmax
            idx = np.clip(np.round((x - mn) / scale), 0, self.qmax).astype(np.uint8)
            packed_idx = _pack_indices(idx, self.bits) if packed else idx
            return CompressedPerChannelKV(
                packed_idx,
                scale.astype(np.float32),
                mn.astype(np.float32),
                self.bits,
                shape,
                packed,
                outlier_idx=outlier_idx,
                outlier_val=outlier_val,
            )

        # non-uniform: per-channel level table (B,H,D,levels). For NF4/asym-NF4 the
        # grid is fixed, so we keep only per-channel scalars (amax, +mean) and rebuild.
        nf4_scale = nf4_mean = None
        zp_mode, zp_theta = "calibrated", None
        if self.nf4 and self.nf4_asym:
            # asymmetric / zero-point NF4: center per channel, NF4 the residual, so the
            # codebook tracks the DC offset instead of wasting half its codes near zero.
            if self.zero_point == "bias":
                if H != self.n_heads:
                    raise ValueError(
                        f"input has {H} heads but k_bias was given for "
                        f"{self.n_heads}; zero_point='bias' needs them equal"
                    )
                mu_hd = self.rope_averaged_bias(
                    self.k_bias, self.rope_theta, D, position_start, S, self.rope
                )  # (H, D), identical for every batch item
                mu = np.broadcast_to(mu_hd[None, :, :], (B, H, D))
                nf4_mean = None  # recomputed at decode: zero stored metadata
                zp_mode, zp_theta = "bias", self.rope_theta
            elif self.zero_point == "sparse":
                dc = self.dc_channel_mask(self.rope_theta, D, S, self.rope)  # (D,)
                mu = self._inlier_mean(x, inl_mask) * dc[None, None, :]  # zero off-DC
                # store only the DC channels: the mask is config-derived at decode
                nf4_mean = mu[:, :, dc].astype(np.float32)  # (B,H,n_dc)
                zp_mode, zp_theta = "sparse", self.rope_theta
            else:
                mu = self._inlier_mean(x, inl_mask)  # (B,H,D) per-channel DC offset
                nf4_mean = mu.astype(np.float32)
            xc = x - mu[:, :, None, :]
            amax = np.maximum(self._inlier_absmax(xc, inl_mask), 1e-8)  # (B,H,D)
            cent = (mu[..., None] + amax[..., None] * _NF4[None, None, None, :]).astype(
                np.float32
            )
            nf4_scale = amax.astype(np.float32)
        elif self.nf4:
            amax = np.maximum(self._inlier_absmax(x, inl_mask), 1e-8)  # (B,H,D)
            cent = (amax[..., None] * _NF4[None, None, None, :]).astype(np.float32)
            nf4_scale = amax.astype(np.float32)
        elif self.calibrated_levels is not None:
            # calibrated NUQ: a per-channel codebook fit ONCE from a representative
            # set (PerChannelKV.calibrate) and reused for every block, instead of
            # re-fitting per-block quantiles -- better level estimates and stable
            # codes (the KVQuant-style data-fit path, opt-in).
            cal = self.calibrated_levels
            lvl = cal.shape[-1]
            if cal.ndim == 3:  # (H, D, L) -- per head + channel
                if cal.shape[0] != H:
                    raise ValueError(
                        f"calibrated for {cal.shape[0]} heads but input has {H}"
                    )
                cent = np.broadcast_to(cal[None], (B, H, D, lvl))
            else:  # (D, L) -- shared across heads
                cent = np.broadcast_to(cal[None, None], (B, H, D, lvl))
            cent = np.ascontiguousarray(cent, dtype=np.float32)
        else:
            qs = np.linspace(0.0, 1.0, 2**self.bits, dtype=np.float32)
            if inl_mask is None or inl_mask.all(axis=2).any():
                q_src = np.quantile(x, qs, axis=2)
            else:
                q_src = np.nanquantile(np.where(inl_mask, np.nan, x), qs, axis=2)
            cent = np.moveaxis(q_src, 0, -1).astype(np.float32)
        xe = np.moveaxis(x, 2, -1)  # (B,H,D,S)
        idx_bhds = (
            np.abs(xe[..., None, :] - cent[..., :, None])
            .argmin(axis=-2)
            .astype(np.uint8)
        )
        idx = np.moveaxis(idx_bhds, -1, 2)  # (B,H,S,D)
        packed_idx = _pack_indices(idx, self.bits) if packed else idx
        return CompressedPerChannelKV(
            packed_idx,
            None,
            None,
            self.bits,
            shape,
            packed,
            # NF4 stores compact scalars; quantile (nuq) keeps the full data-fit table.
            levels=None if self.nf4 else cent,
            nf4_scale=nf4_scale,
            nf4_mean=nf4_mean,
            outlier_idx=outlier_idx,
            outlier_val=outlier_val,
            zp_mode=zp_mode,
            rope_theta=zp_theta,
            position_start=position_start,
        )

    def calibrate(self, samples, weights=None, iters: int = 20) -> PerChannelKV:
        """**Experimental.** Fit a per-channel Lloyd-Max (MSE-optimal) key
        codebook from a representative calibration set, once, and reuse it for
        every future ``compress`` -- an opt-in, data-fit alternative to the
        calibration-free default (which stays recommended and unchanged).

        **Honest caveat** (``benchmarks/RESULTS_calibration.md``): this lowers
        *key reconstruction error*, but was measured to **not** beat the
        calibration-free asym-NF4 default on the attention consumer metric
        (softmax-KL) -- optimizing the marginal per-channel codebook discards the
        DC-offset / zero-point modeling that attention on post-RoPE keys relies
        on, so reconstruction gets closer while the attention distribution gets
        further (the project's reconstruction-is-not-the-target thesis, again).
        Provided so users can try a data-fit codebook and measure it on *their*
        task/data; whether a stronger, Fisher-weighted objective closes the real
        qasper gap is a real-model question left open.

        The levels minimize expected quantization MSE per channel, initialized
        from quantiles and refined by Lloyd's algorithm. (Equal-mass *quantile*
        levels were measured worse still on the consumer metric, so this uses
        Lloyd, not quantiles.)

        ``samples`` -- real key activations: ``(N, D)``, ``(N, H, D)``, or
        ``(B, H, S, D)``. Levels are pooled over every axis except channel ``D``
        (and head ``H`` is kept when present -> a per-(head, channel) codebook).
        ``weights`` -- optional per-token importance (a light Fisher/sensitivity
        surrogate) folded into the Lloyd centroid means; uniform when omitted.
        ``iters`` -- Lloyd refinement iterations (default 20).

        Returns ``self`` (enables ``nuq``; the calibrated levels travel in each
        compressed container, so ``decompress`` needs no extra state). Composes
        with ``outlier_frac``; like all ``nuq`` keys it decodes via
        decompress-then-attend rather than the fused NF4/uniform kernel.
        """
        x = np.asarray(samples, dtype=np.float32)
        levn = 2**self.bits
        qs = np.linspace(0.0, 1.0, levn, dtype=np.float64)
        if x.ndim == 4:  # (B,H,S,D) -> per (head, channel)
            B, H, S, D = x.shape
            pooled = np.moveaxis(x, (1, 3), (0, 1)).reshape(H, D, B * S)
            wv = (
                None
                if weights is None
                else np.broadcast_to(
                    np.asarray(weights, np.float64).reshape(-1), (B * S,)
                )
            )
        elif x.ndim == 3:  # (N,H,D) -> per (head, channel)
            _, H, D = x.shape
            pooled = np.moveaxis(x, 0, -1)  # (H, D, N)
            wv = (
                None if weights is None else np.asarray(weights, np.float64).reshape(-1)
            )
        elif x.ndim == 2:  # (N,D) -> shared across heads
            pooled = x.T[None]  # (1, D, N)
            wv = (
                None if weights is None else np.asarray(weights, np.float64).reshape(-1)
            )
        else:
            raise ValueError(
                f"calibrate expects (N,D)/(N,H,D)/(B,H,S,D), got {x.shape}"
            )

        hc, dc, n = pooled.shape
        p2 = pooled.reshape(-1, n)  # (C, N)
        w2 = None if wv is None else np.broadcast_to(wv, (n,))[None, :]
        lv = np.quantile(p2, qs, axis=-1).T.astype(np.float64)  # (C, L) -- init
        chunk = 64  # channels per step: bounds the (chunk, L, N) assignment tensor
        for _ in range(iters):
            for a in range(0, p2.shape[0], chunk):
                pc = p2[a : a + chunk]  # (c, N)
                lc = lv[a : a + chunk]  # (c, L)
                idx = np.abs(pc[:, None, :] - lc[:, :, None]).argmin(1)  # (c, N)
                wc = None if w2 is None else w2  # (1, N) broadcasts over c
                newl = lc.copy()
                for level in range(levn):
                    m = idx == level
                    if wc is None:
                        cnt, s = m.sum(1), (pc * m).sum(1)
                    else:
                        cnt, s = (m * wc).sum(1), (pc * m * wc).sum(1)
                    newl[:, level] = np.where(
                        cnt > 0, s / np.maximum(cnt, 1e-12), lc[:, level]
                    )
                lv[a : a + chunk] = np.sort(newl, axis=1)

        levels = lv.reshape(hc, dc, levn)
        if x.ndim == 2:
            levels = levels[0]  # (D, L)
        self.calibrated_levels = np.ascontiguousarray(levels, dtype=np.float32)
        self.nuq = True
        self.nf4 = False
        return self

    def decompress(self, c: CompressedPerChannelKV) -> np.ndarray:
        B, H, S, D = c.shape
        if c.packed:
            idx = _unpack_indices(c.indices, B * H * S * D, c.bits).reshape(B, H, S, D)
        else:
            idx = c.indices
        if c.nf4_scale is not None:
            # rebuild the fixed NF4 grid from per-channel scalars: (B,H,D,levels)
            cent = c.nf4_scale[..., None] * _NF4[None, None, None, :]
            if c.zp_mode == "bias":
                # zero-point recomputed from the instance's k_bias + theta:
                # nothing was stored.
                if self.k_bias is None:
                    raise ValueError(
                        'container was compressed with zero_point="bias"; '
                        "decompress needs a PerChannelKV built with the same k_bias"
                    )
                mu_hd = self.rope_averaged_bias(
                    self.k_bias, c.rope_theta, D, c.position_start, S, self.rope
                )
                cent = cent + mu_hd[None, :, :, None]
            elif c.zp_mode == "sparse":
                # expand the compact DC-channel means through the config mask
                dc = self.dc_channel_mask(c.rope_theta, D, S, self.rope)
                mu = np.zeros((B, H, D), dtype=np.float32)
                mu[:, :, dc] = c.nf4_mean
                cent = cent + mu[..., None]
            elif c.nf4_mean is not None:  # calibrated asymmetric / zero-point
                cent = cent + c.nf4_mean[..., None]
            idx_bhds = np.moveaxis(idx, 2, -1)  # (B,H,D,S)
            taken = np.take_along_axis(cent.astype(np.float32), idx_bhds, axis=-1)
            out = np.moveaxis(taken, -1, 2).astype(np.float32)
        elif c.levels is None:
            out = idx.astype(np.float32) * c.scale + c.zero
        else:
            idx_bhds = np.moveaxis(idx, 2, -1)  # (B,H,D,S)
            taken = np.take_along_axis(c.levels, idx_bhds, axis=-1)  # (B,H,D,S)
            out = np.moveaxis(taken, -1, 2).astype(np.float32)
        if c.outlier_idx is not None:
            flat = out.reshape(-1)
            flat[c.outlier_idx] = c.outlier_val.astype(np.float32)
            out = flat.reshape(B, H, S, D)
        return out
