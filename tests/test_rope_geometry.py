"""Issues #362 and #359: one reading of a model's attention geometry.

The rotary checks compare against Hugging Face's own RoPE code where
transformers and torch are installed; the config checks need neither.
"""

from __future__ import annotations

import numpy as np
import pytest

from turboquant_pro import AutoConfig
from turboquant_pro.per_channel_kv import PerChannelKV
from turboquant_pro.rope import RoPEFrequencyAnalyzer
from turboquant_pro.rope_geometry import (
    INTERLEAVED,
    RotaryGeometry,
    UnsupportedArchitecture,
    layer_problems,
    rope_parameters,
    shape_problems,
    text_config,
)

LLAMA = dict(
    model_type="llama",
    hidden_size=4096,
    num_attention_heads=32,
    num_key_value_heads=8,
    num_hidden_layers=32,
    rope_theta=500000.0,
    max_position_embeddings=8192,
)


def test_the_two_modules_agree_on_which_channels_rotate_slowly():
    """The issue's repro: rope.py boosted 68-127, the DC mask was 34-63, 98-127."""
    boosted = RoPEFrequencyAnalyzer(head_dim=128, base=1e6, max_seq_len=8192)
    alloc = boosted.bit_allocation(3, 4) == 4
    dc = PerChannelKV.dc_channel_mask(1e6, 128, 8192)
    np.testing.assert_array_equal(alloc, dc)
    assert list(dc.nonzero()[0]) == list(range(34, 64)) + list(range(98, 128))


def test_interleaved_layout_pairs_neighbours():
    g = RotaryGeometry(1e4, layout=INTERLEAVED)
    inv = g.channel_inv_freq(8)
    np.testing.assert_array_equal(inv[0::2], inv[1::2])
    g = RotaryGeometry(1e4)
    inv = g.channel_inv_freq(8)
    np.testing.assert_array_equal(inv[:4], inv[4:])


def test_partial_rotary_leaves_the_tail_unrotated():
    cfg = dict(LLAMA, head_dim=80, partial_rotary_factor=0.4, rope_theta=1e4)
    g, notes = RotaryGeometry.from_config(cfg)
    assert g.rotary(80) == 32 and not notes
    wl = g.channel_wavelengths(80)
    assert np.isinf(wl[32:]).all() and np.isfinite(wl[:32]).all()
    x = np.random.default_rng(0).standard_normal((5, 80)).astype(np.float32)
    y = g.rotate(x, np.arange(5))
    np.testing.assert_array_equal(y[:, 32:], x[:, 32:])


def test_nested_text_config_and_transformers5_rope_parameters():
    inner = dict(LLAMA, rope_theta=None, head_dim=256, model_type="gemma3_text")
    inner["rope_parameters"] = {"rope_type": "default", "rope_theta": 1e6}
    wrapper = {"model_type": "gemma3", "text_config": inner, "vision_config": {}}
    assert text_config(wrapper)["head_dim"] == 256
    assert rope_parameters(wrapper)["rope_theta"] == 1e6
    cfg = AutoConfig.from_dict(wrapper)
    assert (cfg.head_dim, cfg.n_kv_heads, cfg.rope_theta) == (256, 8, 1e6)


def test_per_layer_type_rope_parameters_give_full_attention():
    cfg = dict(LLAMA)
    cfg["rope_parameters"] = {
        "full_attention": {"rope_type": "default", "rope_theta": 1e6},
        "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
    }
    del cfg["rope_theta"]
    assert rope_parameters(cfg)["rope_theta"] == 1e6


def test_llama3_scaling_matches_its_definition():
    scaling = {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }
    cfg = dict(LLAMA, rope_scaling=scaling, max_position_embeddings=131072)
    g, notes = RotaryGeometry.from_config(cfg)
    assert not notes
    base = RotaryGeometry(500000.0).pair_inv_freq(128)
    got = g.pair_inv_freq(128)
    wl = 2 * np.pi / base
    fast, slow = wl < 8192 / 4, wl > 8192 / 1
    np.testing.assert_allclose(got[fast], base[fast])
    np.testing.assert_allclose(got[slow], base[slow] / 8)
    assert AutoConfig.from_dict(cfg).rope_geometry == g


def test_unmodelled_scaling_is_noted_not_hidden():
    cfg = dict(LLAMA, rope_scaling={"rope_type": "yarn", "factor": 4.0})
    g, notes = RotaryGeometry.from_config(cfg)
    assert any("yarn" in n for n in notes)
    assert g.inv_freq is None


def test_mla_and_unequal_heads_are_refused():
    deepseek = dict(
        LLAMA,
        model_type="deepseek_v3",
        hidden_size=7168,
        num_attention_heads=128,
        num_key_value_heads=128,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    problems = shape_problems(deepseek)
    assert any("latent" in p for p in problems)
    assert any("192" in p and "128" in p for p in problems)
    with pytest.raises(UnsupportedArchitecture, match="latent"):
        AutoConfig.from_dict(deepseek)


def test_sliding_layers_are_recorded():
    mistral01 = dict(LLAMA, sliding_window=4096, max_position_embeddings=32768)
    assert layer_problems(mistral01)
    assert AutoConfig.from_dict(mistral01).layer_problems
    qwen = dict(LLAMA, sliding_window=32768, use_sliding_window=False)
    assert not layer_problems(qwen)
    gemma = dict(LLAMA, layer_types=["sliding_attention", "full_attention"])
    assert "sliding_attention" in layer_problems(gemma)[0]
    assert not layer_problems(LLAMA)


def test_bias_zero_point_follows_the_layout():
    """The zero-point is the bias rotated as the model rotates it."""
    rng = np.random.default_rng(1)
    b = rng.standard_normal((2, 16)).astype(np.float32)
    for g in (RotaryGeometry(1e4), RotaryGeometry(1e4, 8, INTERLEAVED)):
        mu = PerChannelKV.rope_averaged_bias(b, 1e4, 16, 3, 7, g)
        want = g.rotate(np.repeat(b[:, None, :], 7, 1), np.arange(3, 10)).mean(1)
        np.testing.assert_allclose(mu, want, rtol=1e-5, atol=1e-6)


def test_bias_mode_round_trips_with_a_partial_interleaved_geometry():
    rng = np.random.default_rng(2)
    H, D, S = 2, 32, 40
    bias = rng.standard_normal((H, D)).astype(np.float32)
    g = RotaryGeometry(1e4, 16, INTERLEAVED)
    q = PerChannelKV(
        head_dim=D,
        n_heads=H,
        nf4_asym=True,
        zero_point="bias",
        rope_theta=1e4,
        k_bias=bias,
        rope=g,
    )
    k = g.rotate(np.broadcast_to(bias[:, None, :], (H, S, D)), np.arange(S))
    k = (k + 0.1 * rng.standard_normal((H, S, D))).astype(np.float32)[None]
    c = q.compress(k)
    rec = q.decompress(c)
    assert np.linalg.norm(rec - k) / np.linalg.norm(k) < 0.2
    # the decoder rebuilds the zero-point from the geometry: a quantizer that
    # assumes the default layout decodes the same codes differently
    other = PerChannelKV(
        head_dim=D,
        n_heads=H,
        nf4_asym=True,
        zero_point="bias",
        rope_theta=1e4,
        k_bias=bias,
    )
    assert not np.allclose(other.decompress(c), rec)


# ------------------------------------------------------------------ #
# Against Hugging Face's own rotary code                              #
# ------------------------------------------------------------------ #


def _hf_rotate_llama(cfg_dict, x, positions):
    torch = pytest.importorskip("torch")
    llama = pytest.importorskip("transformers.models.llama.modeling_llama")
    from transformers import LlamaConfig

    cfg = LlamaConfig(**cfg_dict)
    emb = llama.LlamaRotaryEmbedding(config=cfg)
    t = torch.from_numpy(x[None, None].astype(np.float32))  # (1, 1, S, D)
    pos = torch.from_numpy(np.asarray(positions)[None].astype(np.int64))
    cos, sin = emb(t, pos)
    k = llama.apply_rotary_pos_emb(t, t, cos, sin)[1]
    return k[0, 0].numpy()


@pytest.mark.parametrize("scaled", [False, True])
def test_rotation_matches_hf_llama(scaled):
    cfg = dict(LLAMA, head_dim=64, hidden_size=2048)
    if scaled:
        cfg["rope_scaling"] = {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        }
        cfg["max_position_embeddings"] = 131072
    x = np.random.default_rng(3).standard_normal((50, 64)).astype(np.float32)
    pos = np.arange(1000, 1050)
    want = _hf_rotate_llama(cfg, x, pos)
    g, _ = RotaryGeometry.from_config(cfg)
    # transformers computes the angles in float32 (about 1e-4 off at position
    # 1000); a wrong channel pairing would be off by order 1
    np.testing.assert_allclose(g.rotate(x, pos), want, rtol=1e-3, atol=1e-3)


def test_interleaved_rotation_matches_hf_gptj():
    torch = pytest.importorskip("torch")
    gptj = pytest.importorskip("transformers.models.gptj.modeling_gptj")
    rotary = 16
    x = np.random.default_rng(4).standard_normal((20, 32)).astype(np.float32)
    pos = np.arange(20)
    sincos = gptj.create_sinusoidal_positions(64, rotary)[torch.from_numpy(pos)]
    sin, cos = torch.split(sincos[None], rotary // 2, dim=-1)
    t = torch.from_numpy(x[None, :, None, :rotary])  # (B, S, H, rotary)
    want = x.copy()
    want[:, :rotary] = gptj.apply_rotary_pos_emb(t, sin, cos)[0, :, 0].numpy()
    g, _ = RotaryGeometry.from_config(
        {"model_type": "gptj", "head_dim": 32, "rotary_dim": rotary, "rope_theta": 1e4}
    )
    assert g.layout == INTERLEAVED
    np.testing.assert_allclose(g.rotate(x, pos), want, rtol=1e-4, atol=1e-4)


def test_hf_cache_refuses_unequal_key_and_value_heads():
    torch = pytest.importorskip("torch")
    hf_cache = pytest.importorskip("turboquant_pro.hf_cache")
    if not hf_cache._HAS_TRANSFORMERS:
        pytest.skip("transformers not installed")
    layer = hf_cache.TurboQuantLayer(hot_window=4)
    with pytest.raises(UnsupportedArchitecture, match="latent"):
        layer.update(torch.randn(1, 4, 8, 192), torch.randn(1, 4, 8, 128))
    with pytest.raises(UnsupportedArchitecture, match="sliding"):
        hf_cache.TurboQuantCache(
            config=dict(LLAMA, sliding_window=4096, max_position_embeddings=32768)
        )
    hf_cache.TurboQuantCache(config=LLAMA)  # plain full attention is fine


def test_one_bit_weights_are_refused():
    torch = pytest.importorskip("torch")
    from turboquant_pro.model_compress import quantize_weight_rows

    with pytest.raises(ValueError, match="bits"):
        quantize_weight_rows(torch.randn(4, 4), 1)


def test_partial_rotary_k_rows_protect_rotated_channels_only():
    from turboquant_pro.model_compress import rope_protected_rows

    inv = RotaryGeometry(1e4, 32).pair_inv_freq(80)  # Phi-2: 32 of 80 rotate
    mask = rope_protected_rows(160, 80, inv, 0.25, rotary_dim=32)
    head = mask[:80]
    assert not head[32:].any(), "unrotated channels must not be protected"
    # the 4 slowest of 16 frequencies, both channels of each pair
    assert list(head.nonzero()[0]) == [12, 13, 14, 15, 28, 29, 30, 31]
    np.testing.assert_array_equal(mask[80:], head)


# Excerpts of published config.json files (Hugging Face Hub, read 2026-12-21).
GEMMA3_27B = {
    "model_type": "gemma3",
    "vision_config": {"model_type": "siglip_vision_model"},
    "text_config": {
        "model_type": "gemma3_text",
        "head_dim": 128,
        "hidden_size": 5376,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_hidden_layers": 62,
        "query_pre_attn_scalar": 168,
        "sliding_window": 1024,
        "rope_theta": 1000000.0,
        "rope_scaling": {"factor": 8.0, "rope_type": "linear"},
        "max_position_embeddings": 131072,
    },
}


def test_a_real_multimodal_config_reads_its_text_config():
    cfg = AutoConfig.from_dict(GEMMA3_27B)
    assert (cfg.head_dim, cfg.n_kv_heads, cfg.n_layers) == (128, 16, 62)
    assert cfg.rope_theta == 1e6 and cfg.model_name == "gemma3_text"
    base = RotaryGeometry(1e6).pair_inv_freq(128)
    np.testing.assert_allclose(cfg.rope_geometry.pair_inv_freq(128), base / 8)
    assert any("1024" in p for p in cfg.layer_problems)
    assert cfg.summary()["layer_problems"]


@pytest.mark.parametrize(
    "name, rotary, scaled, sliding",
    [
        ("llama-3.1-8b", 128, True, False),
        ("qwen3-8b", 128, False, False),
        ("phi-2", 32, False, False),
        ("mistral-7b", 128, False, True),
        ("gemma-2-9b", 256, False, True),
    ],
)
def test_registry_carries_the_published_geometry(name, rotary, scaled, sliding):
    cfg = AutoConfig.from_pretrained(name)
    assert cfg.rope_geometry.rotary(cfg.head_dim) == rotary
    assert (cfg.rope_geometry.inv_freq is not None) == scaled
    assert bool(cfg.layer_problems) == sliding
