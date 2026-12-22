"""Issue #366: the weight pipeline says what it covers, refuses what it does
not, and binds packed weights to the checkpoint they were encoded from."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from turboquant_pro import weight_codec as C  # noqa: E402


def _llama():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


def _plan(model, bits=4):
    return {"bits": {n: bits for n in C.linear_modules(model)}}


def test_a_llama_is_fully_covered():
    cov = C.coverage(_llama())
    assert cov["fraction"] == 1.0 and cov["uncovered"] == []


def test_fused_projections_are_reported_and_refused():
    """The issue's repro: Phi-3 fuses qkv and gate/up into one matrix each."""
    phi = transformers.Phi3ForCausalLM(
        transformers.Phi3Config(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            vocab_size=1000,
            pad_token_id=0,
        )
    )
    cov = C.coverage(phi)
    assert cov["fraction"] < 0.5
    assert "self_attn.qkv_proj" in cov["uncovered"]
    assert "mlp.gate_up_proj" in cov["uncovered"]
    with pytest.raises(ValueError, match="qkv_proj"):
        C.encode_model(phi, _plan(phi), None, "rtn")
    # opting in leaves them in full precision, as reported
    summary = C.encode_model(phi, _plan(phi), None, "rtn", allow_partial=True)
    assert summary["coverage"]["fraction"] == cov["fraction"]


def test_mixture_of_experts_is_refused():
    cfg = transformers.Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
    )
    moe = transformers.Qwen2MoeForCausalLM(cfg)
    cov = C.coverage(moe)
    assert cov["uncovered"] and cov["fraction"] < 1.0
    with pytest.raises(ValueError, match="not covered"):
        C.encode_model(moe, _plan(moe), None, "rtn")


def test_a_model_without_decoder_layers_is_refused_by_name():
    with pytest.raises(ValueError, match="cannot find the decoder layers"):
        C.linear_modules(torch.nn.Linear(4, 4))


def test_packed_weights_refuse_another_checkpoint():
    base = _llama()
    plan = _plan(base)
    summary = C.encode_model(base, plan, None, "rtn")
    fp = summary["base_fingerprint"]["sha256"]
    assert summary["base_fingerprint"]["method"] == C.FINGERPRINT
    packed = summary["packed"]

    C.apply_packed(_llama(), packed, fingerprint=fp)  # the same base: fine

    tuned = _llama()
    with torch.no_grad():
        tuned.model.layers[0].mlp.up_proj.weight.add_(0.01)  # a "fine-tune"
    with pytest.raises(ValueError, match="different checkpoint"):
        C.apply_packed(tuned, packed, fingerprint=fp)


def test_the_fingerprint_ignores_the_load_dtype():
    a = C.checkpoint_fingerprint(C.linear_modules(_llama().to(torch.bfloat16)))
    b = C.checkpoint_fingerprint(C.linear_modules(_llama().to(torch.float32)))
    assert a == b
