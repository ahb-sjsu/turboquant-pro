"""
Basic TurboQuant Pro usage: compress a KV cache and check it the way attention
reads it.

Keys take the per-channel path (asymmetric NF4, 2% outliers, as
``TurboQuantKVCache.robust()`` uses); values take PolarQuant (``TurboQuantKV``).
Quality is checked on what attention computes from the cache: the softmax over
``q . k`` (KL divergence and top-k agreement against fp32) and the attention
output. Reconstruction cosine is not used: PolarQuant keys can read 0.995 cosine
while a model's perplexity explodes (docs/KV_KEYS_FINDING.md).
"""

import numpy as np

from turboquant_pro import PerChannelKV, TurboQuantKV

B, H, S, D = 1, 8, 1024, 128
rng = np.random.default_rng(42)

# Toy keys built with the property docs/KV_KEYS_FINDING.md names for real keys:
# they sit in a narrow cone, a large shared per-channel component (a few channels
# much larger) plus a small token-varying part. The shared part shifts every
# logit of a query equally and cancels in the softmax; the ranking rides on the
# small part. A toy shows the mechanism; it measures no model. On keys without
# the cone (Gaussian keys with a few scaled channels, say) PolarQuant can match
# or beat per-channel; for a real model, measure the choice on its own keys with
# turboquant_pro.a2_probe.recommend_key_quantizer.
shared = rng.normal(0, 2.0, D).astype(np.float32)
shared[rng.choice(D, 6, replace=False)] *= 8.0
keys = (shared + 0.5 * rng.standard_normal((B, H, S, D))).astype(np.float32)
values = rng.standard_normal((B, H, S, D)).astype(np.float32)
queries = rng.standard_normal((B, H, 16, D)).astype(np.float32)

k_codec = PerChannelKV(head_dim=D, n_heads=H, bits=4, nf4_asym=True, outlier_frac=0.02)
v_codec = TurboQuantKV(head_dim=D, n_heads=H, bits=3, use_gpu=False, seed=0)
k_polar = TurboQuantKV(head_dim=D, n_heads=H, bits=4, use_gpu=False, seed=1)

ck = k_codec.compress(keys, packed=True)
cv = v_codec.compress(values, packed=True)
print(f"fp16 K+V:   {2 * keys.size * 2 / 1e6:.2f} MB")
print(f"compressed: {(ck.nbytes() + cv.nbytes()) / 1e6:.2f} MB")


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def attention_check(name, k_hat, v_hat, top=10):
    p = softmax(queries @ keys.swapaxes(-1, -2) / np.sqrt(D))
    q = softmax(queries @ k_hat.swapaxes(-1, -2) / np.sqrt(D))
    kl = np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)), axis=-1).mean()
    tp = np.argsort(-p, axis=-1)[..., :top]
    tq = np.argsort(-q, axis=-1)[..., :top]
    agree = np.mean(
        [
            len(set(a) & set(b)) / top
            for a, b in zip(tp.reshape(-1, top), tq.reshape(-1, top))
        ]
    )
    out, out_hat = p @ values, q @ v_hat
    rel = np.linalg.norm(out - out_hat) / np.linalg.norm(out)
    print(f"{name:26s} KL {kl:.4f}  top-{top} {agree:.2f}  output error {rel:.3f}")


v_hat = v_codec.decompress(cv)
attention_check("per-channel keys (4-bit)", k_codec.decompress(ck), v_hat)
attention_check(
    "PolarQuant keys (4-bit)", k_polar.decompress(k_polar.compress(keys)), v_hat
)

# What a full model's cache would take, counted for TurboQuantKV's layout.
est = TurboQuantKV.estimate_memory(
    n_layers=36, n_kv_heads=16, head_dim=256, seq_len=8192, bits=3, bit_packed=True
)
print("\n36 layers x 16 KV heads x 256-d @ 8K context (3-bit, bit-packed):")
print(f"  original:   {est['original_gb']:.3f} GB")
print(f"  compressed: {est['compressed_gb']:.3f} GB ({est['ratio']:.1f}x)")
