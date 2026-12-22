#!/usr/bin/env python3
"""Issue #365: the shipped ``TurboQuantCache`` against fp16 on LongBench qasper.

All three arms run the published harness, ``benchmarks/tq_zp_lb_shard.py``,
unchanged: the same prompts, truncation, chat template, greedy decoding and
Volta attention settings. Only the KV cache differs.

  fp16     ``NOQUANT=1``: the plain ``DynamicCache``.
  recipe   ``CODEBOOK=nf4a``: the configuration behind the published LongBench
           numbers (4-bit keys in 32-token groups, 2% outliers, 4 sink
           tokens, 128-token hot window, uniform 4-bit values, the prefill
           quantized once).
  shipped  ``NOQUANT=1``, and every ``generate`` call gets
           ``TurboQuantCache(config=model.config)`` with its defaults
           (512-token hot window, 256-token spill blocks, asym-NF4 keys with
           per-block statistics and 2% outliers, PolarQuant 4-bit values).
           ``enable_turboquant_cache(model)`` runs first, so the documented
           one-liner's model check runs too.

The shipped cache decodes every spilled block on the host at every update.
For 200 long prompts that takes days, so with ``MEMO=1`` (the default) a
layer keeps each block's decoded tensors after their first decode. Decoding
is a pure function of the stored block, so attention sees the same inputs.
``--check-memo`` checks that (check MC1 of ``REGISTRATION.md``, as amended on
2026-12-22): at every call of the prefill and of 8 greedy steps, the keys and
values the memo returns must be bit for bit those the shipped ``_full``
returns for the same cache. It also reports, ungated, how far the logits move
between a run with the memo off and one with it on, and between two runs with
it on.

Environment: ``ARM`` (fp16 | recipe | shipped), ``MODEL``, ``MODEL_KEY``,
``MAXLEN``, ``TAG``, ``OUTROOT``, ``LBROOT``, ``DATADIR``; see
``REGISTRATION.md`` and ``config.json`` for the registered values.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

ARM = os.environ.get("ARM", "fp16")
if ARM not in ("fp16", "recipe", "shipped"):
    raise SystemExit(f"ARM must be fp16, recipe or shipped, not {ARM!r}")
if ARM == "recipe":
    os.environ.update(
        CODEBOOK="nf4a",
        NOQUANT="0",
        KEY_BITS="4",
        VAL_BITS="4",
        GROUP="32",
        HOT="128",
        SINK="4",
        OUTLIER_FRAC="0.02",
        PREROPE="0",
    )
else:
    os.environ["NOQUANT"] = "1"
os.environ.setdefault("DATASETS", "qasper")
os.environ.setdefault("CHAT", "1")
os.environ.setdefault("SHARD_ID", "0")
os.environ.setdefault("NUM_SHARDS", "1")
os.environ.setdefault("TAG", f"kv365_{ARM}")
MEMO = int(os.environ.get("MEMO", "1"))

import torch  # noqa: E402
import tq_zp_lb_shard as h  # noqa: E402  (reads the environment on import)

STATS: list[dict] = []


def _memo_full(self):
    """``TurboQuantLayer._full`` with each spilled block decoded once."""
    if not self._cold_keys:
        return self._hot_keys, self._hot_values
    if not _MEMO_ON[0]:
        return _ORIG_FULL(self)
    memo = self.__dict__.setdefault("_kv365_memo", {})
    live, keys, values = set(), [], []
    for rk, rv in zip(self._cold_keys, self._cold_values):
        slot = (id(rk), id(rv))
        live.add(slot)
        hit = memo.get(slot)
        if hit is None or hit[0] is not rk or hit[1] is not rv:
            hit = (rk, rv, self._decode(self._kq, rk), self._decode(self._vq, rv))
            memo[slot] = hit
        keys.append(hit[2])
        values.append(hit[3])
    for slot in [s for s in memo if s not in live]:
        del memo[slot]
    keys.append(self._hot_keys)
    values.append(self._hot_values)
    return torch.cat(keys, dim=-2), torch.cat(values, dim=-2)


def _cache_bytes(cache) -> dict:
    """Stored bytes of a finished cache: spilled blocks + the fp16 hot window."""
    cold = hot = seq = cold_tokens = 0
    for layer in cache.layers:
        if not getattr(layer, "is_initialized", False):
            continue
        cold += sum(r.nbytes() for r in layer._cold_keys)
        cold += sum(r.nbytes() for r in layer._cold_values)
        hot += layer._hot_keys.numel() * layer._hot_keys.element_size()
        hot += layer._hot_values.numel() * layer._hot_values.element_size()
        cold_tokens = sum(layer._cold_lengths)
        seq = layer.get_seq_length()
        b, heads, _, d = layer._hot_keys.shape
    n_layers = sum(1 for la in cache.layers if getattr(la, "is_initialized", False))
    fp16 = n_layers * 2 * b * heads * seq * d * 2 if n_layers else 0
    return {
        "seq_len": seq,
        "cold_tokens": cold_tokens,
        "cold_bytes": cold,
        "hot_bytes": hot,
        "fp16_bytes": fp16,
    }


if ARM == "shipped":
    from turboquant_pro import hf_cache
    from turboquant_pro.hf_cache import TurboQuantCache, enable_turboquant_cache

    print(f"[kv365] turboquant_pro from {hf_cache.__file__}", flush=True)
    _ORIG_FULL = hf_cache.TurboQuantLayer._full
    _MEMO_ON = [bool(MEMO)]
    hf_cache.TurboQuantLayer._full = _memo_full

    _orig_from_pretrained = h.AutoModelForCausalLM.from_pretrained

    def _from_pretrained(*args, **kwargs):
        model = _orig_from_pretrained(*args, **kwargs)
        enable_turboquant_cache(model)  # refuses, by name, a model it cannot serve
        patched = model.generate

        def generate(*gargs, **gkwargs):
            cache = TurboQuantCache(config=model.config)
            gkwargs["past_key_values"] = cache
            t0 = time.time()
            out = patched(*gargs, **gkwargs)
            STATS.append({"n": len(STATS), "s": round(time.time() - t0, 2)})
            STATS[-1].update(_cache_bytes(cache))
            with open(f"{h.OUT}/bytes.jsonl", "a") as f:
                f.write(json.dumps(STATS[-1]) + "\n")
            return out

        model.generate = generate
        return model

    class _Auto:
        from_pretrained = staticmethod(_from_pretrained)

    h.AutoModelForCausalLM = _Auto


def _greedy(model, ids, steps: int):
    """Prefill + ``steps`` greedy steps on a fresh shipped cache: logits, tokens, cache."""
    cache = TurboQuantCache(config=model.config)
    logits, tokens, x = [], [], ids
    with torch.no_grad():
        for _ in range(steps + 1):
            out = model(input_ids=x, past_key_values=cache, use_cache=True)
            last = out.logits[:, -1, :].float().cpu()
            logits.append(last)
            x = last.argmax(-1, keepdim=True).cuda()
            tokens.append(int(x))
    return logits, tokens, cache


def _max_diff(a: list, b: list) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


def check_memo(n_questions: int = 3, steps: int = 8) -> bool:
    """MC1 (amended 2026-12-22): the memo returns the shipped ``_full``'s K/V bit for bit."""
    if ARM != "shipped":
        raise SystemExit("--check-memo needs ARM=shipped")
    calls = {"n": 0, "different": 0}

    def both(self):
        _MEMO_ON[0] = True
        km, vm = _memo_full(self)
        ko, vo = _ORIG_FULL(self)
        calls["n"] += 1
        if not (torch.equal(km, ko) and torch.equal(vm, vo)):
            calls["different"] += 1
        return km, vm

    model = (
        _orig_from_pretrained(
            h.MODEL,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        .cuda()
        .eval()
    )
    tok = h.AutoTokenizer.from_pretrained(h.MODEL, use_fast=True)
    d2p = json.load(open(f"{h.LBROOT}/config/dataset2prompt.json"))
    data = h.load_jsonl(f"{h.DATADIR}/qasper.jsonl")[:n_questions]
    ok = True
    for qi, o in enumerate(data):
        prompt = d2p["qasper"].format(**o)
        tp = tok(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if len(tp) > h.MAXLEN:
            half = h.MAXLEN // 2
            prompt = tok.decode(tp[:half], skip_special_tokens=True) + tok.decode(
                tp[-half:], skip_special_tokens=True
            )
        prompt = h.build_chat(tok, prompt)
        ids = tok(prompt, return_tensors="pt").input_ids.cuda()
        # Gated: the memo's K/V against the shipped _full's, at every call of one run.
        calls.update(n=0, different=0)
        hf_cache.TurboQuantLayer._full = both
        try:
            both_logits, both_tokens, cache = _greedy(model, ids, steps)
        finally:
            hf_cache.TurboQuantLayer._full = _memo_full
        cold = sum(cache.layers[0]._cold_lengths)
        same = calls["n"] > 0 and calls["different"] == 0
        # Reported, not gated: how far the logits move between runs.
        _MEMO_ON[0] = False
        off_logits, off_tokens, _ = _greedy(model, ids, steps)
        _MEMO_ON[0] = True
        on_logits, on_tokens, _ = _greedy(model, ids, steps)
        print(
            f"[MC1] q{qi} prompt {ids.shape[1]} tokens, {cold} spilled: K/V "
            f"{'EQUAL' if same else 'DIFFERENT'} at {calls['n'] - calls['different']} "
            f"of {calls['n']} calls; logits max|diff| memo off vs on "
            f"{_max_diff(off_logits, on_logits):.3g}, on vs on "
            f"{_max_diff(both_logits, on_logits):.3g}; tokens "
            f"{'same' if off_tokens == on_tokens == both_tokens else 'differ'} "
            f"over {steps + 1} steps",
            flush=True,
        )
        ok &= same and cold > 0
    _MEMO_ON[0] = bool(MEMO)
    print(f"MC1 {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    if "--check-memo" in sys.argv:
        sys.exit(0 if check_memo() else 1)
    print(f"[kv365] ARM={ARM} MEMO={MEMO} MAXLEN={h.MAXLEN} OUT={h.OUT}", flush=True)
    h.main()
