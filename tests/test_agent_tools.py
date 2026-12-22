"""The README's agent tools and the ``turboquant-pro`` autotune entry point,
tested on what they claim (issue #376: neither had a test)."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import sys

import numpy as np
import pytest

from turboquant_pro import agent_tools as AT
from turboquant_pro import autotune as AU
from turboquant_pro.a2_probe import probe_quotient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _low_rank(n=1500, dim=96, rank=12, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, rank)) @ rng.standard_normal((rank, dim))
    return (x + 0.01 * rng.standard_normal((n, dim))).astype(np.float32)


# --------------------------------------------------------------------------- #
# agent_tools                                                                  #
# --------------------------------------------------------------------------- #


def test_best_compression_accepts_on_recall_and_says_so():
    out = AT.best_compression_at_recall(_low_rank(), k=10, min_recall=0.9)
    json.dumps(out)  # the tool's result is JSON
    assert out["meets_target"] is True
    assert out["achieved_recall_at_k"] >= 0.9
    assert out["compression_ratio"] > 1.0
    assert out["config"]["bits"] in (2, 3, 4)
    assert out["target"] == "recall@10 >= 0.9"


def test_best_compression_reports_an_unreachable_target_as_unmet():
    out = AT.best_compression_at_recall(
        np.random.default_rng(1).standard_normal((600, 64)).astype(np.float32),
        k=10,
        min_recall=1.0,
        bit_widths=[2],
    )
    if out["meets_target"]:  # 2-bit codes reproducing every neighbour exactly
        assert out["achieved_recall_at_k"] == 1.0
    else:
        assert out["achieved_recall_at_k"] is None or out["achieved_recall_at_k"] < 1


def test_certify_ranking_certifies_the_identity_and_not_noise():
    x = _low_rank(n=400)
    same = AT.certify_ranking(x, x.copy())
    assert same["vacuous"] is False and same["verdict"].startswith("certified")
    noise = np.random.default_rng(3).standard_normal(x.shape).astype(np.float32)
    lost = AT.certify_ranking(x, noise)
    assert lost["vacuous"] is True and lost["verdict"].startswith("vacuous")
    slight = AT.certify_ranking(x, x + 0.01 * noise)
    assert slight["spearman_floor"] <= same["spearman_floor"]
    with pytest.raises(ValueError, match="same shape"):
        AT.certify_ranking(x, x[:, :-1])


@pytest.mark.parametrize("consumer", ["attention_logits", "l2", "cosine"])
def test_key_recommendation_runs_on_the_declared_consumer(consumer):
    """It probed attention logits whatever ``consumer`` said, while its verdict
    named the declared consumer."""
    rng = np.random.default_rng(0)
    keys = rng.standard_normal((512, 64)) * 0.5 + rng.normal(0, 4, 64)
    got = AT.recommend_kv_key_quantizer(keys, consumer=consumer)
    want = probe_quotient(keys, consumer=consumer).as_dict()
    for name in ("spearman_polar", "spearman_per_channel", "recommendation"):
        assert got[name] == want[name], name
    assert got["consumer"] == consumer and consumer in got["verdict"]


def test_keys_with_a_shared_offset_get_the_per_channel_quantizer():
    rng = np.random.default_rng(0)
    keys = rng.standard_normal((512, 64)) * 0.5 + rng.normal(0, 4, 64)
    assert AT.recommend_kv_key_quantizer(keys)["recommendation"] == "per_channel"


def test_list_tools_describes_the_functions_and_matches_the_manifest():
    tools = AT.list_tools()
    for t in tools:
        fn = getattr(AT, t["name"])
        params = inspect.signature(fn).parameters
        assert set(t["parameters"]["properties"]) <= set(params), t["name"]
        assert set(t["parameters"].get("required", [])) <= set(params), t["name"]
        for name, prop in t["parameters"]["properties"].items():
            if "default" in prop:  # the advertised default is the real one
                assert prop["default"] == params[name].default, (t["name"], name)
    with open(os.path.join(ROOT, "examples", "agentic", "tool_manifest.json")) as f:
        manifest = json.load(f)
    assert manifest["tools"] == tools  # the shipped manifest is regenerated


# --------------------------------------------------------------------------- #
# autotune                                                                     #
# --------------------------------------------------------------------------- #


def _recall_reference(original, reconstructed, n_queries, k):
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
    q = unit(original[:n_queries])
    exact = np.argsort(-(q @ unit(original[n_queries:]).T), axis=1)[:, :k]
    approx = np.argsort(-(q @ unit(reconstructed[n_queries:]).T), axis=1)[:, :k]
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(exact, approx)])


def test_recall_at_k_is_the_neighbour_overlap():
    x = _low_rank(n=500)
    assert AU.compute_recall_at_k(x, x, 50, 10) == 1.0
    rng = np.random.default_rng(5)
    noisy = x + 0.5 * rng.standard_normal(x.shape).astype(np.float32)
    got = AU.compute_recall_at_k(x, noisy, 50, 10)
    assert 0.0 < got < 1.0
    assert got == pytest.approx(_recall_reference(x, noisy, 50, 10))
    # the query rows are not in the searched corpus: garbling them changes nothing
    garbled = noisy.copy()
    garbled[:50] = 0.0
    assert AU.compute_recall_at_k(x, garbled, 50, 10) == got


def _result(ratio, recall):
    required = {
        f.name: 0
        for f in dataclasses.fields(AU.TuneResult)
        if f.default is dataclasses.MISSING
    }
    return AU.TuneResult(
        **{**required, "compression_ratio": ratio, "recall_at_k": recall}
    )


def test_pareto_drops_a_config_beaten_on_both_axes():
    a, b, c = _result(2.0, 0.90), _result(4.0, 0.95), _result(8.0, 0.80)
    pareto = AU.find_pareto_optimal([a, b, c])
    assert pareto == [b, c]  # a compresses less and recalls less than b
    assert not a.pareto_optimal and b.pareto_optimal and c.pareto_optimal
    assert AU.recommend([a, b, c], 0.9) is b


def test_run_autotune_and_the_console_script(monkeypatch, tmp_path, capsys):
    x = _low_rank(n=1200, dim=64)
    monkeypatch.setattr(
        AU, "sample_embeddings", lambda dsn, table, column, n: (x, 10_000, 64)
    )
    out = tmp_path / "tune.json"
    report = AU.run_autotune(
        "dbname=fake",
        pca_dims=[16, 32],
        bit_widths=[3, 4],
        min_recall=0.5,
        n_queries=50,
        top_k=10,
        output=str(out),
    )
    assert len(report.results) == 4
    rec = report.recommended
    assert rec is not None and rec.recall_at_k >= 0.5
    assert rec.compression_ratio == max(
        r.compression_ratio for r in report.results if r.recall_at_k >= 0.5
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["recommended"]["pca_dim"] == rec.pca_dim
    # the console script `turboquant-pro` routes to the same sweep
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "turboquant-pro",
            "--source",
            "dbname=fake",
            "--pca-dims",
            "16",
            "--bits",
            "4",
            "--queries",
            "50",
        ],
    )
    AU.main()
    assert "AUTOTUNE RESULTS" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["turboquant-pro"])
    with pytest.raises(SystemExit) as e:  # --source is required
        AU.main()
    assert e.value.code == 2
