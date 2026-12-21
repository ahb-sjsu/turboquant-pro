"""auto_compress, best_compression_at_recall and `tqp plan embeddings` at the
dimensions people use (issues #355, #356): no crash at 1536-d or 3072-d, PCA
fitted on rows held out of the evaluation, selection on the declared target,
and a plan that fails when its recipe misses the target."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from turboquant_pro.agent_tools import best_compression_at_recall
from turboquant_pro.auto_compress import (
    auto_compress,
    select_candidate,
    split_eval_fit,
)
from turboquant_pro.cli import main


def _low_rank(n, dim, rank=64, seed=0):
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((rank, dim)).astype(np.float32)
    x = rng.standard_normal((n, rank)).astype(np.float32) @ basis
    return x + 0.01 * rng.standard_normal((n, dim)).astype(np.float32)


@pytest.mark.parametrize("dim", [1536, 3072])
def test_large_dims_do_not_crash(dim):
    x = _low_rank(1300, dim)
    r = auto_compress(
        x, target="recall@10 >= 0.5", sample_size=300, bit_widths=[3], verbose=False
    )
    assert r.config["recall@10"] >= 0.0
    # 1,000 fitting rows: PCA to more than 1,000 dimensions cannot be fitted
    # and is reported, not raised.
    assert r.skipped
    for sk in r.skipped:
        assert sk["pca_dim"] > 1000 and "fitting rows" in sk["reason"]
    tried = {c["pca_dim"] for c in r.candidates}
    assert not tried & {sk["pca_dim"] for sk in r.skipped}
    assert r.fit_overlaps_eval is False


def test_agent_tool_at_1536():
    x = _low_rank(1300, 1536)
    out = best_compression_at_recall(
        x, k=10, min_recall=0.5, sample_size=300, bit_widths=[3]
    )
    assert out["tool"] == "best_compression_at_recall"
    assert out["eval_rows"] == 300 and out["fit_overlaps_eval"] is False
    json.dumps(out)  # JSON-serializable


def test_evaluation_rows_are_held_out_of_the_fit():
    ev, fit, overlaps = split_eval_fit(1000, 300, np.random.default_rng(0))
    assert len(ev) == 300 and len(fit) == 700 and not overlaps
    assert not set(ev.tolist()) & set(fit.tolist())
    ev, fit, overlaps = split_eval_fit(200, 300, np.random.default_rng(0))
    assert overlaps and len(ev) == len(fit) == 200


def test_default_target_is_recall_and_cosine_warns():
    x = _low_rank(300, 64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = auto_compress(x, sample_size=150, bit_widths=[3], verbose=False)
    assert r.target.startswith("recall@10")
    with pytest.warns(UserWarning, match="cosine"):
        auto_compress(
            x, target="cosine > 0.9", sample_size=150, bit_widths=[3], verbose=False
        )


def _c(label, ratio, recall, cos):
    return {"label": label, "ratio": ratio, "recall@10": recall, "mean_cosine": cos}


def test_selection_uses_the_target_metric_not_cosine():
    cands = [
        _c("small-high-cos", 30.0, 0.70, 0.999),
        _c("mid", 20.0, 0.95, 0.90),
        _c("big", 8.0, 0.99, 0.95),
    ]
    best, met = select_candidate(cands, "recall@10 >= 0.9")
    assert met and best["label"] == "mid"  # most compressed meeting recall
    best, met = select_candidate(cands, "ratio > 10")
    assert met and best["label"] == "mid"  # best recall at the ratio
    best, met = select_candidate(cands, "recall@10 >= 0.999")
    assert not met and best["label"] == "big"  # best on recall, flagged


def _save(tmp_path, n=400, dim=64):
    p = tmp_path / "emb.npy"
    np.save(p, _low_rank(n, dim))
    return str(p)


def test_plan_fails_when_the_target_is_missed(capsys, tmp_path):
    p = _save(tmp_path)
    rc = main(
        [
            "plan",
            "embeddings",
            "--embeddings",
            p,
            "--sample",
            "200",
            "--target",
            "recall@10 >= 1.01",
        ]
    )
    doc = json.loads(capsys.readouterr().out)
    assert rc == 1 and doc["passed"] is False and doc["met_target"] is False
    assert any("meets the target" in f for f in doc["risk_flags"])


def test_plan_under_a_budget_selects_on_recall(capsys, tmp_path):
    p = _save(tmp_path)
    rc = main(
        [
            "plan",
            "embeddings",
            "--embeddings",
            p,
            "--sample",
            "200",
            "--target",
            "recall@10 >= 0.0",
            "--max-bytes-per-vector",
            "64",
        ]
    )
    doc = json.loads(capsys.readouterr().out)
    eligible = [a for a in doc["alternatives"] if a["bytes_per_vector"] <= 64]
    assert doc["met_target"] is True
    # Everything eligible meets recall >= 0: the most compressed is chosen.
    assert doc["recommended"]["ratio"] == max(a["ratio"] for a in eligible)
    assert rc in (0, 1)  # 1 only if the rank certificate is vacuous here
    if rc == 0:
        assert doc["passed"] is True


def test_plan_passes_on_an_easy_target(capsys, tmp_path):
    p = _save(tmp_path, n=1200)
    rc = main(
        [
            "plan",
            "embeddings",
            "--embeddings",
            p,
            "--sample",
            "400",
            "--target",
            "recall@10 >= 0.0",
        ]
    )
    doc = json.loads(capsys.readouterr().out)
    assert doc["met_target"] is True
    assert rc == (0 if doc["passed"] else 1)
    vacuous = doc["certificate_preview"].get("vacuous")
    assert doc["passed"] is (not vacuous)


def test_plan_fails_closed_when_the_preview_raises(capsys, tmp_path, monkeypatch):
    import turboquant_pro.cli as cli

    def boom(*a, **k):
        raise RuntimeError("preview broke")

    monkeypatch.setattr(cli, "_preview_certificate", boom)
    p = _save(tmp_path)
    rc = main(
        [
            "plan",
            "embeddings",
            "--embeddings",
            p,
            "--sample",
            "200",
            "--target",
            "recall@10 >= 0.0",
        ]
    )
    doc = json.loads(capsys.readouterr().out)
    assert rc == 1 and doc["passed"] is False
    assert "error" in doc["certificate_preview"]


def test_autotune_fits_on_rows_it_does_not_evaluate():
    from turboquant_pro.autotune import evaluate_config

    x = _low_rank(600, 128)
    r = evaluate_config(x, pca_dim=64, bits=3, n_queries=50, top_k=10, corpus_size=600)
    assert 0.0 <= r.recall_at_k <= 1.0
    with pytest.raises(ValueError, match="fitting rows"):
        evaluate_config(
            x[:200], pca_dim=128, bits=3, n_queries=50, top_k=10, corpus_size=200
        )
