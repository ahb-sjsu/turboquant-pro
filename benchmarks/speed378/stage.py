#!/usr/bin/env python3
"""Stage the arms of the issue #378 benchmark and record what they are.

For every arm this writes, under ``ROOT/data/<arm>/``:

- ``corpus.npy``   float32 rows (L2-normalized on the cosine arms),
- ``queries.npy``  float32 queries, normalized the same way,
- ``gt.npy``       exact top-10 neighbours of every query, computed here,
- ``split.json``   the seeded split of the queries into a selection half and a
  report half (``config.json: split_seed``),
- ``meta.json``    metric, shape, and how well ``gt.npy`` agrees with the
  neighbours a dataset ships.

The three arms shared with the public comparison are read through its own
``benchmarks/rabitq_public/datasets.py``, so corpus, queries and normalization
are the ones that run used. ``--manifest`` writes the sha256 of every staged
file to ``DATA_MANIFEST.json`` beside this script.

Usage::

    python stage.py --root ROOT --src-ann DIR --src-real DIR [--arm NAME]
    python stage.py --root ROOT --manifest
    python stage.py --root ROOT --smoke        # synthetic fixture, never scored
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from common import CONFIG, K, arm_dir, write_json  # noqa: E402

SIFT_URL = "http://ann-benchmarks.com/sift-128-euclidean.hdf5"
GT_BLOCK = 50_000


def exact_topk(corpus, queries, metric: str, k: int = K) -> np.ndarray:
    """Exact top-k by blocks of the corpus. Cosine arms are normalized."""
    nq = len(queries)
    best_s = np.full((nq, k), -np.inf, np.float32)
    best_i = np.full((nq, k), -1, np.int64)
    qn = (queries * queries).sum(axis=1)[:, None]
    for start in range(0, len(corpus), GT_BLOCK):
        blk = np.asarray(corpus[start : start + GT_BLOCK], dtype=np.float32)
        s = queries @ blk.T
        if metric == "l2":
            s = 2.0 * s - (blk * blk).sum(axis=1)[None, :] - qn
        kk = min(k, s.shape[1])
        part = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
        cs = np.concatenate([best_s, np.take_along_axis(s, part, axis=1)], axis=1)
        ci = np.concatenate([best_i, part + start], axis=1)
        sel = np.argpartition(-cs, k - 1, axis=1)[:, :k]
        best_s = np.take_along_axis(cs, sel, axis=1)
        best_i = np.take_along_axis(ci, sel, axis=1)
    order = np.argsort(-best_s, axis=1, kind="stable")
    return np.take_along_axis(best_i, order, axis=1)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean([len(np.intersect1d(x[:K], y[:K])) / K for x, y in zip(a, b)]))


def finish(root, arm, corpus_shape, queries, gt, metric, extra) -> None:
    d = arm_dir(root, arm)
    np.save(os.path.join(d, "queries.npy"), np.ascontiguousarray(queries, np.float32))
    np.save(os.path.join(d, "gt.npy"), gt)
    perm = np.random.default_rng(CONFIG["split_seed"]).permutation(len(queries))
    half = len(queries) // 2
    write_json(
        os.path.join(d, "split.json"),
        {
            "selection": sorted(perm[:half].tolist()),
            "report": sorted(perm[half:].tolist()),
        },
    )
    write_json(
        os.path.join(d, "meta.json"),
        {
            "arm": arm,
            "metric": metric,
            "n": int(corpus_shape[0]),
            "dim": int(corpus_shape[1]),
            "queries": int(len(queries)),
            **extra,
        },
    )
    print("staged", arm, corpus_shape, len(queries), extra, flush=True)


def stage_shared(root: str, arm: str, src_ann: str, src_real: str) -> None:
    """An arm of the public comparison, through that run's dataset class."""
    from benchmarks.rabitq_public.datasets import SPECS, Dataset

    view = os.path.join(root, "src")
    os.makedirs(os.path.join(view, "gt"), exist_ok=True)
    for name, target in (("ann", src_ann), ("wiki1024", None), ("dbpedia3072", None)):
        link = os.path.join(view, name)
        target = target or os.path.join(src_real, name)
        if not os.path.islink(link) and not os.path.exists(link):
            os.symlink(target, link)
    ds = Dataset(arm, view)
    d = arm_dir(root, arm)
    os.makedirs(d, exist_ok=True)
    out = np.lib.format.open_memmap(
        os.path.join(d, "corpus.npy"), mode="w+", dtype=np.float32, shape=(ds.n, ds.dim)
    )
    for start, blk in ds.blocks():
        out[start : start + len(blk)] = blk
    out.flush()
    del out
    corpus = np.load(os.path.join(d, "corpus.npy"), mmap_mode="r")
    gt = exact_topk(corpus, ds.queries, "cosine")
    extra = {"source_kind": SPECS[arm].kind}
    if SPECS[arm].kind == "hdf5":  # the dataset ships neighbours: keep and compare
        provided = np.asarray(ds.gt[:, :K], dtype=np.int64)
        np.save(os.path.join(d, "gt_provided.npy"), provided)
        extra["provided_vs_exact_recall10"] = round(agreement(gt, provided), 5)
    finish(root, arm, (ds.n, ds.dim), ds.queries, gt, "cosine", extra)


def stage_sift(root: str, src_ann: str) -> None:
    import h5py

    path = os.path.join(src_ann, "sift-128-euclidean.hdf5")
    if not os.path.exists(path):
        path = os.path.join(root, "download", "sift-128-euclidean.hdf5")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".part"
            req = urllib.request.Request(SIFT_URL, headers={"User-Agent": "curl/8"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 24)
                    break
                except OSError as e:
                    print("download failed, retrying:", e, flush=True)
                    time.sleep(10 * (attempt + 1))
            else:
                raise SystemExit(f"could not download {SIFT_URL}")
            os.replace(tmp, path)
    arm = "sift-128-euclidean"
    d = arm_dir(root, arm)
    os.makedirs(d, exist_ok=True)
    with h5py.File(path, "r") as f:
        corpus = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        queries = np.ascontiguousarray(f["test"][:2000], dtype=np.float32)
        provided = np.asarray(f["neighbors"][:2000, :K], dtype=np.int64)
    np.save(os.path.join(d, "corpus.npy"), corpus)
    np.save(os.path.join(d, "gt_provided.npy"), provided)
    gt = exact_topk(corpus, queries, "l2")
    finish(
        root,
        arm,
        corpus.shape,
        queries,
        gt,
        "l2",
        {
            "source_kind": "hdf5",
            "source_sha256": file_sha(path),
            "provided_vs_exact_recall10": round(agreement(gt, provided), 5),
        },
    )


def stage_smoke(root: str) -> None:
    """A small synthetic arm for checking the harness. Never part of a result."""
    arm = CONFIG["smoke_arm"]
    rng = np.random.default_rng(1)
    centers = rng.standard_normal((64, 64)).astype(np.float32) * 2.0
    x = centers[rng.integers(0, 64, 30_400)] + rng.standard_normal((30_400, 64)).astype(
        np.float32
    )
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    corpus, queries = x[:30_000], x[30_000:]
    d = arm_dir(root, arm)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "corpus.npy"), corpus)
    finish(
        root,
        arm,
        corpus.shape,
        queries,
        exact_topk(corpus, queries, "cosine"),
        "cosine",
        {"source_kind": "synthetic"},
    )


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(root: str) -> None:
    files = {}
    for arm in CONFIG["arms"]:
        d = arm_dir(root, arm)
        for name in sorted(os.listdir(d)):
            files[f"{arm}/{name}"] = {
                "bytes": os.path.getsize(os.path.join(d, name)),
                "sha256": file_sha(os.path.join(d, name)),
            }
            print(arm, name, flush=True)
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            files[f"{arm}/meta.json"]["content"] = json.load(f)
    write_json(
        os.path.join(HERE, "DATA_MANIFEST.json"),
        {
            "note": "sha256 of the staged files of every arm, taken on Atlas before "
            "any cell ran. corpus.npy is float32, normalized on the cosine arms.",
            "files": files,
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--src-ann", default="/archive/ahb-sjsu/turboquant_bench")
    ap.add_argument("--src-real", default="/archive/tqp_real")
    ap.add_argument("--arm")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        stage_smoke(a.root)
        return 0
    if a.manifest:
        manifest(a.root)
        return 0
    for arm in [a.arm] if a.arm else list(CONFIG["arms"]):
        if os.path.exists(os.path.join(arm_dir(a.root, arm), "meta.json")):
            print("already staged", arm, flush=True)
            continue
        if arm == "sift-128-euclidean":
            stage_sift(a.root, a.src_ann)
        else:
            stage_shared(a.root, arm, a.src_ann, a.src_real)
    return 0


if __name__ == "__main__":
    sys.exit(main())
