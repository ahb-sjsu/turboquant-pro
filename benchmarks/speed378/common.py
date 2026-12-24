"""Shared pieces of the issue #378 harness: staged data, recall, rerank, probes.

Registered in ``docs/PREREG_speed_memory.md``. Parameters live in ``config.json``.
"""

from __future__ import annotations

import glob
import json
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
K = int(CONFIG["k"])


def arm_dir(root: str, arm: str) -> str:
    return os.path.join(root, "data", arm)


def load_meta(root: str, arm: str) -> dict:
    with open(os.path.join(arm_dir(root, arm), "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def load_corpus(root: str, arm: str, mmap: bool = False) -> np.ndarray:
    return np.load(
        os.path.join(arm_dir(root, arm), "corpus.npy"), mmap_mode="r" if mmap else None
    )


def load_queries(root: str, arm: str):
    """(queries, exact top-10, {'selection': idx, 'report': idx})."""
    d = arm_dir(root, arm)
    q = np.load(os.path.join(d, "queries.npy"))
    gt = np.load(os.path.join(d, "gt.npy"))
    with open(os.path.join(d, "split.json"), encoding="utf-8") as f:
        split = {k: np.asarray(v, dtype=np.int64) for k, v in json.load(f).items()}
    return q, gt, split


def nlist_for(n: int) -> int:
    """The registered cell count of every IVF method: 2^round(log2(4 sqrt(N)))."""
    return int(2 ** round(np.log2(4.0 * np.sqrt(n))))


def train_rows(n: int, want: int, seed: int) -> np.ndarray:
    """Sorted row numbers of the seeded training sample (a prefix of one order)."""
    order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[: min(n, want)])


def recall_per_query(ids: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """recall@K of each query: |top-K returned ∩ exact top-K| / K."""
    out = np.empty(len(ids), dtype=np.float32)
    for i in range(len(ids)):
        out[i] = len(np.intersect1d(ids[i, :K], gt[i, :K])) / K
    return out


RERANK_CHUNK = 32


def rerank(corpus, queries, cand, metric: str, threads: int) -> np.ndarray:
    """Exact re-scoring of each query's candidates from the float32 rows; the same
    code for every family. Returns the top K of each row of ``cand`` (-1 pads last).

    Queries are taken ``RERANK_CHUNK`` at a time; the chunks run on ``threads``
    threads (numpy releases the interpreter lock in the gather and the product).
    """
    nq = len(queries)
    out = np.full((nq, K), -1, dtype=np.int64)

    def work(lo):
        c = cand[lo : lo + RERANK_CHUNK]
        q = queries[lo : lo + RERANK_CHUNK]
        rows = np.asarray(corpus[np.maximum(c, 0)], dtype=np.float32)  # (m, kk, d)
        s = np.matmul(rows, q[:, :, None])[:, :, 0]
        if metric == "l2":  # -|x - q|^2 up to a per-query constant
            s = 2.0 * s - np.einsum("mkd,mkd->mk", rows, rows)
        s[c < 0] = -np.inf
        top = np.argsort(-s, axis=1, kind="stable")[:, :K]
        got = np.take_along_axis(c, top, axis=1)
        out[lo : lo + len(c), : got.shape[1]] = got

    starts = range(0, nq, RERANK_CHUNK)
    if threads <= 1 or nq <= RERANK_CHUNK:
        for lo in starts:
            work(lo)
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            list(ex.map(work, starts))
    return out


def package_temps() -> dict:
    """CPU package temperatures in Celsius, by coretemp label."""
    out = {}
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(os.path.join(h, "name")).read().strip() != "coretemp":
                continue
            label = open(os.path.join(h, "temp1_label")).read().strip()
            out[label] = int(open(os.path.join(h, "temp1_input")).read()) / 1000.0
        except OSError:
            continue
    return out


def rss_bytes() -> int:
    """Resident set size of this process, from /proc (Linux)."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
