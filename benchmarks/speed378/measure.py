#!/usr/bin/env python3
"""Measure one built index of the issue #378 benchmark at one thread count.

One process per (arm, family, build, thread count, repeat). The process is
pinned by the caller (``run.py``) to as many CPUs as it has threads. It:

1. reads its resident memory, loads the index, runs a warm-up search and reads
   its resident memory again: the difference over the row count is the index's
   bytes in RAM per vector;
2. for every registered search point, searches the selection half and then the
   report half of the queries as one batch each, timing the batch (candidate
   search plus the shared exact rerank when the point has one) and scoring
   recall@10 against the exact neighbours. A batch is submitted again, whole,
   until one second of search time has passed, and the rate is taken over all
   passes, so a fast method is not timed on a few milliseconds;
3. at one thread, also times single-query calls on the report half.

A search point that a probe of 20 queries shows below 5 queries per second is
timed on the first 100 queries of each half and flagged ``short_batch``. One the
probe shows below 1 query per second is recorded from the probe alone, in repeat
1 only, flagged ``probe_only``, and takes no part in a verdict (Amendment 3).
The numbers are in ``config.json: slow_point``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from build import index_dir  # noqa: E402
from common import (  # noqa: E402
    CONFIG,
    K,
    load_corpus,
    load_meta,
    load_queries,
    package_temps,
    recall_per_query,
    rerank,
    rss_bytes,
    write_json,
)
from families import FAMILIES  # noqa: E402


def run_batch(fam, h, q, sp, threads, corpus, metric):
    """ids (n, K) of one batch, with the wall and CPU seconds it took."""
    r = int(sp.get("rerank", 0))
    kk = K * max(r, 1)
    c0, t0 = time.process_time(), time.perf_counter()
    cand = fam.search(h, q, kk, sp, threads)
    ids = rerank(corpus, q, cand, metric, threads) if r else cand[:, :K]
    return ids, time.perf_counter() - t0, time.process_time() - c0


def probe_only_in_first_repeat(out: str, repeat: str) -> set:
    """Search points that repeat 1 of this same measurement recorded from the
    probe alone. Later repeats do not measure them again (Amendment 3)."""
    if repeat == "1" or ".r" not in os.path.basename(out):
        return set()
    stem = os.path.basename(out).rsplit(".r", 1)[0]
    first = os.path.join(os.path.dirname(out), f"{stem}.r1.json")
    if not os.path.exists(first):
        return set()
    with open(first, encoding="utf-8") as f:
        points = json.load(f).get("points", {})
    return {k for k, v in points.items() if v.get("probe_only")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--repeat", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alias", default=None, help="record under this family name")
    a = ap.parse_args()
    fam = FAMILIES[a.family]
    meta = load_meta(a.root, a.arm)
    cfg = next(b for b in fam.builds(meta) if b["id"] == a.build)
    points = fam.searches(cfg, meta)
    T = a.threads
    rec = {
        "arm": a.arm,
        "family": a.alias or a.family,
        "family_run": a.family,
        "build": cfg,
        "threads": T,
        "repeat": a.repeat,
        "n": meta["n"],
        "dim": meta["dim"],
        "cpus": sorted(os.sched_getaffinity(0)),
        "temps_start": package_temps(),
        "loadavg_start": os.getloadavg(),
        "points": {},
    }
    try:
        q, gt, split = load_queries(a.root, a.arm)
        provided = os.path.join(a.root, "data", a.arm, "gt_provided.npy")
        gt_provided = np.load(provided) if os.path.exists(provided) else None
        out_dir = index_dir(a.root, a.arm, a.family, a.build)
        with open(os.path.join(out_dir, "build.json"), encoding="utf-8") as f:
            rec["disk_bytes_per_vector"] = json.load(f)["disk_bytes"] / meta["n"]
        fam.preload()
        base = rss_bytes()
        h = fam.load(cfg, meta, out_dir, T)
        for sp in (points[0], points[-1]):  # warm-up; touches the index
            fam.search(h, q[:1], K, sp, T)
        loaded = rss_bytes()
        rec["rss_baseline_bytes"] = base
        rec["rss_loaded_bytes"] = loaded
        rec["index_bytes_per_vector"] = (loaded - base) / meta["n"]
        need_rows = any(int(p.get("rerank", 0)) for p in points)
        corpus = load_corpus(a.root, a.arm) if need_rows else None
        slow = CONFIG["slow_point"]
        skip = probe_only_in_first_repeat(a.out, a.repeat)
        for sp in points:
            if sp["id"] in skip:  # Amendment 3: measured once, in repeat 1
                rec["points"][sp["id"]] = {
                    "search": sp,
                    "probe_only": True,
                    "skipped": "probe-only in repeat 1",
                }
                continue
            p = {"search": sp, "halves": {}}
            nprobe = slow["probe_queries"]
            ids, wall, cpu = run_batch(
                fam, h, q[:nprobe], sp, T, corpus, meta["metric"]
            )
            if nprobe / wall < slow["probe_only_below_qps"]:  # Amendment 3
                rec["points"][sp["id"]] = {
                    "search": sp,
                    "probe_only": True,
                    "probe": {
                        "queries": nprobe,
                        "wall_s": wall,
                        "cpu_s": cpu,
                        "qps": nprobe / wall,
                        "recall10": float(recall_per_query(ids, gt[:nprobe]).mean()),
                    },
                }
                continue
            short = nprobe / wall < slow["below_qps"]
            p["short_batch"] = bool(short)
            for half in ("selection", "report"):
                idx = split[half][: slow["timed_queries"]] if short else split[half]
                ids, wall, cpu, passes = None, 0.0, 0.0, 0
                while wall < CONFIG["min_timed_seconds"]:  # whole passes only
                    got, w, c = run_batch(fam, h, q[idx], sp, T, corpus, meta["metric"])
                    ids = got if ids is None else ids
                    wall, cpu, passes = wall + w, cpu + c, passes + 1
                hrec = {
                    "queries": int(len(idx)),
                    "passes": passes,
                    "wall_s": wall,
                    "cpu_s": cpu,
                    "qps": passes * len(idx) / wall,
                    "recall10": float(recall_per_query(ids, gt[idx]).mean()),
                }
                if gt_provided is not None:
                    hrec["recall10_provided"] = float(
                        recall_per_query(ids, gt_provided[idx]).mean()
                    )
                p["halves"][half] = hrec
            if T == 1:
                lat = []
                for i in split["report"][: CONFIG["latency_queries"]]:
                    _, wall, _ = run_batch(
                        fam, h, q[i : i + 1], sp, 1, corpus, meta["metric"]
                    )
                    lat.append(wall)
                    if short and len(lat) >= 20:
                        break
                p["latency_ms"] = {
                    "queries": len(lat),
                    "p50": float(np.percentile(lat, 50) * 1e3),
                    "p99": float(np.percentile(lat, 99) * 1e3),
                }
            rec["points"][sp["id"]] = p
        rec["ok"] = True
    except Exception as e:  # recorded: a family that cannot run is a result
        rec.update(
            ok=False,
            error=f"{type(e).__name__}: {e}"[:500],
            traceback=traceback.format_exc()[-1500:],
        )
    rec["temps_end"] = package_temps()
    rec["loadavg_end"] = os.getloadavg()
    write_json(a.out, rec)
    print(a.out, "ok" if rec.get("ok") else rec.get("error"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
