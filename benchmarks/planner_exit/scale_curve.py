"""Exploratory follow-up to the planner's P0 exit test (issue #172): does a larger planning sample
restore the ranking the full corpus shows?

NOT preregistered and not part of the exit test. The diagnosis (RESULTS_planner_exit.md) found that
in 11 of 13 failing runs the planner's 100,000-row sample itself favoured the configuration it
chose, while the corpus-scale grid favours another. This script measures the planner's own quality
figure for named configurations at nested sample sizes, to see where (if anywhere) the ranking
changes.

    python -m planner_exit.scale_curve --arm deep-image-96-angular --data-root /data \\
        --sizes 30000,100000,300000,1000000,3000000 \\
        --configs opq-m24,tq-d96-b2,opq-m32,tq-d96-b3 --out /data/pe/scale

For each size n it takes the first n rows of one seeded random order of the corpus (so the samples
are nested), and calls ``planner_exit.run.fresh_estimate``: the registered run's own re-evaluation
(compress the n rows with the codec, search them with the 500 planning queries, top 10 with 5x
exact rerank, against the exact top 10 within the same n rows). One JSON line per (size, config) is
printed and appended to ``<out>/<arm>.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from rabitq_public.datasets import Dataset

from planner_exit.diagnose import from_grid_key
from planner_exit.run import QUERY_SEED, cpu_seconds, draws, fresh_estimate

ORDER_SEED = 20261203


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument(
        "--sizes", required=True, help="comma-separated row counts, ascending"
    )
    ap.add_argument(
        "--configs",
        required=True,
        help="comma-separated grid tails, e.g. opq-m24,tq-d96-b2",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]
    assert sizes == sorted(sizes), "sizes must ascend"
    configs = [from_grid_key(a.arm, f"{a.arm}-{c}") for c in a.configs.split(",")]
    ds = Dataset(a.arm, a.data_root)
    _plan_pos, queries, _fresh_pos = draws(ds, a.arm)
    # Rows the planning queries were drawn from (the real arms) are never in a sample.
    free_all = np.arange(ds.n)
    if ds.spec.kind != "hdf5":
        qpos = np.sort(
            np.random.default_rng(QUERY_SEED).choice(ds.n, len(queries), replace=False)
        )
        free_all = np.setdiff1d(free_all, qpos, assume_unique=True)
    order = np.random.default_rng(ORDER_SEED).permutation(free_all)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, a.arm + ".jsonl")
    print(
        json.dumps(
            dict(
                arm=a.arm,
                corpus_rows=int(ds.n),
                dim=int(ds.dim),
                queries=len(queries),
                order_seed=ORDER_SEED,
                sizes=sizes,
                configs=a.configs.split(","),
            )
        ),
        flush=True,
    )
    for n in sizes:
        if n > len(order):
            print(
                json.dumps(
                    dict(arm=a.arm, n=n, skipped=f"corpus has {len(order)} usable rows")
                ),
                flush=True,
            )
            continue
        pos = np.sort(order[:n])
        for tail, (codec, config) in zip(a.configs.split(","), configs):
            c0, t0 = cpu_seconds(), time.time()
            try:
                est = fresh_estimate(ds, codec, config, pos, queries)
                row = dict(
                    arm=a.arm, n=n, config=tail, mean=est["mean"], rows=est["rows"]
                )
            except (
                Exception
            ) as e:  # a config that cannot be built at this size is reported, not hidden
                row = dict(
                    arm=a.arm, n=n, config=tail, error=f"{type(e).__name__}: {e}"[:300]
                )
            row.update(
                cpu_seconds=round(cpu_seconds() - c0, 1),
                wall_seconds=round(time.time() - t0, 1),
            )
            line = json.dumps(row)
            print(line, flush=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    print("SCALE_CURVE_DONE", flush=True)


if __name__ == "__main__":
    main()
