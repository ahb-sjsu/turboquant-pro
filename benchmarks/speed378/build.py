#!/usr/bin/env python3
"""Build one registered index of the issue #378 benchmark and save it.

One process per (arm, family, build). Writes the index under
``ROOT/index/<arm>/<family>/<build>/`` and ``build.json`` beside it with the
wall time, the peak resident memory of the build, the bytes on disk, and the
error if the build failed. Build figures are reported as description.
"""

from __future__ import annotations

import argparse
import os
import resource
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import CONFIG, load_corpus, load_meta, write_json  # noqa: E402
from families import FAMILIES  # noqa: E402


def index_dir(root, arm, family, build_id) -> str:
    return os.path.join(root, "index", arm, family, build_id)


def disk_bytes(path) -> int:
    return sum(
        os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--threads", type=int, default=CONFIG["build_threads"])
    a = ap.parse_args()
    fam = FAMILIES[a.family]
    meta = load_meta(a.root, a.arm)
    cfg = next(b for b in fam.builds(meta) if b["id"] == a.build)
    out = index_dir(a.root, a.arm, a.family, a.build)
    record = {"arm": a.arm, "family": a.family, "build": cfg, "threads": a.threads}
    if os.path.exists(os.path.join(out, "build.json")):
        print("already built", out, flush=True)
        return 0
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    t0 = time.perf_counter()
    try:
        corpus = load_corpus(a.root, a.arm)
        t0 = time.perf_counter()
        fam.build(cfg, corpus, meta, a.threads, out, CONFIG["build_seed"])
        record.update(ok=True, seconds=round(time.perf_counter() - t0, 2))
    except Exception as e:  # recorded, so a family that cannot run is reported
        record.update(
            ok=False,
            seconds=round(time.perf_counter() - t0, 2),
            error=f"{type(e).__name__}: {e}"[:500],
            traceback=traceback.format_exc()[-1500:],
        )
    record["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    record["disk_bytes"] = disk_bytes(out)
    write_json(os.path.join(out, "build.json"), record)
    print({k: v for k, v in record.items() if k != "traceback"}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
