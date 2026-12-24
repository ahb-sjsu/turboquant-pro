#!/usr/bin/env python3
"""Run the issue #378 benchmark on one machine: builds, then timed waves.

    python run.py build --root ROOT [--arm A ...] [--family F ...]
    python run.py time  --root ROOT [--arm A ...] [--family F ...]
    python run.py time  --root ROOT --calibration

``build`` builds every registered index, one process each, pinned to the
build CPUs. ``time`` runs the registered repeats: in each repeat every (built
index, thread count) is measured once, in an order shuffled with a seed, so a
slow period of the machine falls on every family. The MC1 cell is measured a
second time in every repeat under the family name ``<family>-aa``. A repeat
whose CPU package reached the registered temperature is moved to
``discarded/`` and run again. ``--calibration`` measures one build per family
on the smallest arm once and writes to ``calibration/``: it sizes the run and
is not part of the result.

Nothing here decides a result: it only orders the processes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from build import index_dir  # noqa: E402
from common import CONFIG, load_meta, package_temps  # noqa: E402
from families import FAMILIES, grid  # noqa: E402


def env_for(threads: int) -> dict:
    env = dict(os.environ)
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = str(threads)
    return env


def cells(root, arms, families):
    for arm in arms:
        for c in grid(load_meta(root, arm)):
            if families and c["family"] not in families:
                continue
            yield arm, c["family"], c["build"]["id"]


def built_ok(root, arm, family, build_id) -> bool:
    p = os.path.join(index_dir(root, arm, family, build_id), "build.json")
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return bool(json.load(f).get("ok"))


def do_build(a) -> None:
    t = CONFIG["build_threads"]
    for arm, family, build_id in cells(a.root, a.arm, a.family):
        cmd = ["taskset", "-c", CONFIG["cpus"][str(t)], sys.executable]
        cmd += [os.path.join(HERE, "build.py"), "--root", a.root, "--arm", arm]
        cmd += ["--family", family, "--build", build_id, "--threads", str(t)]
        print(time.strftime("%H:%M:%S"), "build", arm, family, build_id, flush=True)
        subprocess.run(cmd, env=env_for(t), check=False)


def measure(a, arm, family, build_id, threads, repeat, out, alias=None) -> None:
    cmd = ["taskset", "-c", CONFIG["cpus"][str(threads)], sys.executable]
    cmd += [os.path.join(HERE, "measure.py"), "--root", a.root, "--arm", arm]
    cmd += ["--family", family, "--build", build_id, "--threads", str(threads)]
    cmd += ["--repeat", str(repeat), "--out", out]
    if alias:
        cmd += ["--alias", alias]
    subprocess.run(cmd, env=env_for(threads), check=False)


def ran_hot(path) -> bool:
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    temps = list(rec.get("temps_start", {}).values())
    temps += list(rec.get("temps_end", {}).values())
    return bool(temps) and max(temps) >= CONFIG["checks"]["MC5_max_package_celsius"]


def do_time(a) -> None:
    mc1 = CONFIG["checks"]["MC1_cell"]
    if a.calibration:
        arm = min(  # the smallest arm, by corpus size
            a.arm, key=lambda x: load_meta(a.root, x)["n"] * load_meta(a.root, x)["dim"]
        )
        seen, units = set(), []
        for arm_, family, build_id in cells(a.root, [arm], a.family):
            if family not in seen and built_ok(a.root, arm_, family, build_id):
                seen.add(family)
                units += [(arm_, family, build_id, t, None) for t in CONFIG["threads"]]
        waves = [("cal", units, "calibration")]
    else:
        waves = []
        for r in range(1, CONFIG["repeats"] + 1):
            units = []
            for arm, family, build_id in cells(a.root, a.arm, a.family):
                if not built_ok(a.root, arm, family, build_id):
                    continue
                for t in CONFIG["threads"]:
                    units.append((arm, family, build_id, t, None))
                    if family == mc1["family"] and build_id == mc1["build"]:
                        units.append((arm, family, build_id, t, family + "-aa"))
            order = np.random.default_rng(CONFIG["order_seed"] + r).permutation(
                len(units)
            )
            waves.append((r, [units[i] for i in order], "results"))
    for repeat, units, sub in waves:
        for arm, family, build_id, t, alias in units:
            name = f"{alias or family}.{build_id}.T{t}.r{repeat}.json"
            out = os.path.join(a.root, sub, arm, name)
            if os.path.exists(out):
                continue
            for attempt in range(1, 4):
                print(time.strftime("%H:%M:%S"), sub, name, package_temps(), flush=True)
                measure(a, arm, family, build_id, t, repeat, out, alias)
                if not os.path.exists(out) or not ran_hot(out):
                    break
                dst = os.path.join(a.root, "discarded", arm, f"{name}.try{attempt}")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.replace(out, dst)
                print("ran hot, discarded and waiting:", dst, flush=True)
                time.sleep(120)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("build", "time", "list"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--arm", action="append")
    ap.add_argument("--family", action="append")
    ap.add_argument("--calibration", action="store_true")
    a = ap.parse_args()
    a.arm = a.arm or list(CONFIG["arms"])
    unknown = [f for f in (a.family or []) if f not in FAMILIES]
    if unknown:
        raise SystemExit(f"unknown family {unknown}; known: {sorted(FAMILIES)}")
    if a.what == "list":
        for arm, family, build_id in cells(a.root, a.arm, a.family):
            fam = FAMILIES[family]
            meta = load_meta(a.root, arm)
            cfg = next(b for b in fam.builds(meta) if b["id"] == build_id)
            print(arm, family, build_id, len(fam.searches(cfg, meta)))
    elif a.what == "build":
        do_build(a)
    else:
        do_time(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
