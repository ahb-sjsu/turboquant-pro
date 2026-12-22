#!/usr/bin/env python3
"""Score the issue #365 runs against the bars registered in ``config.json``.

Per question, the score is LongBench's qasper F1 (``metrics.qa_f1_score``,
the best over the reference answers, times 100), as in ``tq_zp_agg.py``.
Arms are compared question by question: the statistic is the mean paired
difference, and its noise is the standard error of that mean,
``sd(d) / sqrt(n)``. A 95% paired-bootstrap interval is printed beside it.

Usage: ``python score.py OUTROOT [REFERENCE_JSONL]`` with ``LBROOT`` set to the
LongBench checkout. Writes ``scored.json`` next to this file.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, os.environ.get("LBROOT", "LongBench/LongBench"))
from metrics import qa_f1_score  # noqa: E402


def load(path: pathlib.Path) -> dict[int, float]:
    scores = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        best = max(qa_f1_score(o["pred"], gt) for gt in o["answers"])
        scores[int(o["idx"])] = 100.0 * best
    return scores


def paired(a: dict, b: dict, seed: int, n_boot: int) -> dict:
    idx = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in idx]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(n_boot))
    return {
        "n": n,
        "mean_a": sum(a[i] for i in idx) / n,
        "mean_b": sum(b[i] for i in idx) / n,
        "diff": mean,
        "se": sd / math.sqrt(n),
        "boot95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
        "questions_changed": sum(1 for x in d if x != 0),
    }


def main() -> int:
    outroot = pathlib.Path(sys.argv[1])
    reference = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
    seed, n_boot = CONFIG["bootstrap"]["seed"], CONFIG["bootstrap"]["resamples"]
    report = {"models": {}, "checks": {}}
    all_pass = True
    for m in CONFIG["models"]:
        arms = {}
        for arm in CONFIG["arms"]:
            f = outroot / f"out_kv365_{m['key']}_{arm}" / "qasper.0.jsonl"
            arms[arm] = load(f) if f.exists() else {}
        complete = all(len(s) == CONFIG["questions"] for s in arms.values())
        report["checks"][f"MC3 {m['key']}"] = {
            "n": {k: len(v) for k, v in arms.items()},
            "pass": complete,
        }
        rows = {"score": {k: sum(v.values()) / max(len(v), 1) for k, v in arms.items()}}
        if complete:
            for bar, spec in CONFIG["bars"].items():
                a, b = spec["compare"]
                p = paired(arms[a], arms[b], seed, n_boot)
                p["floor"] = -spec["k_se"] * p["se"]
                p["pass"] = p["diff"] >= p["floor"]
                rows[bar] = p
                all_pass &= p["pass"]
            extra = CONFIG["reported_not_gated"]
            a, b = extra["D_recipe"]["compare"]
            rows["D_recipe"] = paired(arms[a], arms[b], seed, n_boot)
            a, b = extra["E1"]["compare"]
            p = paired(arms[a], arms[b], seed, n_boot)
            floor = extra["E1"]["band_floor"]
            lo, hi = p["boot95"]
            p["band_floor"] = floor
            p["reads"] = (
                "inside"
                if lo >= floor
                else "outside" if hi < floor else "not determined"
            )
            rows["E1"] = p
        report["models"][m["key"]] = rows
        bfile = outroot / f"out_kv365_{m['key']}_shipped" / "bytes.jsonl"
        if bfile.exists():
            recs = [json.loads(x) for x in bfile.read_text().splitlines() if x]
            spill_due = [r for r in recs if r["seq_len"] >= 768]
            report["checks"][f"MC4 {m['key']}"] = {
                "questions": len(recs),
                "long_enough_to_spill": len(spill_due),
                "spilled": sum(1 for r in spill_due if r["cold_tokens"] > 0),
                "pass": all(r["cold_tokens"] > 0 for r in spill_due),
            }
            rows["bytes"] = {
                "stored_over_fp16_mean": sum(
                    (r["cold_bytes"] + r["hot_bytes"]) / r["fp16_bytes"] for r in recs
                )
                / len(recs),
                "cold_tokens_share_mean": sum(
                    r["cold_tokens"] / r["seq_len"] for r in recs
                )
                / len(recs),
                "seconds_per_question_mean": sum(r["s"] for r in recs) / len(recs),
            }
        else:
            report["checks"][f"MC4 {m['key']}"] = {"pass": False, "missing": str(bfile)}
        if m["key"] == CONFIG["reference"]["model_key"]:
            if reference is None or not arms["recipe"]:
                p = {"pass": False, "missing": "the July run or the recipe arm"}
            else:
                p = paired(arms["recipe"], load(reference), seed, n_boot)
                p["pass"] = (
                    abs(p["diff"]) <= 2 * p["se"] if p["se"] > 0 else p["diff"] == 0
                )
            report["checks"]["MC2 recipe reproduces the July run"] = p
    # MC1 is run.py --check-memo, before the graded runs; its log goes with them.
    report["valid"] = all(c["pass"] for c in report["checks"].values())
    report["all_bars_pass"] = report["valid"] and all_pass
    (HERE / "scored.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
