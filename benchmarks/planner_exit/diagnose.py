"""Diagnose the failing runs of the planner's P0 exit test (docs/PREREG_planner_exit.md section 6:
"the failing runs are diagnosed by the stage at which g* left: prior, halving, frontier,
verification").

    python benchmarks/planner_exit/diagnose.py [--markdown OUT.md]

Reads only committed files: the plan records (``records/<arm>/<run>.json``) and the registered
scorer's output (``scored.json``). For every run the scorer marks as regret, it finds the
configuration the grid says the planner should have chosen (the best reachable one within the
budget, or the cheapest one clearing the floor), and reports where that configuration left the
planner's search and on what evidence, beside the configuration the planner chose. It computes
nothing new about quality: every number is the planner's own, from its record.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CODEC = {
    "tq": "tq_embedding",
    "rabitq_flat": "faiss_rabitq",
    "pq": "faiss_pq",
    "opq": "faiss_opq",
}


def from_grid_key(arm: str, key: str):
    """(codec, config) of a reachable grid key such as ``<arm>-tq-d96-b2`` or ``<arm>-opq-m24``."""
    tail = key[len(arm) + 1 :]
    m = re.fullmatch(r"tq-d(\d+)-b(\d+)", tail)
    if m:
        return "tq_embedding", {"bits": int(m.group(2)), "out_dim": int(m.group(1))}
    m = re.fullmatch(r"rabitq_flat-b(\d+)", tail)
    if m:
        return "faiss_rabitq", {"bits": int(m.group(1))}
    m = re.fullmatch(r"(pq|opq)-m(\d+)", tail)
    if m:
        return CODEC[m.group(1)], {"m": int(m.group(2))}
    raise ValueError(f"not a reachable grid key: {key}")


def find(cands, codec, config):
    hits = [c for c in cands if c["codec"] == codec and c["config"] == config]
    return hits[0] if len(hits) == 1 else None


def stage(c) -> str:
    """The prereg's four stages, from the candidate's own ``verdict`` / ``left_at``."""
    if c is None:
        return "not a candidate"
    where = (c.get("left_at") or "").lower()
    if c.get("verdict") == "selected":
        return "selected"
    for name in ("prior", "halving", "frontier", "verif"):
        if name in where:
            return {"verif": "verification"}.get(name, name)
    return where or str(c.get("verdict"))


def evidence(c) -> str:
    if c is None:
        return ""
    q = c.get("holdout_quality") or c.get("quality") or {}
    bits = []
    if q.get("mean") is not None:
        bits.append(
            f"mean {q['mean']:.4f}, bound {q.get('bound', float('nan')):.4f}, n={q.get('n_items')}"
        )
    bits.append(f"{c.get('bytes_per_vector')} B")
    return "; ".join(bits)


def rows(records: str, scored: str):
    doc = json.load(open(scored, encoding="utf-8"))
    out = []
    for r in doc["runs"]:
        if r["no_regret"]:
            continue
        rec = json.load(
            open(os.path.join(records, r["arm"], r["run"] + ".json"), encoding="utf-8")
        )
        cands = rec["plan"]["candidate_results"]
        if r["run"].startswith("B"):
            target, kind = r["reach"]["best"], f"loses {r['loses_by']:.3f}"
        else:
            target = r.get("cheapest")
            kind = "floor missed" if target else "should have abstained"
            if target and r.get("meets_floor"):
                kind = f"{r['excess_bytes']:.2f}x bytes"
        chosen = find(cands, *from_grid_key(r["arm"], r["choice"]))
        best = find(cands, *from_grid_key(r["arm"], target)) if target else None
        out.append(
            dict(
                arm=r["arm"],
                run=r["run"],
                kind=kind,
                chose=r["choice"][len(r["arm"]) + 1 :],
                chose_ev=evidence(chosen),
                target=target[len(r["arm"]) + 1 :] if target else "none (abstain)",
                target_stage=stage(best) if target else "n/a",
                target_left=(best or {}).get("left_at") or "",
                target_ev=evidence(best),
                target_reason=(best or {}).get("reason") or "",
                n_cands=len(cands),
                stages=collections.Counter(stage(c) for c in cands),
            )
        )
    return out


def markdown(rs) -> str:
    L = [
        "| arm | run | outcome | planner chose (its evidence) | should have chosen | where it left the search | "
        "the planner's evidence on it |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rs:
        L.append(
            f"| {r['arm']} | {r['run']} | {r['kind']} | {r['chose']} ({r['chose_ev']}) | {r['target']} | "
            f"{r['target_left'] or r['target_stage']} | {r['target_ev']} |"
        )
    tally = collections.Counter(r["target_stage"] for r in rs)
    L += [
        "",
        "Stage at which the right configuration left the search, over the failing runs: "
        + ", ".join(f"{k}: {v}" for k, v in tally.most_common())
        + ".",
    ]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=os.path.join(HERE, "records"))
    ap.add_argument("--scored", default=os.path.join(HERE, "scored.json"))
    ap.add_argument("--markdown")
    ap.add_argument(
        "--reasons",
        action="store_true",
        help="also print each rejection reason in full",
    )
    a = ap.parse_args()
    rs = rows(a.records, a.scored)
    md = markdown(rs)
    print(md)
    if a.reasons:
        for r in rs:
            print(f"\n{r['arm']} {r['run']}: {r['target']} -> {r['target_reason']}")
    if a.markdown:
        open(a.markdown, "w", encoding="utf-8", newline="\n").write(md + "\n")


if __name__ == "__main__":
    main()
