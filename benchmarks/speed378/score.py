#!/usr/bin/env python3
"""Score the issue #378 runs by the rules of ``docs/PREREG_speed_memory.md``.

    python score.py ROOT            # reads ROOT/results, writes scored.json here

The steps, in the order the registration gives them:

1. Every (arm, family, build, search point, thread count) becomes one *point*:
   median queries per second and mean recall@10 on each half of the queries
   over the repeats, and bytes in RAM per vector (the index's resident memory,
   plus the float32 rows when the point reranks from them).
2. At a recall target R a point is *qualified* when its recall on the
   **selection** half is at least R.
3. Pairs are formed from both sides inside the memory window, each side taking
   its fastest qualified point by selection-half speed.
4. A pair's verdict comes from the **report** half only: the ratio of the two
   medians and the per-repeat ratios.
   A search point recorded from its probe alone (below 1 query per second,
   Amendment 3) is in no pair; such points are listed under ``below_1_qps``.
5. The checks MC1 to MC4 decide whether the run is valid (MC5 is enforced when
   the repeats are taken).
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import CONFIG  # noqa: E402

TQ = tuple(CONFIG["families_turboquant"])
AA = "-aa"


def load(root: str) -> list[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(root, "results", "*", "*.json"))):
        with open(path, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def probe_only(records: list[dict]) -> list[dict]:
    """Search points recorded from the probe alone (Amendment 3): below 1 query
    per second, measured once, in no verdict."""
    out = []
    for rec in records:
        for sp_id, p in rec.get("points", {}).items() if rec.get("ok") else ():
            if p.get("probe_only") and "probe" in p:
                out.append(
                    {
                        "arm": rec["arm"],
                        "family": rec["family"],
                        "build": rec["build"]["id"],
                        "search": sp_id,
                        "threads": rec["threads"],
                        "repeat": rec["repeat"],
                        "ram_bytes": rec["index_bytes_per_vector"]
                        + (4 * rec["dim"] if p["search"].get("rerank") else 0),
                        **p["probe"],
                    }
                )
    return sorted(
        out,
        key=lambda x: (x["arm"], x["threads"], x["family"], x["build"], x["search"]),
    )


def summarize(records: list[dict]) -> list[dict]:
    """One point per (arm, family, build, search point, threads)."""
    acc: dict[tuple, dict] = {}
    for rec in records:
        if not rec.get("ok"):
            continue
        for sp_id, p in rec["points"].items():
            if p.get("probe_only"):
                continue
            key = (rec["arm"], rec["family"], rec["build"]["id"], sp_id, rec["threads"])
            a = acc.setdefault(
                key,
                {
                    "arm": rec["arm"],
                    "family": rec["family"],
                    "build": rec["build"]["id"],
                    "search": sp_id,
                    "threads": rec["threads"],
                    "rerank": int(p["search"].get("rerank", 0)),
                    "dim": rec["dim"],
                    "repeats": {},
                },
            )
            a["repeats"][str(rec["repeat"])] = {
                "qps_sel": p["halves"]["selection"]["qps"],
                "qps_rep": p["halves"]["report"]["qps"],
                "recall_sel": p["halves"]["selection"]["recall10"],
                "recall_rep": p["halves"]["report"]["recall10"],
                "recall_rep_provided": p["halves"]["report"].get("recall10_provided"),
                "recall_sel_provided": p["halves"]["selection"].get(
                    "recall10_provided"
                ),
                "n_sel": p["halves"]["selection"]["queries"],
                "n_rep": p["halves"]["report"]["queries"],
                "cpu_over_wall": max(
                    h["cpu_s"] / h["wall_s"] for h in p["halves"].values()
                ),
                "index_bytes": rec["index_bytes_per_vector"],
                "short": p["short_batch"],
                "latency": p.get("latency_ms"),
            }
    points = []
    for a in acc.values():
        reps = list(a["repeats"].values())
        a["qps_sel"] = statistics.median(r["qps_sel"] for r in reps)
        a["qps_rep"] = statistics.median(r["qps_rep"] for r in reps)
        a["recall_sel"] = statistics.fmean(r["recall_sel"] for r in reps)
        a["recall_rep"] = statistics.fmean(r["recall_rep"] for r in reps)
        a["ram_bytes"] = statistics.median(r["index_bytes"] for r in reps) + (
            4 * a["dim"] if a["rerank"] else 0
        )
        a["short_batch"] = any(r["short"] for r in reps)
        points.append(a)
    return points


def fastest(points: list[dict]) -> dict | None:
    return max(points, key=lambda p: p["qps_sel"]) if points else None


def in_window(p: dict, anchor_bytes: float) -> bool:
    lo, hi = CONFIG["memory_window"]
    return lo * anchor_bytes <= p["ram_bytes"] <= hi * anchor_bytes


def verdict(tq: dict, peer: dict) -> dict:
    """FASTER / SLOWER / COMPARABLE / INCONCLUSIVE on the report half."""
    v = CONFIG["verdict"]
    shared = sorted(set(tq["repeats"]) & set(peer["repeats"]))
    ratios = [
        tq["repeats"][r]["qps_rep"] / peer["repeats"][r]["qps_rep"] for r in shared
    ]
    r = tq["qps_rep"] / peer["qps_rep"]
    full = len(shared) == CONFIG["repeats"]
    if full and r >= v["faster"] and all(x > 1 for x in ratios):
        name = "FASTER"
    elif full and r <= v["slower"] and all(x < 1 for x in ratios):
        name = "SLOWER"
    elif full and v["slower"] < r < v["faster"]:
        name = "COMPARABLE"
    else:
        name = "INCONCLUSIVE"
    return {"verdict": name, "ratio": r, "per_repeat": ratios, "repeats": len(shared)}


def _brief(p: dict) -> dict:
    keys = ("family", "build", "search", "qps_sel", "qps_rep", "recall_sel")
    keys += ("recall_rep", "ram_bytes", "short_batch")
    return {k: p[k] for k in keys}


def matched_pairs(points: list[dict], target: float) -> tuple[list[dict], list[dict]]:
    """Pairs and byte gaps of one (arm, thread count) at one recall target."""
    ok = [
        p for p in points if p["recall_sel"] >= target and not p["family"].endswith(AA)
    ]
    tq_pts = [p for p in ok if p["family"] in TQ]
    peers = sorted({p["family"] for p in ok if p["family"] not in TQ})
    pairs: dict[tuple, dict] = {}
    gaps: list[dict] = []

    def add(t, p, side):
        key = (
            t["family"],
            t["build"],
            t["search"],
            p["family"],
            p["build"],
            p["search"],
        )
        if key not in pairs:
            pairs[key] = {
                "peer_family": p["family"],
                "tq": _brief(t),
                "peer": _brief(p),
                "anchored": side,
                **verdict(t, p),
            }
        elif side not in pairs[key]["anchored"]:
            pairs[key]["anchored"] += "+" + side

    for fam in peers:
        fam_pts = [p for p in ok if p["family"] == fam]
        for tq_family in TQ:  # anchored at each turboquant-pro operating point
            anchor = fastest([p for p in tq_pts if p["family"] == tq_family])
            if anchor is None:
                continue
            m = fastest([p for p in fam_pts if in_window(p, anchor["ram_bytes"])])
            if m is None:
                gaps.append({"anchor": _brief(anchor), "no_match_in": fam})
            else:
                add(anchor, m, "tq")
        anchor = fastest(fam_pts)  # anchored at the peer's operating point
        m = fastest([p for p in tq_pts if in_window(p, anchor["ram_bytes"])])
        if m is None:
            gaps.append({"anchor": _brief(anchor), "no_match_in": "turboquant-pro"})
        else:
            add(m, anchor, "peer")
    return list(pairs.values()), gaps


def reading(verdicts: list[str]) -> str:
    """The summary reading S1 of one peer family over its scored pairs."""
    n = len(verdicts)
    if n == 0:
        return "no scored pair"
    s = CONFIG["summary"]
    faster = verdicts.count("FASTER") / n
    slower = verdicts.count("SLOWER") / n
    comparable = verdicts.count("COMPARABLE") / n
    if faster >= s["majority"] and slower == 0:
        return "faster"
    if slower >= s["majority"]:
        return "slower"
    if (
        faster + comparable >= s["majority"]
        and slower <= s["max_slower_for_comparable"]
    ):
        return "comparable"
    return "mixed"


def checks(points: list[dict]) -> dict:
    c = CONFIG["checks"]
    out = {}
    lo, hi = c["MC1_ratio"]
    mc1, ok1 = [], True
    for p in points:
        if not p["family"].endswith(AA):
            continue
        twin = next(
            (
                x
                for x in points
                if x["family"] == p["family"][: -len(AA)]
                and (x["arm"], x["build"], x["search"], x["threads"])
                == (p["arm"], p["build"], p["search"], p["threads"])
            ),
            None,
        )
        if twin is None:
            continue
        for half in ("qps_sel", "qps_rep"):
            ratio = p[half] / twin[half]
            ok1 &= lo <= ratio <= hi
            mc1.append([p["arm"], p["search"], p["threads"], half, round(ratio, 4)])
    arms = sorted({p["arm"] for p in points})
    seen = {row[0] for row in mc1}
    out["MC1 the machine repeats itself"] = {
        "pass": bool(mc1) and ok1 and all(a in seen for a in arms),
        "ratios": mc1,
    }
    ref, cell, mc2, ok2 = c["MC2_reference_single_recall10"], c["MC2_cell"], {}, True
    for arm, want in ref.items():
        if arm not in arms:
            continue
        hit = [
            p
            for p in points
            if (p["arm"], p["family"], p["build"], p["search"])
            == (arm, cell["family"], cell["build"], cell["search"])
        ]
        got = None
        if hit:
            reps = [r for p in hit for r in p["repeats"].values()]
            provided = reps[0]["recall_rep_provided"] is not None
            a, b = (
                ("recall_sel_provided", "recall_rep_provided")
                if provided
                else ("recall_sel", "recall_rep")
            )
            got = sum(r[a] * r["n_sel"] + r[b] * r["n_rep"] for r in reps) / sum(
                r["n_sel"] + r["n_rep"] for r in reps
            )
        good = got is not None and abs(got - want) <= c["MC2_tolerance"]
        ok2 &= good
        mc2[arm] = {"measured": got, "public_comparison": want, "pass": good}
    out["MC2 recall agrees with the public comparison"] = {"pass": ok2, "arms": mc2}
    flat = [p for p in points if p["family"] == "faiss-flat"]
    worst = min((min(p["recall_sel"], p["recall_rep"]) for p in flat), default=None)
    out["MC3 the exact baseline is exact"] = {
        "pass": worst is not None
        and worst >= c["MC3_min_recall"]
        and {p["arm"] for p in flat} == set(arms),
        "lowest_recall": worst,
    }
    over = [
        [p["arm"], p["family"], p["build"], p["search"], p["threads"], round(x, 2)]
        for p in points
        for x in [max(r["cpu_over_wall"] for r in p["repeats"].values())]
        if x > p["threads"] + c["MC4_slack_threads"]
    ]
    out["MC4 thread counts are real"] = {"pass": not over, "over": over[:50]}
    return out


def score(records: list[dict]) -> dict:
    points = summarize(records)
    report = {"comparisons": [], "byte_gaps": [], "failed_cells": []}
    for rec in records:
        if not rec.get("ok"):
            report["failed_cells"].append(
                {k: rec.get(k) for k in ("arm", "family", "threads", "repeat", "error")}
                | {"build": rec["build"]["id"]}
            )
    by_family: dict[str, list[str]] = {}
    for arm in sorted({p["arm"] for p in points}):
        for threads in CONFIG["threads"]:
            sub = [p for p in points if p["arm"] == arm and p["threads"] == threads]
            for target in CONFIG["recall_targets"]:
                pairs, gaps = matched_pairs(sub, target)
                for pair in pairs:
                    pair.update(arm=arm, threads=threads, recall_target=target)
                    by_family.setdefault(pair["peer_family"], []).append(
                        pair["verdict"]
                    )
                for g in gaps:
                    g.update(arm=arm, threads=threads, recall_target=target)
                report["comparisons"] += pairs
                report["byte_gaps"] += gaps
    report["S1"] = {
        fam: {
            "reading": reading(v),
            "pairs": len(v),
            **{name: v.count(name) for name in sorted(set(v))},
        }
        for fam, v in sorted(by_family.items())
    }
    report["below_1_qps"] = probe_only(records)
    report["checks"] = checks(points)
    report["valid"] = all(c["pass"] for c in report["checks"].values())
    report["points"] = [
        {k: v for k, v in p.items() if k != "repeats"}
        | {"n_repeats": len(p["repeats"])}
        for p in sorted(
            points,
            key=lambda p: (
                p["arm"],
                p["threads"],
                p["family"],
                p["build"],
                p["search"],
            ),
        )
    ]
    return report


def main() -> int:
    root = sys.argv[1]
    report = score(load(root))
    with open(os.path.join(HERE, "scored.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("valid", "checks", "S1")}, indent=1))
    print(len(report["comparisons"]), "pairs,", len(report["byte_gaps"]), "byte gaps")
    print(len(report["below_1_qps"]), "search points below 1 query per second")
    return 0


if __name__ == "__main__":
    sys.exit(main())
