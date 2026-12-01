"""Row packs for the planner exit test (issue #172): the corpus rows a run reads, staged off
CephFS. Operations only (docs/PREREG_planner_exit.md section 5): a run reads the same bytes
through the same registered code, only from local files.

Why. A run of an ``npy`` arm reads its corpus in four places, all seeded: the loader's
held-out query rows, the planning queries, the 100k planning rows and the 30k fresh rows
(``planner_exit.run.run``; the planner itself sees only in-memory arrays, and the record's
CPU and wall seconds time the planning call alone). On the campaign's CephFS volume those
scattered reads held the wiki1024 F-runs at 0.02 of 2 cores for their first 30 minutes, and
the utilization guard stopped them, as it should. Every run of an arm reads the same rows,
so they are gathered once, by an exempt-class staging Job, into a pack on the volume.

``build``   find the rows a run reads, by running the registered loader and draws with a
            recording gather, then gather them and write ``rows.npy``, ``vals.npy`` and
            ``meta.json`` (each part file's npy header, the values' sha256).
``unpack``  rebuild the arm's part files as sparse local files: the original headers, the
            packed rows at their original offsets, holes elsewhere. Then verify, failing
            closed: the registered loader and draws on the local files must ask for exactly
            the packed rows, and must get back exactly the packed bytes.

A run on the unpacked files therefore reads only rows it was given, bit for bit.

    python rowpack.py build  --arm wiki1024-10m --data-root /data --pack /data/pe/rowpack/wiki1024-10m
    python rowpack.py unpack --arm wiki1024-10m --pack /data/pe/rowpack/wiki1024-10m --out-root /tmp/rowroot

Run with the registered code on ``PYTHONPATH`` (the pod preamble's code tar, or the repo's
``benchmarks``): the row set comes from that code, never from a copy of it.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import time

import numpy as np

CHUNK = 16_384  # rows per gather and write: 64 MiB at 1024-d, well inside 2 GiB


def _registered():
    from rabitq_public import datasets

    from planner_exit.run import draws

    return datasets, draws


def needed_rows(arm: str, data_root: str) -> np.ndarray:
    """Sorted pool rows a run of ``arm`` reads: the registered loader and draws, run with a
    gather that records the rows asked for (and returns ones, so normalizing stays finite).
    """
    datasets, draws = _registered()
    seen = []
    real = datasets.Dataset._gather_pool

    def record(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        seen.append(rows.copy())
        return np.ones((len(rows), self.dim), np.float32)

    datasets.Dataset._gather_pool = record
    try:
        ds = datasets.Dataset(arm, data_root)
        if ds.spec.kind != "npy":
            raise SystemExit(f"{arm}: row packs are for npy arms only")
        plan_pos, _queries, fresh_pos = draws(ds, arm)
        ds.take(plan_pos)
        ds.take(fresh_pos)
    finally:
        datasets.Dataset._gather_pool = real
    return np.unique(np.concatenate(seen))


def _fadvise_done(f) -> None:
    f.flush()
    os.fsync(f.fileno())
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def build(arm: str, data_root: str, pack: str) -> str:
    """Write the pack for ``arm`` to ``pack`` (atomically). An existing pack is kept."""
    if os.path.exists(os.path.join(pack, "meta.json")):
        print(f"already built: {pack}", flush=True)
        return pack
    datasets, _ = _registered()
    rows = needed_rows(arm, data_root)
    ds = datasets.Dataset(arm, data_root)
    if any(layout is None for layout in ds._layout):
        raise SystemExit(f"{arm}: a part is not a C-order float32 .npy")
    tmp = f"{pack}.tmp.{os.getpid()}"
    os.makedirs(tmp)
    np.save(os.path.join(tmp, "rows.npy"), rows)
    digest = hashlib.sha256()
    with open(os.path.join(tmp, "vals.npy"), "wb") as f:
        np.lib.format.write_array_header_1_0(
            f, {"descr": "<f4", "fortran_order": False, "shape": (len(rows), ds.dim)}
        )
        for s in range(
            0, len(rows), CHUNK
        ):  # plain writes: a written memmap OOMs a pod
            b = np.ascontiguousarray(ds._gather_pool(rows[s : s + CHUNK]), "<f4")
            digest.update(b.tobytes())
            f.write(b.tobytes())
            _fadvise_done(f)
    parts = []
    for (path, offset, _dim), part in zip(ds._layout, ds._parts):
        with open(path, "rb") as fh:
            header = fh.read(offset)
        parts.append(
            dict(
                name=os.path.basename(path),
                offset=int(offset),
                rows=int(len(part)),
                header=base64.b64encode(header).decode("ascii"),
            )
        )
    meta = dict(
        arm=arm,
        dim=int(ds.dim),
        n_rows=int(len(rows)),
        vals_sha256=digest.hexdigest(),
        parts=parts,
        built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        code_commit=os.environ.get("TQP_COMMIT"),
    )
    with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.rename(tmp, pack)
    print(f"built {pack}: {len(rows)} rows, sha256 {meta['vals_sha256']}", flush=True)
    return pack


def unpack(arm: str, pack: str, out_root: str) -> str:
    """Rebuild ``arm``'s part files under ``out_root`` from the pack, then verify them."""
    datasets, _ = _registered()
    with open(os.path.join(pack, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta["arm"] != arm:
        raise SystemExit(f"pack {pack} is for {meta['arm']}, not {arm}")
    rows = np.load(os.path.join(pack, "rows.npy"))
    vals = np.load(os.path.join(pack, "vals.npy"), mmap_mode="r")
    if vals.shape != (meta["n_rows"], meta["dim"]) or len(rows) != meta["n_rows"]:
        raise SystemExit(f"pack {pack}: shapes do not match meta.json")
    row_bytes = meta["dim"] * 4
    d = os.path.join(out_root, datasets.SPECS[arm].path)
    os.makedirs(d, exist_ok=True)
    start = 0
    for p in meta["parts"]:
        end = start + p["rows"]
        lo, hi = (int(i) for i in np.searchsorted(rows, [start, end]))
        header = base64.b64decode(p["header"])
        if len(header) != p["offset"]:
            raise SystemExit(f"pack {pack}: header of {p['name']} has the wrong length")
        with open(os.path.join(d, p["name"]), "wb") as f:
            f.write(header)
            f.truncate(
                p["offset"] + p["rows"] * row_bytes
            )  # holes: never read by a run
            idx = np.arange(lo, hi)
            for run in np.split(idx, np.flatnonzero(np.diff(rows[lo:hi]) != 1) + 1):
                if len(run):
                    f.seek(p["offset"] + int(rows[run[0]] - start) * row_bytes)
                    f.write(np.ascontiguousarray(vals[run[0] : run[-1] + 1]).tobytes())
        start = end
    verify(arm, out_root, rows, vals, meta)
    print(f"unpacked {pack} -> {out_root}: {len(rows)} rows verified", flush=True)
    return out_root


def verify(arm: str, out_root: str, rows, vals, meta) -> None:
    """Fail closed unless a run on ``out_root`` reads exactly the packed rows and bytes."""
    datasets, _ = _registered()
    again = needed_rows(arm, out_root)
    if not np.array_equal(again, rows):
        raise SystemExit(
            "VERIFY FAILED: a run on the unpacked files would read rows outside the pack"
        )
    ds = datasets.Dataset(arm, out_root)
    digest = hashlib.sha256()
    for s in range(0, len(rows), CHUNK):
        got = np.ascontiguousarray(ds._gather_pool(rows[s : s + CHUNK]), "<f4")
        want = np.ascontiguousarray(vals[s : s + CHUNK], "<f4")
        if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
            raise SystemExit(f"VERIFY FAILED: rows {s}.. differ from the pack")
        digest.update(want.tobytes())
    if digest.hexdigest() != meta["vals_sha256"]:
        raise SystemExit("VERIFY FAILED: the pack's values do not match their sha256")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("build", "unpack"))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--data-root", help="build: the campaign's data root")
    ap.add_argument("--out-root", help="unpack: where to write the local data root")
    a = ap.parse_args()
    if a.action == "build":
        if not a.data_root:
            raise SystemExit("build needs --data-root")
        build(a.arm, a.data_root, a.pack)
    else:
        if not a.out_root:
            raise SystemExit("unpack needs --out-root")
        unpack(a.arm, a.pack, a.out_root)


if __name__ == "__main__":
    main()
