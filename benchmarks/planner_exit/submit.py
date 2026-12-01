"""Submit the planner exit test's 42 runs to NRP (run on Atlas). Operations only: nothing here
changes what a run computes (docs/PREREG_planner_exit.md section 5).

    python -m planner_exit.submit --commit <sha> --phase code
    python -m planner_exit.submit --commit <sha> --phase calibrate   # one run per arm, under the guard
    python -m planner_exit.submit --commit <sha> --phase run [--maxpar N]
    ... --dry-run                                                     # descriptors and preflight only

The same discipline as the observer-advantage submitter
(``observer_advantage/submit.py``), which encodes the NRP rules:

  code       one exempt pod stages the pinned commit's packages as ONE tar on the volume;
  calibrate  the first run of each arm (its sizing class), sent only while this campaign's
             utilization guard has a fresh heartbeat; the guard records measured usage;
  run        every other run, sized by ``nrp.sizing.request_for`` from its class's MEASURED
             usage, with the calibration request as the memory floor. A class with no
             measurement is refused, never modelled.

Pods read the campaign's corpora from the volume (``/data``) and write plan records to
``/data/pe/records``. They never read the campaign's results (``/data/results``), which stay
sealed until the records are committed.

Three operational rules added 2026-11-16, after the F-runs of the three large arms were
OOM-killed at the requests their B-runs had filled at about 30%:

* A size class is ``arm/B`` or ``arm/F`` (``size_class``): the two kinds of run have different
  memory shapes, and one class per arm let the B-runs' lower means veto any request the F-runs
  could live in. Calibration stays one pod per arm.
* ``--mem-floor CLASS=GiB``: the operator's evidence that a class's pod was OOM-killed at its
  request (``kubectl`` shows ``OOMKilled``, exit 137) is a measured peak above that request,
  which the guard's one-minute samples missed. The floor raises the class's memory request;
  the 20% rule is still checked against the measured means, so a floor the class cannot fill
  is vetoed, not sent.
* An observation of a pod the guard deleted is a partial life, not a whole-life mean (a pod
  judged 16 minutes in, still reading its corpus, read 0.9 GiB and would have vetoed every
  later request of its class). ``class_usage`` skips observations older than the guard's last
  ``DELETED`` line for that job.

Two more added 2026-12-01, after an Atlas diagnostic of one dbpedia-3large F-run under
``/usr/bin/time -v`` (13.6 h at 2 threads; anon peak 10.0 GiB lasting about six minutes):

* ``--wedge-hours``: the pool recycles a job still active past this bound. The old fixed 12 h
  would have recycled every healthy F-run of the large arms just before it finished.
* ``--only CLASS[,CLASS]``: send only the runs of these size classes. The pool runner keeps a
  parked run in its queue when it reloads its state (it drops only finished runs), so without
  this a phase for some classes would also resend, and size, every parked run of the others.

And, for the wiki1024 F-runs, whose scattered corpus reads held them at 0.02 of 2 cores for
their first 30 minutes (the guard stopped them, correctly):

* ``--phase stage --rowpack ARM``: one exempt-class Job gathers the rows every run of the arm
  reads into a pack on the volume (``rowpack.py``; it waits on CephFS at almost no CPU, which
  the exempt class allows).
* ``--rowpack ARM`` on calibrate/run: the arm's runs rebuild its parts as sparse local files
  from the pack, verify that the registered loader and draws read exactly the packed rows and
  bytes (or exit before the run starts), and read those. What a run computes is unchanged;
  the record's CPU and wall seconds time the planning call, which never touches the corpus.
* ``--recalibrate CLASS``: measure a class afresh with one guarded run, whatever its old
  observations say (a row-packed run no longer has the I/O-bound opening they recorded).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, "/home/claude/src/nats-bursting/python")
sys.path.insert(
    0, os.environ.get("OVB_PATH", "/archive/ahb-sjsu/tqp_rabitq_public/ovb")
)

from nrp import sizing as nrp_sizing  # noqa: E402
from rabitq_public.datasets import SPECS  # noqa: E402
from rabitq_public.grid import DIMS, ROWS  # noqa: E402

from planner_exit.run import N_PLAN, runs  # noqa: E402

NS = "ssu-atlas-ai"
PVC = "tqp-rbq-data"
APP = "tqp-pe"
BATCH = "tqp-planner-exit"
ZONE = {"topology.kubernetes.io/zone": "ucsd-nrp"}
REPO = "https://github.com/ahb-sjsu/turboquant-pro"
PACKAGES = (
    "turboquant_pro",
    "benchmarks/nrp",
    "benchmarks/rabitq_public",
    "benchmarks/planner_exit",
)
STATE_DIR = "/archive/ahb-sjsu/tqp_planner_exit/pool"
OBSERVATIONS = os.path.join(STATE_DIR, "observations.json")
GUARD_HEARTBEAT = os.path.join(STATE_DIR, "utilization_guard.heartbeat")
GUARD_LOG = os.path.join(STATE_DIR, "guard.log")
GUARD_MAX_AGE_S = 300
WANT_CPU = 2  # the planner is mostly one numpy thread; 2 keeps it above the 20% floor
OUT = "/data/pe/records"
ROWPACK_DIR = "/data/pe/rowpack"  # one pack per row-packed arm (rowpack.py)
LOCAL_ROOT = "/tmp/rowroot"  # a row-packed run's local data root
MAX_COMMAND = 120_000  # a Job's command is one argv string; Linux caps one at 128 KiB
EXEMPT_HEADROOM = 1.5  # sampled peaks miss short spikes


def jobs() -> list:
    """The 42 registered runs, calibration order first: per arm, B1 then the rest."""
    return [
        dict(arm=arm, run=run, job_id=f"{arm}-{run}")
        for arm in DIMS
        for run in runs(DIMS[arm])
    ]


def code_tar(commit):
    return f"/data/pe/code/{commit}.tar"


def preamble(commit, cpu):
    return f"""set -euo pipefail
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS={cpu} OMP_NUM_THREADS={cpu}
export TQP_COMMIT={commit}
tar -xf /data/env/env.tar -C /tmp venv
mkdir -p /tmp/code && tar -xf {code_tar(commit)} -C /tmp/code
export PATH=/tmp/venv/bin:$PATH PYTHONPATH=/tmp/code:/tmp/code/benchmarks
"""


def job_name(job, role="run"):
    """Calibration and run Jobs get different names (a completed Job's name is not reusable)."""
    prefix = "pe-c-" if role == "calibrate" else "pe-"
    return prefix + re.sub(r"[^a-z0-9-]", "-", job["job_id"].lower())


def size_class(job):
    """``arm/B`` or ``arm/F``: byte-budget and floor runs of one arm have different memory
    shapes. The F-runs of the three large arms were OOM-killed at requests the B-runs filled at
    about 30%, and sizing both from one class let the B-runs' lower means veto any request the
    F-runs could live in. Calibration (one pod per arm, its B1 run) is still by arm.
    """
    return f"{job['arm']}/{job['run'][0]}"


def arm_members(cls):
    return [j for j in jobs() if j["arm"] == cls.split("/")[0]]


def model_gib(job):
    """First-run memory request for a calibration pod: an in-RAM corpus (the hdf5 arms load
    it whole), the 100k-row artifact and about five working copies of it (calibration rows,
    reconstructions, the fresh sample, a codec's training copy), and 1.5 GiB for the
    interpreter, faiss and score blocks. A model, used only for one calibration pod per arm.
    """
    d = DIMS[job["arm"]]
    corpus = ROWS[job["arm"]] * d * 4 if SPECS[job["arm"]].kind == "hdf5" else 0
    return (corpus + 6 * N_PLAN * d * 4) / 2**30 + 1.5


def calibrated():
    try:
        with open(os.path.join(STATE_DIR, "pe-calibrate.json"), encoding="utf-8") as f:
            return set(json.load(f).get("done", []))
    except (OSError, ValueError):
        return set()


def calibration_jobs_on_cluster():
    import subprocess

    r = subprocess.run(
        [
            "kubectl",
            "-n",
            NS,
            "get",
            "jobs",
            "-l",
            f"app={APP},atlas.io/role=calibrate",
            "-o",
            "jsonpath={.items[*].metadata.name}",
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if r.returncode != 0:
        raise SystemExit(f"cannot list calibration Jobs: {r.stderr.strip()}")
    return set(r.stdout.split())


def calibration_jobs():
    done = calibrated()
    seen, out = set(), []
    for j in jobs():
        c = j["arm"]
        if c not in seen and job_name(j, "calibrate") not in done:
            seen.add(c)
            out.append(j)
    return out


def guard_deleted():
    """Job -> time of the guard's last ``DELETED`` line for it (ISO strings sort by time)."""
    out = {}
    try:
        with open(GUARD_LOG, encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r"(\S+Z) DELETED (\S+)", line)
                if m:
                    out[m.group(2)] = max(m.group(1), out.get(m.group(2), ""))
    except OSError:
        pass
    return out


def class_usage(cls):
    """Strictest measured usage in the class: highest peak against the lowest means.

    An observation written before the guard deleted that job is a partial life, and is skipped.
    A class with no observation of its own (an arm's F-runs before any has run) is sized from
    the whole arm's observations, as it was when the class was the arm.
    """
    try:
        with open(OBSERVATIONS, encoding="utf-8") as fh:
            obs = json.load(fh)
    except (OSError, ValueError):
        return None
    deleted = guard_deleted()

    def usable(members):
        names = {job_name(j, role) for j in members for role in ("calibrate", "run")}
        return [
            o
            for n, o in obs.items()
            if n in names
            and o.get("mean_cpu_cores")
            and o.get("mean_mem_gib")
            and not (n in deleted and (o.get("updated") or "") <= deleted[n])
        ]

    rows = usable([j for j in jobs() if size_class(j) == cls]) or usable(
        arm_members(cls)
    )
    if not rows:
        return None
    return nrp_sizing.Usage(
        mean_cpu_cores=min(o["mean_cpu_cores"] for o in rows),
        mean_mem_gib=min(o["mean_mem_gib"] for o in rows),
        peak_mem_gib=max(o.get("peak_mem_gib") or o["mean_mem_gib"] for o in rows),
    )


def exempt_sized(cls):
    members = arm_members(cls)
    return bool(members) and model_gib(members[0]) <= nrp_sizing.EXEMPT_MEM_GIB


def exempt_class_proven(cls):
    """The arm's calibration pod (its B1 run) ran in the exempt class; that holds for its
    F-runs too, whose memory model is the same arm's."""
    members = arm_members(cls)
    if not members or model_gib(members[0]) > nrp_sizing.EXEMPT_MEM_GIB:
        return False
    return any(job_name(j, "calibrate") in calibrated() for j in members)


def guard_is_running():
    try:
        return time.time() - os.path.getmtime(GUARD_HEARTBEAT) < GUARD_MAX_AGE_S
    except OSError:
        return False


def descriptor(name, script, cpu, mem_gib, role):
    from nats_bursting import JobDescriptor, Resources, Volume

    return JobDescriptor(
        name=name,
        image="python:3.12",
        command=["/bin/bash", "-lc", script],
        resources=Resources(
            cpu=str(cpu), memory=f"{mem_gib}Gi", ephemeral_storage="6Gi"
        ),
        labels={"app": APP, "atlas.io/batch": BATCH, "atlas.io/role": role},
        node_selector=dict(ZONE),
        backoff_limit=0,
        volumes=[Volume(name="data", mount_path="/data", claim_name=PVC)],
    )


def code_descriptor(commit):
    tar = code_tar(commit)
    script = f"""set -euo pipefail
ls -la /data/env/env.tar
if [ -f {tar} ]; then echo "already staged: {tar}"; exit 0; fi
git clone -q --filter=blob:none --no-checkout {REPO} /tmp/src
git -C /tmp/src sparse-checkout set --no-cone {" ".join(PACKAGES)}
git -C /tmp/src checkout -q {commit}
test "$(git -C /tmp/src rev-parse HEAD)" = "{commit}"
mkdir -p /data/pe/code {OUT}
tar -cf {tar}.tmp.$$ -C /tmp/src {" ".join(PACKAGES)}
mv {tar}.tmp.$$ {tar}
echo "staged {tar}"
"""
    return descriptor(f"pe-code-{commit[:12]}", script, 1, 2, "code")


def rowpack_source():
    """``rowpack.py``, written to /tmp by the Job itself: the pod keeps running the registered
    code tar, and the pack helper runs against it."""
    with open(os.path.join(HERE, "rowpack.py"), encoding="utf-8") as f:
        src = f.read()
    if "\nROWPACK_PY\n" in src:
        raise SystemExit("rowpack.py contains its own heredoc delimiter")
    return f"cat > /tmp/rowpack.py <<'ROWPACK_PY'\n{src}\nROWPACK_PY\n"


def stage_descriptor(commit, arm):
    """One exempt-class Job that gathers the rows every run of ``arm`` reads into a pack. It
    waits on CephFS at almost no CPU by design, which the exempt class allows."""
    script = (
        preamble(commit, 1)
        + rowpack_source()
        + f"python /tmp/rowpack.py build --arm {arm} --data-root /data "
        f"--pack {ROWPACK_DIR}/{arm}\n"
    )
    name = "pe-stage-" + re.sub(r"[^a-z0-9-]", "-", arm.lower())
    return descriptor(name, script, 1, 2, "stage")


def run_descriptor(commit, job, cpu, mem_gib, role, rowpack=frozenset()):
    root = "/data"
    script = preamble(commit, cpu)
    if job["arm"] in rowpack:
        # Rebuild the arm's parts locally from its pack; rowpack.py verifies them and exits
        # non-zero (so the run never starts) unless the run would read exactly the pack.
        root = LOCAL_ROOT
        script += rowpack_source() + (
            f"python /tmp/rowpack.py unpack --arm {job['arm']} "
            f"--pack {ROWPACK_DIR}/{job['arm']} --out-root {LOCAL_ROOT}\n"
        )
    script += (
        f"python -m planner_exit.run --arm {job['arm']} --run {job['run']} "
        f"--data-root {root} --out {OUT}\n"
    )
    if len(script) > MAX_COMMAND:
        raise SystemExit(f"{job_name(job, role)}: command is {len(script)} bytes")
    return descriptor(job_name(job, role), script, cpu, mem_gib, role)


def finished_runs():
    try:
        with open(os.path.join(STATE_DIR, "pe-run.json"), encoding="utf-8") as f:
            return set(json.load(f).get("done", []))
    except (OSError, ValueError):
        return set()


def recalibration_jobs(classes):
    """For each class, its first registered run that neither the run pool nor a calibration
    has taken: the one run sent to measure the class afresh."""
    taken = calibrated() | calibration_jobs_on_cluster()
    finished = finished_runs()
    out = []
    for cls in sorted(classes):
        for j in jobs():
            if (
                size_class(j) == cls
                and job_name(j) not in finished
                and job_name(j, "calibrate") not in taken
            ):
                out.append(j)
                break
    return out


def plan(
    commit,
    phase,
    mem_floor=None,
    only=None,
    rowpack=frozenset(),
    recalibrate=frozenset(),
):
    """[(descriptor, why)] for a phase, or SystemExit naming every vetoed job.

    ``mem_floor`` maps a size class to the smallest memory request (GiB) its runs may get:
    the operator's record of an OOM kill at a smaller request (see the module docstring).
    ``only``, when given, is the set of size classes whose runs this phase may send.
    ``rowpack`` is the set of arms whose runs read a row pack (``rowpack.py``) instead of the
    volume. ``recalibrate`` (calibrate phase) is a set of size classes to measure afresh with
    one guarded run each, whatever their old observations say.
    """
    mem_floor = mem_floor or {}
    if phase == "code":
        return [(code_descriptor(commit), "exempt class (1 CPU, 2 GiB)")]
    if phase == "stage":
        if not rowpack:
            raise SystemExit("--phase stage needs --rowpack ARM[,ARM]")
        return [
            (
                stage_descriptor(commit, arm),
                f"exempt class: stages the rows {arm} reads",
            )
            for arm in sorted(rowpack)
        ]
    out, vetoes = [], []
    if phase == "calibrate":
        todo = calibration_jobs() + recalibration_jobs(recalibrate)
    else:
        taken = calibrated() | calibration_jobs_on_cluster()
        # A run the pool already finished is not sized again: the runner skips it, and a
        # class whose whole-life CPU turned out low (wiki1024 B4: 0.13 cores) must not veto
        # the phase for runs that are not going to be sent.
        finished = finished_runs()
        todo = [
            j
            for j in jobs()
            if job_name(j, "calibrate") not in taken and job_name(j) not in finished
        ]
    if only:
        todo = [j for j in todo if size_class(j) in only]
    for j in todo:
        cls = size_class(j)
        usage = class_usage(cls)
        if phase == "calibrate":
            again = cls in recalibrate
            if not again and (usage is not None or exempt_class_proven(cls)):
                continue
            if not guard_is_running():
                vetoes.append(
                    f"{job_name(j, phase)}: unmeasured, and no fresh guard heartbeat"
                )
                continue
            gib = model_gib(j)
            if gib <= nrp_sizing.EXEMPT_MEM_GIB and cls not in mem_floor:
                cpu, mem, why = 1, 2, f"calibrates {cls} (exempt, model {gib:.1f} GiB)"
            else:
                cpu, mem = WANT_CPU, max(int(gib + 0.999), mem_floor.get(cls, 0))
                why = (
                    f"{'re' if again else ''}calibrates {cls} (model {gib:.1f} GiB, "
                    f"request {mem}Gi, under the guard)"
                )
            out.append((run_descriptor(commit, j, cpu, mem, "calibrate", rowpack), why))
            continue
        if usage is not None and usage.peak_mem_gib * EXEMPT_HEADROOM <= (
            nrp_sizing.EXEMPT_MEM_GIB
        ):
            # Measured to fit the exempt class with headroom: policy says a job that
            # fits 1 CPU / 2 GiB goes there, and no utilization floor applies. Sizing
            # it from the calibration request instead left memory under the 20% floor.
            why = (
                f"exempt class: {cls} measured peak {usage.peak_mem_gib:.2f} GiB "
                f"x {EXEMPT_HEADROOM} fits {nrp_sizing.EXEMPT_MEM_GIB:g} GiB"
            )
            out.append((run_descriptor(commit, j, 1, 2, "run", rowpack), why))
            continue
        if exempt_sized(cls) and (usage is not None or exempt_class_proven(cls)):
            why = f"exempt class: {cls} was calibrated at 1 CPU / 2 GiB"
            out.append((run_descriptor(commit, j, 1, 2, "run", rowpack), why))
            continue
        req = nrp_sizing.request_for(usage, WANT_CPU)
        if isinstance(req, nrp_sizing.Refusal):
            vetoes.append(f"{job_name(j)} ({cls}): {req}")
            continue
        cpu, mem = req.cpu, req.memory_gib
        why = str(req)
        if not req.exempt:
            # The calibration request is the memory evidence that held; sampled peaks miss spikes.
            mem = max(mem, int(model_gib(j) + 0.999))
            if cls in mem_floor and mem_floor[cls] > mem:
                mem = mem_floor[cls]
                why += f"; memory raised to the operator's floor {mem}Gi (OOM-killed below it)"
            bad = nrp_sizing.check(cpu, mem, usage)
            if bad:
                vetoes.append(f"{job_name(j)} ({cls}): at {mem}Gi " + "; ".join(bad))
                continue
        if req.exempt:
            cpu, mem = 1, int(nrp_sizing.EXEMPT_MEM_GIB)
        out.append((run_descriptor(commit, j, cpu, mem, "run", rowpack), why))
    if vetoes:
        raise SystemExit("PREFLIGHT VETO\n  " + "\n  ".join(vetoes))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    ap.add_argument(
        "--phase", required=True, choices=("code", "stage", "calibrate", "run")
    )
    ap.add_argument("--maxpar", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--mem-floor",
        default="",
        help="CLASS=GiB[,CLASS=GiB]: smallest memory request for a class whose pod was "
        "OOM-killed at a smaller one; the 20%% rule is still checked",
    )
    ap.add_argument(
        "--only",
        default="",
        help="CLASS[,CLASS]: send only the runs of these size classes (ARM/B or ARM/F)",
    )
    ap.add_argument(
        "--wedge-hours",
        type=float,
        default=12.0,
        help="recycle a job still active after this many hours; set it above the slowest "
        "healthy run",
    )
    ap.add_argument(
        "--rowpack",
        default="",
        help="ARM[,ARM]: these arms' runs read a row pack staged by --phase stage "
        "(rowpack.py) instead of scattered reads from the volume",
    )
    ap.add_argument(
        "--recalibrate",
        default="",
        help="CLASS[,CLASS] (calibrate phase): measure these classes afresh, one guarded "
        "run each, whatever their old observations say",
    )
    a = ap.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit("--commit must be a full 40-hex sha, so the run is pinned")
    if a.wedge_hours <= 0:
        raise SystemExit("--wedge-hours must be positive")

    def known_class(cls):
        arm, _, kind = cls.partition("/")
        return arm in DIMS and kind in ("B", "F")

    floors = {}
    for item in filter(None, a.mem_floor.split(",")):
        cls, _, gib = item.partition("=")
        if not known_class(cls) or not gib.isdigit():
            raise SystemExit(
                f"--mem-floor: expected ARM/B=GiB or ARM/F=GiB with a known arm, got {item!r}"
            )
        floors[cls] = int(gib)
    only = set(filter(None, a.only.split(",")))
    for cls in only:
        if not known_class(cls):
            raise SystemExit(
                f"--only: expected ARM/B or ARM/F with a known arm, got {cls!r}"
            )
    rowpack = frozenset(filter(None, a.rowpack.split(",")))
    for arm in rowpack:
        if arm not in DIMS or SPECS[arm].kind != "npy":
            raise SystemExit(f"--rowpack: {arm!r} is not an npy arm")
    recalibrate = frozenset(filter(None, a.recalibrate.split(",")))
    for cls in recalibrate:
        if not known_class(cls):
            raise SystemExit(
                f"--recalibrate: expected ARM/B or ARM/F with a known arm, got {cls!r}"
            )
    if recalibrate and a.phase != "calibrate":
        raise SystemExit("--recalibrate belongs to --phase calibrate")
    planned = plan(a.commit, a.phase, floors, only, rowpack, recalibrate)
    for d, why in planned:
        print(d.name, d.resources.cpu, d.resources.memory, "|", why, flush=True)
    print(f"{len(planned)} job(s), phase {a.phase}", flush=True)
    if a.dry_run:
        return
    from nats_bursting import Client
    from openvector_bench.nrp_pool import PoolRunner

    built = {d.name: d for d, _ in planned}

    def submit(item):
        with Client() as client:
            return client.submit(built[item["name"]])

    os.makedirs(STATE_DIR, exist_ok=True)
    runner = PoolRunner(
        [dict(name=n) for n in built],
        job_name=lambda it: it["name"],
        submit=submit,
        state_path=os.path.join(STATE_DIR, f"pe-{a.phase}.json"),
        ns=NS,
        maxpar=1 if a.phase in ("code", "stage") else a.maxpar,
        maxtries=3,
        wedge_s=int(a.wedge_hours * 3600),
        pend_s=2700,
    )
    print("PHASE_OK" if runner.run() else "PHASE_PARKED", flush=True)


if __name__ == "__main__":
    main()
