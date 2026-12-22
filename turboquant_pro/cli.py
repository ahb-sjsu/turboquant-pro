"""``tqp`` — the unified turboquant-pro CLI.

One command over the whole toolkit, following the pipeline
``trace -> plan -> compress -> certify -> replay -> monitor``:

    tqp version
    tqp plugin list                 # registered quantizer plugins
    tqp plugin conformance [names]  # run the container-contract conformance kit
    tqp trace <hf-model>            # operator regime -> (A2) discipline per tensor
    tqp probe --npy keys.npy        # (A2) consumer-metric quantizer-family probe
    tqp plan embeddings|kv ...      # recipe + rank-certificate / risk preview
    tqp plan run --artifact x.npy   # control plane: which codec, and the evidence
    tqp plan explain plan.json      # the record, rendered for a person
    tqp plan replay plan.json ...   # re-run the verification, report agreement
    tqp certify --original o.npy --reconstructed r.npy   # rank certificate.json
    tqp replay <claim|all>          # execute claim reproductions from claims.yaml
    tqp monitor --original o.npy --reconstructed r.npy   # production metrics
    tqp anatomy --npy x.npy         # hub anatomy vector (skew alone: non-identifying)
    tqp hubdiff --original o.npy --reconstructed r.npy   # anti-hub/hub-rank oracle

Coherence rule across every command: the acceptance signal is **rank fidelity /
the (A2) consumer metric / a distribution-free certificate** — never
reconstruction cosine on its own. Cosine appears only as a labelled secondary
diagnostic, and where it is the base signal (``monitor``) it is guarded by the
(A2) tangential-fraction / radial-drift statistics, because cosine can read
fine while the ranking the consumer actually uses collapses
(``docs/KV_KEYS_FINDING.md``).

Registered as the ``tqp`` console script; ``turboquant-pro`` remains the
AutoConfig entry point.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from fnmatch import fnmatch

from turboquant_pro.certify_report import (
    _certify_environment,
    _certify_html,
    _certify_reference,
    _certify_summary,
    _sha256_array,
    _verify_recompute,
    _verify_schema,
    _verify_summary,
)
from turboquant_pro.metrics import METRICS


# ------------------------------------------------------------------ commands
def _cmd_version(args: argparse.Namespace) -> int:
    from turboquant_pro import __version__

    print(f"turboquant-pro {__version__}")
    return 0


def _add_version_parser(sub: argparse._SubParsersAction) -> None:
    sub.add_parser("version", help="print the installed version").set_defaults(
        func=_cmd_version
    )


def _cmd_plugin_list(args: argparse.Namespace) -> int:
    from turboquant_pro import available_plugins

    specs = available_plugins(target=args.target)
    if not specs:
        extra = f" for target {args.target!r}" if args.target else ""
        print(f"no quantizer plugins registered{extra}")
        return 0
    name_w = max(len(n) for n in specs)
    tier_w = max(len(s.tier) for s in specs.values())
    print(f"{'NAME':<{name_w}}  {'TIER':<{tier_w}}  TARGETS")
    for name, s in specs.items():
        print(f"{name:<{name_w}}  {s.tier:<{tier_w}}  {', '.join(sorted(s.targets))}")
        if args.verbose and s.description:
            print(f"{'':<{name_w}}    {s.description}")
    return 0


def _cmd_plugin_conformance(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro import available_plugins, create_quantizer, run_conformance

    names = args.names or list(available_plugins(target=args.target))
    if not names:
        print("no plugins to check")
        return 0
    rng = np.random.default_rng(0)
    if args.shape:
        x = rng.standard_normal(tuple(int(d) for d in args.shape.split(","))).astype(
            np.float32
        )
        kv_config: dict = {}
    else:
        # Canonical KV block (B, H, S, D) with a per-head DC offset — the shape the
        # in-tree KV plugins (per_channel keys, polar values) expect, and the DC
        # offset per_channel's whole point. Override with --shape for other plugins.
        h, s, d = args.heads, args.seq, args.dim
        off = rng.uniform(-4.0, 4.0, size=(1, h, 1, d))
        x = (off + rng.standard_normal((1, h, s, d))).astype(np.float32)
        # KV quantizers size their internal rotation/grids to (head_dim, n_heads);
        # build them to match the sample block (ignored by plugins that don't take it).
        kv_config = {"head_dim": d, "n_heads": h}
    any_fail = False
    for name in names:
        print(f"== {name} ==")
        try:
            try:
                q = create_quantizer(name, **kv_config)
            except TypeError:
                q = create_quantizer(name)  # plugin doesn't take head_dim/n_heads
        except ImportError as e:
            # An optional dependency that is not installed (faiss for the faiss
            # codecs) makes a plugin unavailable, not non-conforming.
            print(f"  SKIPPED: optional dependency not installed: {e}")
            continue
        except Exception as e:  # noqa: BLE001 - report, don't crash the whole run
            any_fail = True
            print(f"  ERROR instantiating/running: {type(e).__name__}: {e}")
            continue
        try:
            report = run_conformance(q, x)
        except Exception as e:  # noqa: BLE001 - report, don't crash the whole run
            any_fail = True
            print(f"  ERROR instantiating/running: {type(e).__name__}: {e}")
            continue
        print(report)
        any_fail = any_fail or not report.passed
    return 1 if any_fail else 0


def _add_plugin_parser(sub: argparse._SubParsersAction) -> None:
    # plugin (nested)
    pl = sub.add_parser("plugin", help="quantizer plugin registry + conformance")
    plsub = pl.add_subparsers(dest="plugin_command", required=True)
    pl_list = plsub.add_parser("list", help="list registered plugins")
    pl_list.add_argument(
        "--target", help="filter by target (weight/kv_key/kv_value/embedding)"
    )
    pl_list.add_argument(
        "-v", "--verbose", action="store_true", help="show descriptions"
    )
    pl_list.set_defaults(func=_cmd_plugin_list)
    pl_conf = plsub.add_parser("conformance", help="run the conformance kit")
    pl_conf.add_argument(
        "names", nargs="*", help="plugin names (default: all registered)"
    )
    pl_conf.add_argument("--target", help="only check plugins for this target")
    pl_conf.add_argument("--heads", type=int, default=4, help="KV heads H (default 4)")
    pl_conf.add_argument(
        "--seq", type=int, default=96, help="sequence length S (default 96)"
    )
    pl_conf.add_argument("--dim", type=int, default=64, help="head dim D (default 64)")
    pl_conf.add_argument(
        "--shape", help="explicit comma-separated sample shape (overrides H/S/D)"
    )
    pl_conf.set_defaults(func=_cmd_plugin_conformance)


def _cmd_trace(args: argparse.Namespace) -> int:
    try:
        import torch
        from transformers import AutoConfig, AutoModel
    except ImportError:
        print(
            "tqp trace needs PyTorch + transformers:\n"
            "  pip install 'turboquant-pro[torch]' transformers",
            file=sys.stderr,
        )
        return 2

    from turboquant_pro import QuantTarget, trace_operators

    try:
        target = QuantTarget(args.target)
    except ValueError:
        print(
            f"unknown --target {args.target!r}; choose from "
            f"{[t.value for t in QuantTarget]}",
            file=sys.stderr,
        )
        return 2

    # Build the architecture on the meta device: real module structure and names,
    # zero materialized weights — so tracing a 7B model costs no download/RAM.
    cfg = AutoConfig.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    with torch.device("meta"):
        model = AutoModel.from_config(cfg, trust_remote_code=args.trust_remote_code)

    plan = trace_operators(model, prefer=args.prefer)
    tensors = plan.tensors
    if not tensors:
        print("no quantizable tensors found")
        return 0

    print(
        f"# {args.model}  (target={target.value}, prefer={args.prefer}, "
        f"fx-traced={plan.traced}, tensors={len(tensors)})"
    )
    by_regime: Counter[str] = Counter()
    by_family: Counter[str] = Counter()
    for name, t in tensors.items():
        disc = t.discipline(target)
        by_regime[t.regime.value] += 1
        by_family[disc.family] += 1
        if args.verbose:
            print(
                f"{name}\n"
                f"    regime={t.regime.value} (conf {t.confidence:.2f}) "
                f"-> family={disc.family} protect_dc={disc.protect_dc} "
                f"sens={disc.sensitivity}"
            )
    print("\nregime distribution:")
    for r, n in by_regime.most_common():
        print(f"  {r:<16} {n}")
    print("(A2) discipline family distribution:")
    for f, n in by_family.most_common():
        print(f"  {f:<16} {n}")
    if not args.verbose:
        print("\n(pass --verbose for the per-tensor table)")
    return 0


def _add_trace_parser(sub: argparse._SubParsersAction) -> None:
    # trace
    tr = sub.add_parser(
        "trace", help="operator-regime -> (A2) discipline for an HF model"
    )
    tr.add_argument("model", help="Hugging Face model id or local path")
    tr.add_argument(
        "--target",
        default="weight",
        help="quantization target: weight | kv_activation (default weight)",
    )
    tr.add_argument(
        "--prefer",
        default="auto",
        choices=["auto", "structural", "fx"],
        help="tracing strategy (default auto)",
    )
    tr.add_argument(
        "--trust-remote-code", action="store_true", help="allow custom model code"
    )
    tr.add_argument("-v", "--verbose", action="store_true", help="per-tensor table")
    tr.set_defaults(func=_cmd_trace)


_PROBE_CONSUMERS = ("cosine", "l2", "attention_logits")


def _demo_probe_batch(kind: str, seed: int):
    """A labeled synthetic batch for `tqp probe --demo` (illustration, not data)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n, d = 512, 64
    if kind == "isotropic":
        # Directions spread over the sphere: both families track the consumer.
        return rng.standard_normal((n, d)).astype(np.float32)
    # "dc_offset": the v1.2.0 KV-keys regime — a large shared per-channel offset
    # with tiny informative directions riding on top. Displacements read fully
    # tangential, yet per-vector polar quantization rounds the informative angle
    # away (its cell swamps the signal) while per-channel affine keeps it.
    offset = rng.uniform(-6.0, 6.0, size=(1, d))
    signal = 0.15 * rng.standard_normal((n, d))
    return (offset + signal).astype(np.float32)


def _cmd_probe(args: argparse.Namespace) -> int:
    import json

    import numpy as np

    from turboquant_pro import probe_quotient

    if args.demo:
        batch = _demo_probe_batch(args.demo, args.seed)
        source = f"demo:{args.demo} (SYNTHETIC illustration, not measured data)"
    elif args.npy:
        try:
            batch = np.asarray(np.load(args.npy))
        except Exception as e:  # noqa: BLE001
            print(f"probe: cannot load {args.npy!r}: {e}", file=sys.stderr)
            return 2
        source = args.npy
    else:
        print(
            "tqp probe needs input: --npy PATH or --demo {isotropic,dc_offset}",
            file=sys.stderr,
        )
        return 2

    note = ""
    if batch.ndim > 2:
        flat = batch.reshape(-1, batch.shape[-1])
        note = f" [reshaped {batch.shape} -> {flat.shape}, rows = last-axis vectors]"
        batch = flat

    queries = None
    if args.queries:
        try:
            queries = np.asarray(np.load(args.queries))
        except Exception as e:  # noqa: BLE001
            print(f"probe: cannot load {args.queries!r}: {e}", file=sys.stderr)
            return 2
        if queries.ndim > 2:
            queries = queries.reshape(-1, queries.shape[-1])

    try:
        result = probe_quotient(
            batch,
            consumer=args.consumer,
            queries=queries,
            bits=args.bits,
            seed=args.seed,
        )
    except ValueError as e:
        print(f"probe: {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
        return 0

    print(f"# tqp probe  source={source}{note}")
    print(f"consumer={result.consumer}  bits={args.bits}")
    print(f"  spearman(polar)        = {result.spearman_polar:.4f}")
    print(f"  spearman(per_channel)  = {result.spearman_per_channel:.4f}")
    print(f"  margin                 = {result.margin:.4f}")
    print(f"  median tangential frac = {result.median_tangential_fraction:.4f}")
    print(f"  median unit displace   = {result.median_unit_displacement:.4f}")
    print(f"=> recommend: {result.recommendation}")
    print(
        "(calibration-time family selection; validate the shipped path "
        "end-to-end. Probe guards direction-concentration failures; pair with "
        "`tqp monitor` for radial drift in production.)"
    )
    return 0


def _add_probe_parser(sub: argparse._SubParsersAction) -> None:
    # probe — (A2) consumer-metric quantizer-family selection
    pr = sub.add_parser(
        "probe", help="(A2) consumer-metric quantizer-family probe (a2_probe)"
    )
    pr.add_argument("--npy", help="path to a .npy batch, shape (n, d) or (..., d)")
    pr.add_argument(
        "--demo",
        choices=["isotropic", "dc_offset"],
        help="use a labeled SYNTHETIC batch instead of --npy (illustration)",
    )
    pr.add_argument(
        "--consumer",
        choices=_PROBE_CONSUMERS,
        default="cosine",
        help="downstream metric (default cosine; attention keys use "
        "attention_logits)",
    )
    pr.add_argument("--queries", help="optional .npy of query vectors (n, d)")
    pr.add_argument("--bits", type=int, default=4, help="probe bit budget (default 4)")
    pr.add_argument("--seed", type=int, default=0, help="determinism seed (default 0)")
    pr.add_argument("--json", action="store_true", help="emit the result as JSON")
    pr.set_defaults(func=_cmd_probe)


def _cmd_monitor(args: argparse.Namespace) -> int:
    import json

    import numpy as np

    from turboquant_pro import QualityMonitor

    try:
        orig = np.asarray(np.load(args.original))
        recon = np.asarray(np.load(args.reconstructed))
    except Exception as e:  # noqa: BLE001
        print(f"monitor: cannot load inputs: {e}", file=sys.stderr)
        return 2
    if orig.shape != recon.shape:
        print(
            f"monitor: shape mismatch — original {orig.shape} != "
            f"reconstructed {recon.shape}",
            file=sys.stderr,
        )
        return 2
    if orig.ndim == 1:
        orig, recon = orig[None, :], recon[None, :]
    elif orig.ndim > 2:
        orig = orig.reshape(-1, orig.shape[-1])
        recon = recon.reshape(-1, recon.shape[-1])

    contract = None
    if getattr(args, "observer", None):
        contract = _load_observer_or_none(args.observer, "monitor")
        if contract is None:
            return 2
    certificate = None
    if getattr(args, "certificate", None):
        try:
            with open(args.certificate, encoding="utf-8") as f:
                certificate = json.load(f)
        except (OSError, ValueError) as e:
            print(f"monitor: cannot read {args.certificate!r}: {e}", file=sys.stderr)
            return 2
        if not certificate.get("validity"):
            print(
                f"monitor: {args.certificate!r} has no validity section: it recorded "
                "nothing a monitor could check (certify with --validity, --strata, "
                "--observer or --reference)",
                file=sys.stderr,
            )
            return 2

    mon = QualityMonitor(
        quality_floor=args.floor,
        window_size=args.window,
        tangential_floor=args.tangential_floor,
        certificate=certificate,
        contract=contract,
    )
    mon.record_batch(orig.astype(np.float64), recon.astype(np.float64))
    metrics = mon.metrics_dict()
    stats = mon.stats()
    status = mon.certificate_status(refresh=True) if certificate is not None else None

    observer = None
    if contract is not None:
        req = contract.requirements or {}
        observer = {
            "observer": contract.observer,
            "sha256": contract.digest(),
            "declared_floor": req.get("floor"),
            "declared_worst_stratum_minimum": req.get("worst_stratum_minimum"),
            # the monitor's own signal is cosine between original and
            # reconstructed vectors; the contract's floor is on the consumer's
            # metric, which this command does not measure
            "floor_enforced": False,
            "floor_note": (
                "the monitor measures cosine similarity, not the contract's "
                f"floor metric ({(req.get('floor') or {}).get('metric', 'none')}); "
                "the floor is reported, not enforced"
            ),
        }

    if args.format == "json":
        out = dict(metrics)
        if observer is not None:
            out["observer"] = observer
        if status is not None:
            out["certificate"] = status
        print(json.dumps(out, indent=2))
    elif args.format == "prometheus":
        for k, v in metrics.items():
            print(f"# TYPE {k} gauge")
            print(f"{k} {v}")
    else:  # text
        for k, v in stats.items():
            print(f"{k:34} {v}")
        if observer is not None:
            print(f"{'observer':34} {observer['observer']} ({observer['sha256'][:12]})")
            print(f"{'declared_floor':34} {observer['declared_floor']}")
            print(f"{'floor_note':34} {observer['floor_note']}")
        if status is not None:
            print(f"{'certificate':34} {status['status']} ({status['reason']})")
    # Exit non-zero when unhealthy — cosine below floor OR (A2) tangential
    # collapse — and when a monitored certificate is STALE, so `tqp monitor`
    # gates on the same coherent signals as is_healthy and the certificate.
    stale = status is not None and status["status"] == "STALE"
    return 0 if stats["is_healthy"] and not stale else 1


def _add_monitor_parser(sub: argparse._SubParsersAction) -> None:
    # monitor — QualityMonitor metrics from original/reconstructed pairs
    mo = sub.add_parser(
        "monitor", help="QualityMonitor metrics (JSON/Prometheus) from orig/recon"
    )
    mo.add_argument("--original", required=True, help=".npy of original vectors")
    mo.add_argument(
        "--reconstructed", required=True, help=".npy of reconstructed vectors"
    )
    mo.add_argument(
        "--floor", type=float, default=0.95, help="quality floor (default 0.95)"
    )
    mo.add_argument(
        "--window", type=int, default=1000, help="rolling window (default 1000)"
    )
    mo.add_argument(
        "--tangential-floor",
        type=float,
        default=0.0,
        help="(A2) noncollapse floor: health also requires the median tangential "
        "fraction >= this (default 0.0 = off; the directional (A2) drift guard is "
        "always on)",
    )
    mo.add_argument(
        "--observer",
        metavar="CONTRACT",
        help="observer contract (.tqo): validated first (exit 2 if it does not "
        "validate), named in the report with its hash and declared floor. The "
        "floor is reported, not enforced: this command measures cosine, not the "
        "contract's metric",
    )
    mo.add_argument(
        "--certificate",
        metavar="CERT",
        help="a certificate.json with a validity section: checked against the "
        "contract (when given) and the coverage of this window; exit 1 when it "
        "is STALE",
    )
    mo.add_argument(
        "--format",
        choices=["json", "prometheus", "text"],
        default="json",
        help="output format (default json); the observer and certificate "
        "sections appear in json and text, the certificate gauges in prometheus",
    )
    mo.set_defaults(func=_cmd_monitor)


def _json_safe(obj):
    """Recursively replace non-finite floats with ``None`` so emitted JSON is
    spec-valid.

    Python's ``json`` emits bare ``NaN`` / ``Infinity`` by default — not valid
    JSON, and rejected by strict validators and many parsers. A non-finite
    measurement (e.g. a NaN distortion ``kappa`` on a degenerate corpus) is a
    real, meaningful outcome, so it is serialized as JSON ``null`` rather than
    dropped. ``np.float64`` is a ``float`` subclass and is covered; keys are left
    untouched.
    """
    import math

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _stamped(doc):
    """``doc`` with an ``invocation`` block (:mod:`turboquant_pro.invocation`) when
    this is a run through :func:`main` and it has none yet; otherwise ``doc``."""
    if isinstance(doc, dict) and _ARGV is not None and "invocation" not in doc:
        from .invocation import invocation

        return {**doc, "invocation": invocation(_ARGV)}
    return doc


def _emit_doc(doc: dict, out: str | None, fmt: str, summary: str) -> bool:
    """Emit a result document: write to ``out`` (+summary), or print per ``fmt``.

    All emitted JSON is spec-valid: non-finite floats become ``null`` (see
    :func:`_json_safe`) and ``allow_nan=False`` is a hard guard against any that
    slip through, so a `tqp` JSON artifact never contains bare ``NaN``.

    Every JSON document is stamped with an ``invocation`` block (argv, cwd,
    tool version, source commit, UTC time: :mod:`turboquant_pro.invocation`), so
    an artifact records how to reproduce it. Only a run through :func:`main`
    stamps one; a document that already has the block keeps it.

    Returns False only when an ``--out`` write fails (caller should exit 2).
    """
    import json

    doc = _json_safe(_stamped(doc))
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2, allow_nan=False)
        except OSError as e:
            print(f"cannot write {out!r}: {e}", file=sys.stderr)
            return False
        print(f"wrote {out}")
        print(summary)
    elif fmt == "json":
        print(json.dumps(doc, indent=2, allow_nan=False))
    else:
        print(summary)
    return True


def _cmd_certify(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro import __version__, certificate_from_embeddings

    try:
        orig = np.asarray(np.load(args.original))
        recon = np.asarray(np.load(args.reconstructed))
    except Exception as e:  # noqa: BLE001
        print(f"certify: cannot load inputs: {e}", file=sys.stderr)
        return 2
    orig_shape, recon_shape = orig.shape, recon.shape
    if orig.ndim > 2:
        orig = orig.reshape(-1, orig.shape[-1])
        recon = recon.reshape(-1, recon.shape[-1])
    if orig.shape != recon.shape:
        print(
            f"certify: shape mismatch — original {orig_shape} != "
            f"reconstructed {recon_shape}",
            file=sys.stderr,
        )
        return 2
    if orig.ndim != 2 or orig.shape[0] < 2:
        print(
            f"certify: need at least 2 vectors of shape (n, d); got {orig.shape}",
            file=sys.stderr,
        )
        return 2

    cert = certificate_from_embeddings(
        orig, recon, n_anchors=args.anchors, metric=args.metric, seed=args.seed
    )

    tau = cert.tau_floor
    if args.min_tau is not None:
        passed = bool(np.isfinite(tau) and tau >= args.min_tau)
        interp = (
            f"PASS: Kendall tau floor {tau:.4f} >= min-tau {args.min_tau}"
            if passed
            else f"FAIL: Kendall tau floor {tau:.4f} < min-tau {args.min_tau} "
            "— uncertified at this setting: validate or rerank"
        )
    else:
        passed = not cert.vacuous
        interp = (
            f"certifies Kendall tau >= {tau:.4f}, Spearman rho >= "
            f"{cert.spearman_floor:.4f} (on the measured pairs; no "
            "distributional assumption; sampling error not included)"
            if passed
            else (
                "VACUOUS: the tail penalty of the percentile band removes the "
                "floor — uncertified at this setting: validate or rerank"
                if cert.tau_floor_central > 0.0
                else "VACUOUS: distances concentrate; no floor at this distortion "
                "— uncertified at this setting: validate or rerank"
            )
        )

    doc = {
        "schema": "turboquant-pro/rank-certificate",
        "schema_version": 1,
        "tool_version": __version__,
        "created_utc": _now_utc(),
        "inputs": {
            "original": {
                "path": args.original,
                "shape": list(orig_shape),
                "dtype": str(orig.dtype),
                "sha256": _sha256_array(orig),
            },
            "reconstructed": {
                "path": args.reconstructed,
                "shape": list(recon_shape),
                "dtype": str(recon.dtype),
                "sha256": _sha256_array(recon),
            },
        },
        "params": {"metric": args.metric, "n_anchors": args.anchors, "seed": args.seed},
        "certificate": cert.as_dict(),
        "interpretation": interp,
        "passed": passed,
    }

    # Optional richer envelope (additive; schema_version stays 1).
    if getattr(args, "task", None):
        doc["task"] = {"kind": args.task_kind, "target": args.task}
    if getattr(args, "environment", False):
        doc["environment"] = _certify_environment()
    if getattr(args, "limitation", None):
        doc["limitations"] = list(args.limitation)
    contract = None
    if getattr(args, "observer", None):
        contract = _load_observer_or_none(args.observer, "certify")
        if contract is None:
            return 2
        doc["observer"] = contract.reference()
    operator_out: dict = {}
    if getattr(args, "reference", None):
        try:
            doc["reference"] = _certify_reference(args, orig, recon, operator_out)
        except Exception as e:  # noqa: BLE001 - a bad provider must not
            # silently drop the section, or the certificate would look like
            # one that was never asked for a reference
            print(f"--reference failed: {e}", file=sys.stderr)
            return 2
    area_map = None
    if getattr(args, "strata", None) or getattr(args, "by", None):
        try:
            area_map = _resolve_area_map(args, orig)
        except (OSError, ValueError) as e:
            print(f"certify: area map: {e}", file=sys.stderr)
            return 2
    if (
        getattr(args, "validity", False)
        or contract is not None
        or operator_out
        or area_map is not None
    ):
        # what the certificate depends on, recorded so `tqp verify` can later
        # find it no longer applicable (docs/DESIGN_certificate_expiry.md)
        from turboquant_pro.validity import validity_section

        operator = operator_out.get("operator")
        if operator is None and contract is not None:
            from turboquant_pro.refinement import observer_operator

            try:
                operator = observer_operator(contract, orig)
            except Exception as e:  # noqa: BLE001
                print(f"certify: observer operator failed: {e}", file=sys.stderr)
                return 2
        try:
            doc["validity"] = validity_section(
                observer_sha256=contract.digest() if contract is not None else None,
                reference=doc.get("reference"),
                operator=operator,
                sample=orig,
                area_map=area_map,
            )
        except ValueError as e:
            print(f"certify: validity: {e}", file=sys.stderr)
            return 2

    if getattr(args, "html", None):
        try:
            with open(args.html, "w", encoding="utf-8") as f:
                f.write(_certify_html(doc))
            print(f"wrote {args.html}")
        except OSError as e:
            print(f"cannot write {args.html!r}: {e}", file=sys.stderr)
            return 2

    if not _emit_doc(doc, args.out, args.format, _certify_summary(doc)):
        return 2
    return 0 if passed else 1


def _add_certify_parser(sub: argparse._SubParsersAction) -> None:
    # certify — distribution-free rank certificate as certificate.json
    ce = sub.add_parser(
        "certify", help="emit a distribution-free rank certificate (certificate.json)"
    )
    ce.add_argument("--original", required=True, help=".npy of original embeddings")
    ce.add_argument(
        "--reconstructed", required=True, help=".npy of reconstructed embeddings"
    )
    ce.add_argument(
        "--metric",
        choices=["cosine", "l2"],
        default="cosine",
        help="ranking metric to certify (default cosine)",
    )
    ce.add_argument(
        "--anchors", type=int, default=200, help="anchor rows to sample (default 200)"
    )
    ce.add_argument("--seed", type=int, default=0, help="anchor-sampling seed")
    ce.add_argument(
        "--min-tau",
        type=float,
        default=None,
        help="gate: exit 1 unless the Kendall tau floor is >= this "
        "(default: exit 1 only when the certificate is vacuous)",
    )
    ce.add_argument(
        "--out", help="write certificate.json here (default: stdout per --format)"
    )
    ce.add_argument(
        "--format",
        choices=["json", "text"],
        default="json",
        help="stdout format when --out is not given (default json)",
    )
    ce.add_argument(
        "--task",
        help="declare the downstream target (e.g. 'recall@10 >= 0.995') — adds a "
        "task section to the certificate",
    )
    ce.add_argument(
        "--task-kind", default="retrieval", help="task kind (default retrieval)"
    )
    ce.add_argument(
        "--environment",
        action="store_true",
        help="stamp an environment section (tool/python/numpy/platform/git/hardware)",
    )
    ce.add_argument(
        "--limitation",
        action="append",
        help="record a scope caveat (repeatable) as a limitations entry",
    )
    ce.add_argument(
        "--reference",
        metavar="PROVIDER",
        help="compute the consumer-relative distortion tr(P_C.Sigma_delta) "
        "against a registered read-operator provider (e.g. identity, "
        "declared, attention_analytic, readscope_blind) and record which "
        "reference it was computed against",
    )
    ce.add_argument(
        "--reference-config",
        metavar="JSON",
        help="JSON object of keyword arguments for the read-operator "
        "provider, e.g. '{\"n_probe_keys\": 16}'",
    )
    ce.add_argument("--html", help="also write a readable HTML report here")
    ce.add_argument(
        "--observer",
        metavar="CONTRACT",
        help="observer contract (.tqo) this certificate is issued for; the "
        "certificate records its name and content hash (additive section)",
    )
    ce.add_argument(
        "--validity",
        action="store_true",
        help="record what the certificate depends on (a sketch of the reference "
        "operator, the certified sample's moments, the thresholds) so `tqp "
        "verify --data` can later find it no longer applicable; implied by "
        "--observer, --reference and --strata",
    )
    ce.add_argument(
        "--strata",
        metavar="SPEC",
        help="also record the certified sample's areas (kmeans:N, or a saved "
        "tqp-area-map/1 JSON built on --original) so `tqp verify --data` can "
        "find data in regions the certificate did not cover",
    )
    ce.add_argument(
        "--by",
        metavar="KEY",
        help="areas from per-row metadata: with --labels, one label per "
        "--original row",
    )
    ce.add_argument("--labels", help=".npy or text file of per-row labels for --by")
    ce.set_defaults(func=_cmd_certify)


def _cmd_verify(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro import __version__

    try:
        with open(args.certificate, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        print(f"verify: cannot read {args.certificate!r}: {e}", file=sys.stderr)
        return 2

    if bool(args.original) != bool(args.reconstructed):
        print(
            "verify: --original and --reconstructed must be given together to "
            "recompute; ignoring the lone one and checking schema only",
            file=sys.stderr,
        )

    problems = _verify_schema(doc)
    checks: dict = {"schema_ok": not problems, "schema_problems": problems}
    recompute = None
    if args.original and args.reconstructed:
        recompute = _verify_recompute(doc, args)
        checks["recompute"] = recompute

    match_ok = (
        recompute is None or recompute.get("skipped") or recompute.get("match") is True
    )
    observer_ok = True
    contract = None
    if getattr(args, "observer", None):
        contract = _load_observer_or_none(args.observer, "verify")
        if contract is None:
            return 2
        named = doc.get("observer") or {}
        observer_ok = named.get("sha256") == contract.digest()
        checks["observer"] = {
            "path": args.observer,
            "contract_sha256": contract.digest(),
            "certificate_sha256": named.get("sha256"),
            "match": observer_ok,
            "reason": (
                None
                if observer_ok
                else (
                    "certificate names no observer"
                    if not named
                    else "certificate was issued for a different observer contract"
                )
            ),
        }
    verified = (not problems) and match_ok and observer_ok

    # is the certificate still applicable: the observer's read geometry and
    # the data's coverage against what it recorded at issue
    from turboquant_pro.validity import check_validity, validity_summary

    data = queries = None
    if getattr(args, "data", None):
        data = _load_npy(args.data, "data")
        if getattr(args, "queries", None):
            queries = _load_npy(args.queries, "queries")
    inputs_ok = None
    if recompute is not None and not recompute.get("skipped"):
        inputs_ok = bool(recompute.get("hashes_ok"))
    try:
        validity = check_validity(
            doc, contract=contract, data=data, queries=queries, inputs_ok=inputs_ok
        )
    except Exception as e:  # noqa: BLE001 - a check that cannot run is
        # reported, not swallowed into VALID
        print(f"verify: validity check failed: {e}", file=sys.stderr)
        return 2
    applicable = bool(validity["applicable"])

    result = {
        "schema": "turboquant-pro/verification",
        "schema_version": 1,
        "tool_version": __version__,
        "created_utc": _now_utc(),
        "certificate": {
            "path": args.certificate,
            "schema": doc.get("schema"),
            "tool_version": doc.get("tool_version"),
        },
        "checks": checks,
        "verified": verified,
        "validity": validity,
        "applicable": applicable,
    }
    summary = _verify_summary(result) + "\n" + validity_summary(validity)
    if not _emit_doc(result, args.out, args.format, summary):
        return 2
    return 0 if (verified and applicable) else 1


def _add_verify_parser(sub: argparse._SubParsersAction) -> None:
    vf = sub.add_parser(
        "verify",
        help="verify a certificate.json — schema/self-consistency always, plus "
        "recompute vs inputs when --original/--reconstructed are given",
    )
    vf.add_argument(
        "certificate", help="path to a certificate.json (from `tqp certify`)"
    )
    vf.add_argument(
        "--original", help=".npy of original embeddings (enables recompute)"
    )
    vf.add_argument(
        "--reconstructed", help=".npy of reconstructed embeddings (enables recompute)"
    )
    vf.add_argument(
        "--atol", type=float, default=1e-6, help="abs tolerance on recomputed floors"
    )
    vf.add_argument(
        "--rtol", type=float, default=1e-4, help="rel tolerance on recomputed floors"
    )
    vf.add_argument(
        "--observer",
        metavar="CONTRACT",
        help="observer contract (.tqo) the certificate must have been issued "
        "for; verification fails when the certificate names no observer or "
        "a different content hash",
    )
    vf.add_argument(
        "--data",
        metavar="PATH",
        help=".npy sample of the current serving distribution: checks the "
        "observer's read geometry and the data's coverage against what the "
        "certificate recorded at issue (its validity section)",
    )
    vf.add_argument(
        "--queries",
        metavar="PATH",
        help=".npy query sample, for rebuilding a retrieval consumer's operator",
    )
    vf.add_argument("--out", help="write the verification report here")
    vf.add_argument(
        "--format",
        choices=["json", "text"],
        default="text",
        help="stdout format when --out is not given (default text)",
    )
    vf.set_defaults(func=_cmd_verify)


def _now_utc() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _preview_certificate(emb, config: dict, seed: int):
    """Roundtrip an eval sample under ``config`` and return a rank certificate.

    The planner's acceptance signal is rank fidelity (a distribution-free
    Kendall/Spearman floor), not reconstruction cosine — cosine is the promise
    this project shows can read fine while ranking collapses.
    """
    import numpy as np

    from turboquant_pro import certificate_from_embeddings
    from turboquant_pro.auto_compress import fit_pca, split_eval_fit
    from turboquant_pro.pgvector import TurboQuantPGVector

    dim = emb.shape[1]
    pca_dim = config.get("pca_dim")
    bits = config.get("bits")
    eval_idx, fit_idx, _ = split_eval_fit(len(emb), 600, np.random.default_rng(seed))
    sample = emb[eval_idx]
    if pca_dim is not None and pca_dim < dim:
        pca = fit_pca(emb[fit_idx], pca_dim)
        if config.get("weighted"):
            pipe = pca.with_weighted_quantizer(
                avg_bits=config.get("avg_bits", 3.0), seed=seed
            )
        else:
            pipe = pca.with_quantizer(bits=bits, seed=seed)
        recon = np.stack([pipe.decompress(pipe.compress(v)) for v in sample])
    else:
        tq = TurboQuantPGVector(dim=dim, bits=bits, seed=seed)
        recon = np.stack(
            [tq.decompress_embedding(tq.compress_embedding(v)) for v in sample]
        )
    return certificate_from_embeddings(sample, recon, metric="cosine", seed=seed)


def _plan_emb_summary(doc: dict) -> str:
    r = doc["recommended"]
    cp = doc["certificate_preview"]
    lines = [
        f"# tqp plan embeddings  target={doc['constraints']['target']!r}"
        + (
            f"  <= {doc['constraints']['max_bytes_per_vector']} B/vec"
            if doc["constraints"]["max_bytes_per_vector"] is not None
            else ""
        ),
        f"recommended: {r.get('label', '?')}  "
        f"ratio={r.get('ratio')}x  {r.get('bytes_per_vector')} B/vec",
    ]
    if "tau_floor" in cp:
        lines.append(
            f"  rank floor (cosine ranking): Kendall tau >= {cp['tau_floor']:.4f}, "
            f"Spearman rho >= {cp['spearman_floor']:.4f}"
            + ("  [VACUOUS: validate or rerank]" if cp.get("vacuous") else "")
        )
    else:
        lines.append(f"  rank certificate preview unavailable: {cp.get('error')}")
    lines.append(
        f"  [diagnostic only] reconstruction mean_cosine = "
        f"{r.get('mean_cosine'):.4f}"
    )
    lines.append(f"alternatives on the Pareto frontier: {len(doc['alternatives'])}")
    for flag in doc["risk_flags"]:
        lines.append(f"  ! {flag}")
    lines.append(f"reproduce: {doc['reproduction']}")
    return "\n".join(lines)


def _cmd_plan_embeddings(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro import __version__, auto_compress
    from turboquant_pro.auto_compress import select_candidate

    try:
        emb = np.asarray(np.load(args.embeddings))
    except Exception as e:  # noqa: BLE001
        print(f"plan embeddings: cannot load {args.embeddings!r}: {e}", file=sys.stderr)
        return 2
    in_shape = emb.shape
    if emb.ndim > 2:
        emb = emb.reshape(-1, emb.shape[-1])
    if emb.ndim != 2 or emb.shape[0] < 2:
        print(
            f"plan embeddings: need (n, d) embeddings; got {in_shape}", file=sys.stderr
        )
        return 2
    dim = emb.shape[1]

    try:
        result = auto_compress(
            emb,
            target=args.target,
            sample_size=args.sample,
            seed=args.seed,
            verbose=False,
        )
    except ValueError as e:
        print(f"plan embeddings: {e}", file=sys.stderr)
        return 2

    def _bpv(ratio: float) -> float:
        return round((dim * 4.0) / ratio, 2) if ratio else float("inf")

    frontier = [{**c, "bytes_per_vector": _bpv(c["ratio"])} for c in result.candidates]
    recommended = {**result.config, "bytes_per_vector": _bpv(result.ratio)}

    risk_flags: list[str] = []
    met_target = result.met_target
    passed = True
    budget = args.max_bytes_per_vector
    if budget is not None:
        eligible = [c for c in frontier if c["bytes_per_vector"] <= budget]
        if eligible:
            # Selected on the declared target's metric, never on cosine (#356).
            recommended, met_target = select_candidate(eligible, args.target)
        else:
            risk_flags.append(
                f"no recipe fits {budget} bytes/vector; showing the smallest"
            )
            recommended = min(frontier, key=lambda c: c["bytes_per_vector"])
            passed = False
    if not met_target:
        risk_flags.append(
            f"no recipe meets the target {args.target!r}"
            + (" within the byte budget" if budget is not None else "")
            + "; the recommendation is the best found, not an accepted recipe"
        )
        passed = False
    for sk in result.skipped:
        risk_flags.append(f"PCA-{sk['pca_dim']} not tried: {sk['reason']}")
    if result.fit_overlaps_eval:
        risk_flags.append(
            f"only {emb.shape[0]} rows: PCA was fitted on the evaluation rows, so "
            "measured quality is optimistic"
        )

    if len(frontier) < 2:
        risk_flags.append("thin Pareto frontier — few viable recipes at this target")

    # Acceptance signal = a distribution-free rank certificate, NOT cosine.
    try:
        cert = _preview_certificate(emb, recommended, args.seed)
        preview = {
            "metric": "cosine",
            "tau_floor": round(float(cert.tau_floor), 6),
            "spearman_floor": round(float(cert.spearman_floor), 6),
            "kappa": round(float(cert.kappa), 6),
            "vacuous": bool(cert.vacuous),
            "rerank_required": bool(cert.rerank_required),
        }
        if cert.vacuous:
            risk_flags.append(
                "rank certificate is vacuous — single-stage rank fidelity is not "
                "certifiable; validate at this setting or rerank"
            )
            passed = False
    except Exception as e:  # noqa: BLE001 - preview must never crash the plan
        # ...but a preview that could not run is not a pass (fail closed).
        preview = {"error": f"{type(e).__name__}: {e}"}
        risk_flags.append("rank certificate preview failed; the plan is not accepted")
        passed = False

    doc = {
        "schema": "turboquant-pro/embedding-plan",
        "schema_version": 1,
        "tool_version": __version__,
        "created_utc": _now_utc(),
        "input": {
            "path": args.embeddings,
            "shape": list(in_shape),
            "dtype": str(emb.dtype),
        },
        "constraints": {
            "target": args.target,
            "max_bytes_per_vector": budget,
        },
        "recommended": recommended,
        "certificate_preview": preview,
        "alternatives": frontier,
        "risk_flags": risk_flags,
        "met_target": bool(met_target),
        "eval_rows": int(len(result.compressed)),
        "fit_overlaps_eval": bool(result.fit_overlaps_eval),
        "skipped": list(result.skipped),
        "note": (
            "Recipes are measured on rows held out of the PCA fit and selected on "
            "the target's own metric: a measured recall@k for a recall target, "
            "recall@10 for a ratio target (cosine only when the target names "
            "it). The plan passes only when the recommended recipe meets the "
            "target, fits the budget, and the distribution-free rank-certificate "
            "preview ran and is not vacuous; reconstruction cosine is reported "
            "only as a labelled diagnostic. Validate the final build with "
            "`tqp certify`."
        ),
        "reproduction": (
            "compress with the recommended recipe, then: "
            f"tqp certify --original {args.embeddings} "
            "--reconstructed <recon>.npy --metric cosine"
        ),
        "passed": passed,
    }
    if not _emit_doc(doc, args.out, args.format, _plan_emb_summary(doc)):
        return 2
    return 0 if passed else 1


def _plan_kv_summary(doc: dict) -> str:
    p = doc["policy"]
    lines = [
        f"# tqp plan kv  model={p['model']}  target={p['target']}",
        f"  {p['target_description']}",
        f"  keys  = {p['key_bits']}-bit   values = {p['value_bits']}-bit   "
        f"rope_aware={p['rope_aware']}",
        f"  head_dim={p['head_dim']}  n_kv_heads={p['n_kv_heads']}  "
        f"n_layers={p['n_layers']}  max_seq_len={p['max_seq_len']}",
        f"  est. KV cache = {p['estimated_kv_cache_gb']} GB  "
        f"({p['compression_ratio']}x, saves {p['saved_gb']} GB)",
    ]
    for flag in doc["risk_flags"]:
        lines.append(f"  ! {flag}")
    lines.append(f"reproduce: {doc['reproduction']}")
    return "\n".join(lines)


def _cmd_plan_weights(args: argparse.Namespace) -> int:
    """Exact mixed-precision weight allocation from a cost table (MCKP)."""
    import json

    from turboquant_pro import __version__
    from turboquant_pro import weight_plan as W

    try:
        table = W.CostTable.from_dict(json.load(open(args.costs, encoding="utf-8")))

        pins = {}
        pin_specs = {}

        for spec in args.pin:
            try:
                name, bits_text = spec.split("=", 1)
                bits = int(bits_text)
            except ValueError:
                raise ValueError(
                    f"invalid --pin {spec!r}; expected NAME=BITS"
                ) from None

            matches = [n for n in table.costs if fnmatch(n, name)]

            if not matches:
                raise ValueError(f"--pin {spec!r} matched no matrix")

            for matrix_name in matches:
                if pins.get(matrix_name, bits) != bits:
                    raise ValueError(
                        f"--pin {pin_specs[matrix_name]!r} and --pin {spec!r} "
                        f"conflict: {matrix_name!r} is pinned to "
                        f"{pins[matrix_name]} bits and to {bits} bits"
                    )

                pins[matrix_name] = bits
                pin_specs[matrix_name] = spec

        for matrix_name, bits in pins.items():
            if bits not in table.costs[matrix_name]:
                offered = sorted(table.costs[matrix_name])
                raise ValueError(
                    f"--pin {pin_specs[matrix_name]!r}: {matrix_name!r} "
                    f"does not offer {bits} bits; "
                    f"available: {offered}"
                )

            table = W.pin(table, matrix_name, bits)

        if (args.bytes is None) == (args.bits_per_weight is None):
            raise ValueError("give exactly one of --bytes or --bits-per-weight")

        budget = (
            8 * args.bytes
            if args.bytes is not None
            else W.budget_for_rate(table, args.bits_per_weight)
        )

        plan = W.solve(table, budget, max_states=args.max_states)
    except (OSError, ValueError) as e:
        print(f"plan weights: {e}", file=sys.stderr)
        return 2
    doc = {
        "tool_version": __version__,
        "created_utc": _now_utc(),
        "request": {
            "costs": args.costs,
            "bytes": args.bytes,
            "bits_per_weight": args.bits_per_weight,
        },
        "pins": pins,
        "codec": args.codec,
        **plan.as_dict(),
    }
    doc = _stamped(doc)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
    if args.format == "json":
        print(json.dumps(doc, indent=1))
    else:
        hist: dict = {}
        for b in plan.bits.values():
            hist[b] = hist.get(b, 0) + 1
        mib = 8 * 2**20
        print(
            f"{table.model} [{table.predictor}] {len(plan.bits)} matrices, "
            f"stored {plan.stored_bits / mib:.1f} MiB of {budget / mib:.1f} MiB"
        )
        print(
            f"cost {plan.cost:.6g}  dual bound {plan.dual_bound:.6g}  "
            f"gap {plan.gap:.3g}"
        )
        print("bits: " + ", ".join(f"{b}b x{n}" for b, n in sorted(hist.items())))
        print(f"encode with: {args.codec} (tqp plan encode-weights)")
    return 0


def _cmd_plan_encode_weights(args: argparse.Namespace) -> int:
    """Write a weight plan into a model with its codec (GPTQ by default)."""
    import hashlib
    import json
    import os

    from turboquant_pro import __version__

    try:
        raw = open(args.plan, "rb").read()
        plan = json.loads(raw)
        if plan.get("schema") != "tqp.weight_plan/1":
            raise ValueError(f"{args.plan} is not a tqp.weight_plan/1 document")
        codec = args.codec or plan.get("codec", "gptq")
        if codec == "gptq" and not args.calib_text:
            raise ValueError("gptq needs --calib-text (calibration text, UTF-8)")
        import torch  # noqa: F401
        from transformers import AutoTokenizer

        from turboquant_pro import weight_codec as C
    except ImportError as e:
        print(
            f"plan encode-weights: needs torch and transformers ({e})", file=sys.stderr
        )
        return 2
    except (OSError, ValueError) as e:
        print(f"plan encode-weights: {e}", file=sys.stderr)
        return 2

    model = _load_causal_lm(args.model_path, args.device, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    calib, calibration = None, None
    if codec == "gptq":
        text = open(args.calib_text, "rb").read()
        calib = C.calibration_windows(tok, text.decode("utf-8"), args.n_calib, args.seq)
        if len(calib) < args.n_calib:
            print(
                f"plan encode-weights: {args.calib_text} gives {len(calib)} windows "
                f"of {args.seq} tokens, fewer than --n-calib {args.n_calib}",
                file=sys.stderr,
            )
            return 2
        calibration = {
            "text": args.calib_text,
            "text_sha256": hashlib.sha256(text).hexdigest(),
            "windows": len(calib),
            "seq": args.seq,
            "windows_sha256": C.windows_sha(calib),
        }
    try:
        summary = C.encode_model(
            model, plan, calib, codec, log=lambda s: print(s, file=sys.stderr)
        )
    except ValueError as e:
        print(f"plan encode-weights: {e}", file=sys.stderr)
        return 2
    from turboquant_pro import packed_weights as PW

    packed = summary.pop("packed")
    payload = sum(m.payload_bits for m in packed)
    if plan.get("stored_bits") is not None and payload != plan["stored_bits"]:
        print(
            f"plan encode-weights: the packed payload is {payload} bits but the plan "
            f"stores {plan['stored_bits']}: the plan's cost table is for another model",
            file=sys.stderr,
        )
        return 2
    os.makedirs(args.out, exist_ok=True)
    tqpw = os.path.join(args.out, "weights.tqpw")
    size = PW.write(
        tqpw,
        packed,
        {
            "codec": codec,
            "model_path": args.model_path,
            "plan_sha256": hashlib.sha256(raw).hexdigest(),
            "cost_table_hash": plan.get("cost_table_hash"),
            "base_fingerprint": summary["base_fingerprint"],
        },
    )
    if args.save_model:
        C.apply_packed(model, packed)  # what is stored is what runs
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    doc = _stamped(
        {
            "schema": "tqp.weight_encoding/1",
            "tool_version": __version__,
            "created_utc": _now_utc(),
            "model_path": args.model_path,
            "plan": args.plan,
            "plan_sha256": hashlib.sha256(raw).hexdigest(),
            "cost_table_hash": plan.get("cost_table_hash"),
            "stored_bits": plan.get("stored_bits"),
            "codec": codec,
            "group": C.GROUP,
            "damp": C.DAMP if codec == "gptq" else None,
            "calibration": calibration,
            "dtype": args.dtype,
            "packed": {
                "file": "weights.tqpw",
                "format": PW.FORMAT,
                "bytes": size,
                "payload_bits": payload,
                "container_bytes": size - payload // 8,
            },
            "model_saved": bool(args.save_model),
            **summary,
        }
    )
    with open(os.path.join(args.out, "weight_encoding.json"), "w") as f:
        json.dump(doc, f, indent=1)
    hist = ", ".join(f"{b}b x{n}" for b, n in summary["bits_histogram"].items())
    g = summary["grid_rounding"]
    print(
        f"{codec}: {summary['matrices']} matrices ({hist}) -> {tqpw} "
        f"({size / 2**20:.1f} MiB); float16 grid moves a weight by at most "
        f"{g['max_steps']:.3g} of its step"
    )
    return 0


def _load_causal_lm(path: str, device: str, dtype_name: str):
    """A HF causal LM as the study loaded it: the checkpoint's dtype straight to the
    device, then cast; eager attention where sdpa is not the model's own."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from turboquant_pro import weight_codec as C

    cfg = AutoConfig.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype="auto",
            attn_implementation=C.attention(cfg.model_type),
            device_map={"": device},
            low_cpu_mem_usage=True,
        )
        .to(getattr(torch, dtype_name))
        .eval()
    )
    model.requires_grad_(False)
    return model


def _cmd_plan_decode_weights(args: argparse.Namespace) -> int:
    """A runnable HF model from a base checkpoint and a TQPW file."""
    try:
        from transformers import AutoTokenizer

        from turboquant_pro import packed_weights as PW
        from turboquant_pro import weight_codec as C
    except ImportError as e:
        print(
            f"plan decode-weights: needs torch and transformers ({e})", file=sys.stderr
        )
        return 2
    try:
        meta, packed = PW.read(args.packed)
        model = _load_causal_lm(args.model_path, args.device, args.dtype)
        base = meta.get("base_fingerprint") or {}
        if base.get("method") not in (None, C.FINGERPRINT):
            raise ValueError(f"unknown base fingerprint method {base.get('method')!r}")
        if not base:
            print(
                "plan decode-weights: this file predates checkpoint fingerprints; "
                f"it cannot confirm {args.model_path} is the checkpoint it was "
                "encoded from",
                file=sys.stderr,
            )
        C.apply_packed(model, packed, fingerprint=base.get("sha256"))
    except (OSError, ValueError) as e:  # IndexCorruptionError is a ValueError
        print(f"plan decode-weights: {e}", file=sys.stderr)
        return 2
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model_path).save_pretrained(args.out)
    print(f"{len(packed)} matrices ({meta.get('codec')}) -> {args.out}")
    return 0


def _cmd_plan_kv(args: argparse.Namespace) -> int:
    from turboquant_pro import AutoConfig, __version__

    overrides = {}
    if args.context is not None:
        overrides["max_seq_len"] = args.context
    try:
        cfg = AutoConfig.from_pretrained(args.model, target=args.target, **overrides)
    except ValueError as e:
        print(f"plan kv: {e}", file=sys.stderr)
        return 2

    risk_flags: list[str] = []
    if cfg.key_bits < 4:
        risk_flags.append(
            f"keys below the 4-bit default (K{cfg.key_bits}) — the KV-keys finding: "
            "validate per-channel/asym key handling before trusting this"
        )
    if not cfg.rope_aware:
        risk_flags.append("RoPE-aware key protection is disabled")

    doc = {
        "schema": "turboquant-pro/kv-plan",
        "schema_version": 1,
        "tool_version": __version__,
        "created_utc": _now_utc(),
        "request": {
            "model": args.model,
            "target": args.target,
            "context": args.context,
        },
        "policy": cfg.summary(),
        "key_zero_point": cfg.key_zero_point,
        "risk_flags": risk_flags,
        "reproduction": (
            f"AutoConfig.from_pretrained({args.model!r}, target={args.target!r})"
            ".build_cache(...); or `tqp trace <hf-path>` for the operator view"
        ),
    }
    if not _emit_doc(doc, args.out, args.format, _plan_kv_summary(doc)):
        return 2
    return 0


def _load_observer_or_none(path: str, who: str):
    """Load and validate a contract for a command; print the problem and
    return None on failure so the caller exits 2 without writing anything."""
    from turboquant_pro.observer import ContractError, load_contract

    try:
        contract = load_contract(path)
    except ContractError as e:
        print(f"{who}: {e}", file=sys.stderr)
        return None
    problems = contract.validate()
    if problems:
        print(f"{who}: observer contract {path!r} does not validate:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return None
    return contract


def _cmd_observer_validate(args: argparse.Namespace) -> int:
    from turboquant_pro.observer import ContractError, load_contract

    try:
        contract = load_contract(args.contract)
    except ContractError as e:
        print(f"observer validate: {e}", file=sys.stderr)
        return 2
    problems = contract.validate(registries=not args.structure_only)
    if problems:
        print(f"INVALID {args.contract}")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"VALID {args.contract}")
    print(f"  observer {contract.observer}  sha256 {contract.digest()}")
    return 0


def _cmd_observer_show(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro.observer import ContractError, load_contract

    try:
        contract = load_contract(args.contract)
    except ContractError as e:
        print(f"observer show: {e}", file=sys.stderr)
        return 2
    if args.format == "json":
        doc = contract.as_dict()
        doc["sha256"] = contract.digest()
        print(json.dumps(doc, indent=2))
        return 0
    weights = contract.normalized_weights()
    primary = contract.primary()
    print(f"observer  {contract.observer}   ({contract.profile})")
    print(f"sha256    {contract.digest()}")
    print(f"target    {contract.target}")
    if contract.source:
        print("source    " + ", ".join(f"{k}={v}" for k, v in contract.source.items()))
    print("consumers")
    for c in contract.consumers:
        mark = "  primary" if c is primary else ""
        cfg = json.dumps(c.config, sort_keys=True) if c.config else ""
        print(
            f"  {c.label:<22} {c.metric:<20} weight {weights[c.label]:.2f}  {cfg}{mark}"
        )
    if contract.requirements:
        print("requirements " + json.dumps(contract.requirements, sort_keys=True))
    if contract.budget:
        print("budget       " + json.dumps(contract.budget, sort_keys=True))
    if contract.population:
        print("population   " + json.dumps(contract.population, sort_keys=True))
    if contract.fallback:
        print("fallback     " + json.dumps(contract.fallback, sort_keys=True))
    problems = contract.validate()
    print("valid" if not problems else "INVALID: " + "; ".join(problems))
    return 0


def _cmd_observer_hash(args: argparse.Namespace) -> int:
    from turboquant_pro.observer import ContractError, load_contract

    try:
        print(load_contract(args.contract).digest())
    except ContractError as e:
        print(f"observer hash: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_observer_init(args: argparse.Namespace) -> int:
    import os

    from turboquant_pro.observer import ConsumerClause, ObserverContract, save_contract

    if os.path.exists(args.out) and not args.force:
        print(
            f"observer init: {args.out!r} exists; pass --force to overwrite",
            file=sys.stderr,
        )
        return 2
    contract = ObserverContract(
        observer=args.name,
        target=args.target,
        consumers=(
            ConsumerClause(
                name="retrieval",
                metric=f"topk_{args.metric}",
                config={"k": args.k},
                weight=1.0,
            ),
        ),
        requirements={
            "floor": {
                "metric": f"recall@{args.k}",
                "minimum": args.floor,
                "confidence": 0.95,
            }
        },
        fallback={"action": "exact_rerank"},
    )
    problems = contract.validate()
    if problems:
        print(
            "observer init: the template does not validate: " + "; ".join(problems),
            file=sys.stderr,
        )
        return 2
    fmt = save_contract(contract, args.out)
    print(f"wrote {args.out} ({fmt}); sha256 {contract.digest()}")
    return 0


def _cmd_observer_learn(args: argparse.Namespace) -> int:
    import json
    import os

    from turboquant_pro.observer import save_contract
    from turboquant_pro.workload import learn_contract, read_trace, summarize

    try:
        with open(args.trace, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError as e:
        print(f"observer learn: cannot read {args.trace!r}: {e}", file=sys.stderr)
        return 2
    records, bad = read_trace(lines)
    summary = summarize(
        records, lines=len(lines), unparseable=bad, min_count=args.min_count
    )
    print(summary.explain(), file=sys.stderr)
    if args.summary:
        try:
            with open(args.summary, "w", encoding="utf-8") as f:
                json.dump(_stamped(summary.as_dict()), f, indent=2)
            print(f"wrote {args.summary}", file=sys.stderr)
        except OSError as e:
            print(
                f"observer learn: cannot write {args.summary!r}: {e}", file=sys.stderr
            )
            return 2
    budget = {}
    if args.max_bytes_per_vector is not None:
        budget["max_bytes_per_vector"] = args.max_bytes_per_vector
    requirements = {}
    if args.floor is not None:
        requirements["floor"] = {"minimum": args.floor, "confidence": 0.95}
    try:
        contract = learn_contract(
            summary,
            observer=args.name,
            target=args.target,
            requirements=requirements,
            budget=budget,
        )
    except ValueError as e:
        print(f"observer learn: {e}", file=sys.stderr)
        return 1
    problems = contract.validate()
    if problems:
        print(
            "observer learn: the learned contract does not validate:", file=sys.stderr
        )
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    if os.path.exists(args.out) and not args.force:
        print(
            f"observer learn: {args.out!r} exists; pass --force to overwrite",
            file=sys.stderr,
        )
        return 2
    fmt = save_contract(contract, args.out)
    print(f"wrote {args.out} ({fmt}); sha256 {contract.digest()}")
    return 0


def _parse_nu_plus(values: list[str]) -> tuple[float | None, dict[str, float]]:
    """``--nu-plus 3`` (every consumer) and ``--nu-plus search=900`` (one)."""
    default, per = None, {}
    for v in values:
        label, sep, num = v.rpartition("=")
        if sep:
            per[label] = float(num)
        else:
            default = float(v)
    return default, per


def _observer_samples(contract, x, queries):
    """Per consumer of a contract: its weight, and how that weight was obtained.

    Each entry is ``(label, weight, source, samples)`` with ``source`` one of
    ``points`` (a provider's read metrics at sampled points, as factors),
    ``linear`` (a top-k consumer's unit queries: terms of a linear consumer's
    weight), ``exact`` (a closed form, nothing sampled; ``samples`` is the
    operator) or ``unpriced`` (a provider that estimates but does not expose
    its samples). The operators are the ones
    :func:`refinement.observer_operator` sums.
    """
    import numpy as np

    from turboquant_pro.read_operators import (
        create_read_operator,
        get_read_operator,
        point_factors,
    )

    d = x.shape[1]
    weights = contract.normalized_weights()
    out = []
    for c in contract.consumers:
        w = weights[c.label]
        if c.metric == "read_operator":
            cfg = dict(c.config)
            name = cfg.pop("provider")
            op = create_read_operator(name, **cfg)
            f = point_factors(op, x, queries=queries)
            if f is not None:
                out.append((c.label, w, "points", f))
            elif get_read_operator(name).exact:
                out.append((c.label, w, "exact", op.operator(x, queries=queries)))
            else:
                out.append((c.label, w, "unpriced", None))
        elif c.metric.startswith("topk_") and queries is not None:
            q = np.asarray(queries, dtype=np.float64).reshape(-1, d)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            out.append((c.label, w, "linear", q))
        else:
            out.append((c.label, w, "exact", np.eye(d)))
    return out


def _cmd_observer_price(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro.learning_price import (
        CERTIFIED,
        NO_CERTIFICATE,
        REFUTED,
        combine_bands,
        learn_weight,
        learning_price,
    )

    default_nu, per_nu = _parse_nu_plus(args.nu_plus)
    common = dict(
        nu_minus=args.nu_minus,
        fd_error=args.fd_error,
        exact_roots=args.exact_roots,
        output_dim=args.output_dim,
    )
    if args.observer is None:  # argparse makes the three sources exclusive
        if default_nu is None or per_nu:
            print(
                "observer price: give one --nu-plus value (no LABEL=) for raw samples",
                file=sys.stderr,
            )
            return 2
        arr = _load_npy(args.metrics or args.factors, "samples")
        try:
            rec = learn_weight(
                None if args.metrics else arr,
                metrics=arr if args.metrics else None,
                kind="linear" if args.linear else "points",
                delta=args.delta,
                nu_plus=default_nu,
                **common,
            )
        except ValueError as e:
            print(f"observer price: {e}", file=sys.stderr)
            return 2
        doc = rec.as_dict()
        doc["samples"] = {"path": args.metrics or args.factors}
        if not _emit_doc(doc, args.out, args.format, rec.explain()):
            return 2
        return 0 if rec.status == CERTIFIED else 1

    if not args.artifact:
        print("observer price: --observer needs --artifact", file=sys.stderr)
        return 2
    contract = _load_observer_or_none(args.observer, "observer price")
    if contract is None:
        return 2
    data = _load_npy(args.artifact, "artifact")
    x = np.asarray(data, dtype=np.float64).reshape(-1, np.shape(data)[-1])
    queries = _load_npy(args.queries, "queries") if args.queries else None
    try:
        entries = _observer_samples(contract, x, queries)
    except Exception as e:  # noqa: BLE001 - a provider that cannot build is a stop
        print(f"observer price: {e}", file=sys.stderr)
        return 2
    sampled = [e for e in entries if e[2] in ("points", "linear")]
    missing = [e[0] for e in sampled if e[0] not in per_nu and default_nu is None]
    if missing:
        print(
            "observer price: no --nu-plus for sampled consumer(s) "
            + ", ".join(missing)
            + " (give --nu-plus V or --nu-plus LABEL=V, fixed before the sample)",
            file=sys.stderr,
        )
        return 2

    delta_each = args.delta / max(len(sampled), 1)
    consumers, bands, reasons = [], [], []
    status = CERTIFIED
    Q = np.zeros((x.shape[1], x.shape[1]))
    for label, w, kind, s in entries:
        if kind in ("points", "linear"):
            try:
                rec = learn_weight(
                    s,
                    kind=kind,
                    delta=delta_each,
                    nu_plus=per_nu.get(label, default_nu),
                    **common,
                )
            except ValueError as e:
                print(f"observer price: consumer {label!r}: {e}", file=sys.stderr)
                return 2
            Q += w * rec.Q_hat
            bands.append((rec.eps_plus, rec.eps_minus))
            consumers.append({"label": label, "weight": w, **rec.as_dict()})
            if rec.status == REFUTED:
                status = REFUTED
            elif rec.status != CERTIFIED and status == CERTIFIED:
                status = NO_CERTIFICATE
            reasons.extend(f"{label}: {r}" for r in rec.reasons)
        else:
            if kind == "exact":
                Q += w * np.asarray(s, dtype=np.float64)
            elif status == CERTIFIED:
                status = NO_CERTIFICATE
            consumers.append({"label": label, "weight": w, "kind": kind})
            if kind == "unpriced":
                reasons.append(
                    f"{label}: its provider estimates the operator but does not "
                    "expose its samples (point_factors), so it cannot be priced"
                )
    ep, em = combine_bands(bands)
    p = x.shape[1]
    ev = np.linalg.eigvalsh(0.5 * (Q + Q.T))
    rank = int(np.sum(ev > 1e-9 * max(float(ev.max()), 1e-300)))
    if status == CERTIFIED and rank < p:
        status = NO_CERTIFICATE
        reasons.append(
            f"the contract's weight has numerical rank {rank} < {p}: no certificate "
            "for a rank-deficient weight (Lemma 1 and Corollary 8 need Q > 0)"
        )
    price = learning_price(ep, em, p) if status == CERTIFIED else float("inf")
    all_linear = all(e[2] == "linear" for e in sampled)
    doc = {
        "status": status,
        "observer": contract.reference(),
        "delta": args.delta,
        "delta_per_sampled_consumer": delta_each,
        "band": {"eps_plus": ep, "eps_minus": em, "statement": "Lemma 1, union bound"},
        "rank": rank,
        "price_bits_per_vector": price,
        "price_scope": (
            "regret bound for linear consumers (Proposition 12, closing remark)"
            if all_linear
            else "the learning part of Corollary 8's gap; a nonlinear consumer's "
            "whole gap adds O(D) and needs its derivative bounds"
        ),
        "consumers": consumers,
        "reasons": reasons,
        "artifact": {
            "path": args.artifact,
            "rows": int(x.shape[0]),
            "dim": int(x.shape[1]),
        },
    }
    summary = [f"observer {contract.observer}: {status}"]
    if np.isfinite(price):
        summary.append(
            f"  band (1 - {em:.4f}) Q <= Q_hat <= (1 + {ep:.4f}) Q; learning price "
            f"{price:.4g} bits per vector ({doc['price_scope']})"
        )
    summary.extend(f"  - {r}" for r in reasons)
    if not _emit_doc(doc, args.out, args.format, "\n".join(summary)):
        return 2
    return 0 if status == CERTIFIED else 1


def _cmd_observer_probes(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro.learning_price import max_step_for_price, probes_for_price

    fd = args.finite_differences
    try:
        doc = probes_for_price(
            args.target_bits,
            args.dim,
            args.delta,
            args.nu_plus,
            args.nu_minus,
            finite_differences=fd,
        )
        if fd:
            if (
                args.lipschitz is None
                or args.third_bound is None
                or args.lam_min is None
            ):
                print(
                    "observer probes: --finite-differences needs --lipschitz, "
                    "--third-bound and --lam-min",
                    file=sys.stderr,
                )
                return 2
            doc["max_step"] = max_step_for_price(
                args.target_bits,
                args.dim,
                lipschitz=args.lipschitz,
                third_bound=args.third_bound,
                lam_min=args.lam_min,
            )
            doc["consumer_queries"] = 2 * args.dim * doc["corollary"]
    except ValueError as e:
        print(f"observer probes: {e}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(_stamped(doc), indent=2))
    else:
        line = (
            f"a learning price of at most {args.target_bits:g} bits per vector in "
            f"dimension {args.dim} needs {doc['corollary']} samples "
            f"({doc['statement']})"
        )
        if doc.get("minimal") is not None:
            line += f"; Lemma 1's own band reaches it at {doc['minimal']}"
        if fd:
            line += (
                f"; central differences with step at most {doc['max_step']:.3g} "
                f"({doc['consumer_queries']} consumer queries)"
            )
        print(line)
    return 0


def _add_observer_parser(sub: argparse._SubParsersAction) -> None:
    ob = sub.add_parser(
        "observer",
        help="observer contracts (.tqo): who reads the data, how, with what guarantees",
        description=(
            "An observer contract names the consumers that read a representation, "
            "their weights, the population, the requirements, the budget and the "
            "fallback, and is content-addressed. `tqp plan run`, `tqp certify` and "
            "`tqp verify` take --observer and record or check its hash."
        ),
    )
    obsub = ob.add_subparsers(dest="observer_command", required=True)

    ov = obsub.add_parser("validate", help="structure, registries, and the hash")
    ov.add_argument("contract", help="path of a .tqo (YAML or JSON) contract")
    ov.add_argument(
        "--structure-only",
        action="store_true",
        help="check the schema only, not the consumer and read-operator registries",
    )
    ov.set_defaults(func=_cmd_observer_validate)

    os_ = obsub.add_parser("show", help="print the contract for a person, or as JSON")
    os_.add_argument("contract")
    os_.add_argument("--format", choices=["text", "json"], default="text")
    os_.set_defaults(func=_cmd_observer_show)

    oh = obsub.add_parser("hash", help="print the contract's content hash")
    oh.add_argument("contract")
    oh.set_defaults(func=_cmd_observer_hash)

    oi = obsub.add_parser(
        "init", help="write a one-consumer retrieval contract to edit"
    )
    oi.add_argument(
        "--name", required=True, help="observer name, e.g. retrieval-prod-v3"
    )
    oi.add_argument("--out", required=True, help="path to write (.tqo YAML, or .json)")
    oi.add_argument(
        "--target",
        default="embedding",
        choices=["embedding", "kv_key", "kv_value", "weight"],
    )
    oi.add_argument(
        "--metric", default="cosine", choices=["cosine", "inner_product", "l2"]
    )
    oi.add_argument("--k", type=int, default=10)
    oi.add_argument(
        "--floor", type=float, default=0.95, help="recall@k floor (default 0.95)"
    )
    oi.add_argument("--force", action="store_true")
    oi.set_defaults(func=_cmd_observer_init)

    ol = obsub.add_parser(
        "learn",
        help="write a contract from a workload trace, instead of asking",
        description=(
            "Reads a JSON Lines trace of requests and writes the contract the "
            "traffic performed: consumers weighted by frequency, with the "
            "sample's size and span recorded in the contract's source block. A "
            "reader seen fewer than --min-count times is abstained on rather "
            "than weighted, and a metric the registry does not know is reported "
            "by name, never mapped onto a neighbour. The summary goes to stderr "
            "so the contract can be piped."
        ),
    )
    ol.add_argument("trace", help="JSON Lines trace, one request per line")
    ol.add_argument("--name", required=True, help="observer name for the contract")
    ol.add_argument("--out", required=True, help="path to write (.tqo YAML, or .json)")
    ol.add_argument(
        "--min-count",
        type=int,
        default=20,
        help="requests a reader needs before it is weighted (default 20)",
    )
    ol.add_argument(
        "--target",
        default="embedding",
        choices=["embedding", "kv_key", "kv_value", "weight"],
    )
    ol.add_argument("--floor", type=float, default=None, help="recall floor to declare")
    ol.add_argument("--max-bytes-per-vector", type=float, default=None)
    ol.add_argument("--summary", help="write the workload summary JSON here")
    ol.add_argument("--force", action="store_true")
    ol.set_defaults(func=_cmd_observer_learn)

    op = obsub.add_parser(
        "price",
        help="what a read operator learned from samples costs, in bits per vector",
        description=(
            "A read operator averaged over sampled keys, queries or probe points is "
            "an estimate. Given the samples (or a contract and the data it reads) "
            "and a declared constant nu_plus with P_i <= (1 + nu_plus) Q, fixed "
            "before the sample is seen, this reports the confidence band of the "
            "T1 note's Lemma 1, the learning price (p/2) log2((1+eps+)/(1-eps-)), "
            "and a verdict: CERTIFIED, REFUTED (some sample is impossible under the "
            "declared constant at level delta) or NO_CERTIFICATE (too few samples, "
            "a kernel that moves, or a provider that does not expose its samples). "
            "Exit 0 only when CERTIFIED."
        ),
    )
    src = op.add_mutually_exclusive_group(required=True)
    src.add_argument("--metrics", help=".npy (m, p, p) stack of sample read metrics")
    src.add_argument(
        "--factors",
        help=".npy (m, p) rank-one samples (a query matrix) or (m, k, p) Jacobians",
    )
    src.add_argument("--observer", help="a contract (.tqo); needs --artifact")
    op.add_argument("--artifact", help=".npy of the vectors the contract reads")
    op.add_argument("--queries", help=".npy query sample for query-reading consumers")
    op.add_argument(
        "--nu-plus",
        action="append",
        required=True,
        metavar="V | LABEL=V",
        help="declared upper sandwich constant, for every sampled consumer or one",
    )
    op.add_argument(
        "--nu-minus",
        type=float,
        default=1.0,
        help="declared lower constant (default 1, true of every PSD read metric)",
    )
    op.add_argument("--delta", type=float, default=0.05, help="failure probability")
    op.add_argument(
        "--exact-roots",
        action="store_true",
        help="use the exact Bernstein roots t+- (smaller, also valid)",
    )
    op.add_argument(
        "--fd-error",
        type=float,
        default=0.0,
        help="Proposition 2's eps_h when the samples came from central differences",
    )
    op.add_argument(
        "--output-dim",
        type=int,
        default=None,
        help="consumer output dimension k, for the moving-kernel coefficient",
    )
    op.add_argument(
        "--linear",
        action="store_true",
        help="raw samples are terms of a linear consumer's weight (queries), not "
        "read metrics at points; the price is then a regret bound",
    )
    op.add_argument("--out", help="write the report here")
    op.add_argument("--format", choices=["json", "text"], default="text")
    op.set_defaults(func=_cmd_observer_price)

    opr = obsub.add_parser(
        "probes",
        help="how many samples a learning price of at most ETA bits needs",
    )
    opr.add_argument("--dim", type=int, required=True, help="dimension p")
    opr.add_argument("--target-bits", type=float, required=True, help="eta, in (0, p]")
    opr.add_argument("--nu-plus", type=float, required=True)
    opr.add_argument("--nu-minus", type=float, default=1.0)
    opr.add_argument("--delta", type=float, default=0.05)
    opr.add_argument(
        "--finite-differences",
        action="store_true",
        help="read metrics from central differences (Corollary 3(ii))",
    )
    opr.add_argument("--lipschitz", type=float, help="M1, with --finite-differences")
    opr.add_argument("--third-bound", type=float, help="M3, with --finite-differences")
    opr.add_argument("--lam-min", type=float, help="a priori lambda <= lambda_min(Q)")
    opr.add_argument("--format", choices=["json", "text"], default="text")
    opr.set_defaults(func=_cmd_observer_probes)


def _cmd_feasibility(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro.feasibility import ABSTAIN, INFEASIBLE, feasibility
    from turboquant_pro.refinement import observer_operator

    contract = None
    if getattr(args, "observer", None):
        contract = _load_observer_or_none(args.observer, "feasibility")
        if contract is None:
            return 2
    data = _load_npy(args.artifact, "artifact")
    x = np.asarray(data, dtype=np.float64).reshape(-1, np.shape(data)[-1])
    if args.sample and x.shape[0] > args.sample:
        rng = np.random.default_rng(args.seed)
        x = x[rng.choice(x.shape[0], args.sample, replace=False)]
    queries = _load_npy(args.queries, "queries") if args.queries else None

    exact = True
    if contract is not None:
        try:
            P = observer_operator(contract, x, queries=queries)
        except Exception as e:  # noqa: BLE001 - a provider that cannot build
            # its operator stops the report; identity would be a different question
            print(f"feasibility: observer {contract.observer!r}: {e}", file=sys.stderr)
            return 2
        exact = _observer_is_exact(contract, queries)
        observer_ref = contract.reference()
    elif args.reference:
        from turboquant_pro.read_operators import (
            create_read_operator,
            get_read_operator,
        )

        try:
            spec = get_read_operator(args.reference)
            op = create_read_operator(args.reference)
            P = np.asarray(op.operator(x, queries=queries), dtype=np.float64)
        except Exception as e:  # noqa: BLE001
            print(f"feasibility: --reference {args.reference!r}: {e}", file=sys.stderr)
            return 2
        exact = bool(spec.exact)
        observer_ref = {"observer": f"<{args.reference}>", "provider": args.reference}
    else:
        print(
            "feasibility: give --observer CONTRACT or --reference PROVIDER; the "
            "question is feasible for whom",
            file=sys.stderr,
        )
        return 2

    max_distortion = args.max_distortion
    if max_distortion is not None and not 0.0 < max_distortion < 1.0:
        print("feasibility: --max-distortion is a fraction in (0, 1)", file=sys.stderr)
        return 2
    report = feasibility(
        x,
        P,
        observer=observer_ref,
        max_distortion=max_distortion,
        min_tau=args.min_tau,
        exact_operator=exact,
        metric=args.metric,
        seed=args.seed,
    )
    doc = report.as_dict()
    doc["artifact"] = {
        "path": args.artifact,
        "rows_used": int(x.shape[0]),
        "dim": int(x.shape[1]),
    }
    if not _emit_doc(doc, args.out, args.format, report.explain()):
        return 2
    return 1 if report.result in (INFEASIBLE, ABSTAIN) else 0


def _observer_is_exact(contract, queries) -> bool:
    """Is every consumer's operator a closed form? A retrieval consumer read
    through a query sample is an estimate of the query distribution, and one
    with no queries at all is the identity stand-in, which identifies nothing."""
    from turboquant_pro import read_operators as ro

    for c in contract.consumers:
        if c.metric == "read_operator":
            try:
                if not ro.get_read_operator(str(c.config.get("provider"))).exact:
                    return False
            except KeyError:
                return False
        elif c.metric.startswith("topk_"):
            if queries is None:
                return False
    return True


def _cmd_capabilities(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro.capabilities import CERTIFIED, capabilities

    data_arr = _load_npy(args.artifact, "artifact")
    certs = []
    for path in args.certificate or []:
        try:
            with open(path, encoding="utf-8") as f:
                certs.append((path, json.load(f)))
        except (OSError, ValueError) as e:
            print(f"capabilities: cannot read {path!r}: {e}", file=sys.stderr)
            return 2
    contracts = []
    for path in args.observer or []:
        c = _load_observer_or_none(path, "capabilities")
        if c is None:
            return 2
        contracts.append(c)
    if not certs and not contracts:
        print(
            "capabilities: give at least one --certificate or --observer; the "
            "answer is what the artifacts carry, not a guess",
            file=sys.stderr,
        )
        return 2
    sample = _load_npy(args.data, "data") if args.data else None
    queries = _load_npy(args.queries, "queries") if args.queries else None
    report = capabilities(
        data_arr,
        certs,
        contracts=contracts,
        data=sample,
        queries=queries,
        artifact_path=args.artifact,
    )
    doc = report.as_dict()
    if not _emit_doc(doc, args.out, args.format, report.explain()):
        return 2
    return 0 if report.by_status(CERTIFIED) else 1


def _cmd_compose(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro.composition import ChainError, compose

    certs = []
    for path in args.certificate:
        try:
            with open(path, encoding="utf-8") as f:
                certs.append((path, json.load(f)))
        except (OSError, ValueError) as e:
            print(f"compose: cannot read {path!r}: {e}", file=sys.stderr)
            return 2
    source = _load_npy(args.source, "source")
    try:
        report = compose(
            certs,
            source,
            metric=args.metric,
            min_tau=args.min_tau,
            unconditional=args.unconditional,
        )
    except ChainError as e:
        print(f"compose: {e}", file=sys.stderr)
        return 2
    doc = report.as_dict()
    doc["source"] = {"path": args.source}
    if not _emit_doc(doc, args.out, args.format, report.explain()):
        return 2
    return 0 if report.passed else 1


def _add_compose_parser(sub: argparse._SubParsersAction) -> None:
    co = sub.add_parser(
        "compose",
        help="certify a pipeline: compose stage certificates into one statement",
        description=(
            "A consumer reads the end of a chain, not one codec. This checks that "
            "the stages actually connect (each stage's reconstructed hash is the "
            "next one's original hash, refusing a chain that does not), multiplies "
            "their distortions (bi-Lipschitz constants multiply), and reports the "
            "chain's rank floor as the corpus's own inversion at that product. "
            "Exits 1 when the chain does not clear the floor, 2 when it does not "
            "connect."
        ),
    )
    co.add_argument(
        "--certificate",
        action="append",
        required=True,
        metavar="PATH",
        help="a stage certificate.json, in pipeline order; give two or more",
    )
    co.add_argument(
        "--source",
        required=True,
        help=".npy the first stage was certified over; the chain's floor is the "
        "corpus's inversion at the product distortion, so it is required",
    )
    co.add_argument(
        "--metric", choices=["cosine", "l2"], default=None, help="default: the stages'"
    )
    co.add_argument(
        "--min-tau",
        type=float,
        default=None,
        help="Kendall tau floor the chain must clear",
    )
    co.add_argument(
        "--unconditional",
        action="store_true",
        help="declare that the stage kappas are strict (lo=0, hi=100) rather than "
        "the trimmed default, so their product is an unconditional bound",
    )
    co.add_argument("--out", help="write the pipeline certificate here")
    co.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    co.set_defaults(func=_cmd_compose)


def _add_capabilities_parser(sub: argparse._SubParsersAction) -> None:
    cb = sub.add_parser(
        "capabilities",
        help="what is this artifact currently certified to be used for?",
        description=(
            "Reads the certificates that are about this artifact, matched by the "
            "input hash they recorded, and states three lists: certified (passes "
            "and still applies), conditional (passes but no longer applicable, or "
            "not checked), and not certified. An observer contract with no "
            "certificate about this artifact is reported as not certified, which "
            "is what to certify next. Exits 1 when nothing is certified."
        ),
    )
    cb.add_argument("--artifact", required=True, help=".npy the certificates are over")
    cb.add_argument(
        "--certificate",
        action="append",
        metavar="PATH",
        help="a certificate.json; repeatable",
    )
    cb.add_argument(
        "--observer",
        action="append",
        metavar="CONTRACT",
        help="an observer contract to check for; repeatable",
    )
    cb.add_argument(
        "--data",
        metavar="PATH",
        help=".npy sample of the current serving distribution, so each "
        "certificate's validity is checked rather than assumed",
    )
    cb.add_argument(
        "--queries", metavar="PATH", help=".npy query sample for a retrieval consumer"
    )
    cb.add_argument("--out", help="write the report here")
    cb.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    cb.set_defaults(func=_cmd_capabilities)


def _add_feasibility_parser(sub: argparse._SubParsersAction) -> None:
    fs = sub.add_parser(
        "feasibility",
        help="before the sweep: is the guarantee attainable, and is anything "
        "the consumer needs already missing?",
        description=(
            "Reads a corpus sample through a declared observer and reports the "
            "observable rank, the source dimensions the consumer never reads, "
            "the sensitivity that lies where this corpus has no variance (the "
            "omission floor, measured), and the bytes per vector the widths can "
            "reach a declared distortion at. Exits 1 on INFEASIBLE or ABSTAIN. "
            "A prediction from the Lloyd-Max table, not a measured recall."
        ),
    )
    fs.add_argument("--artifact", required=True, help=".npy of the vectors")
    fs.add_argument(
        "--observer",
        metavar="CONTRACT",
        help="observer contract (.tqo) to read through",
    )
    fs.add_argument(
        "--reference",
        metavar="PROVIDER",
        help="a registered read-operator provider, instead of a contract",
    )
    fs.add_argument(
        "--queries",
        default=None,
        help=".npy query sample a retrieval consumer reads with",
    )
    fs.add_argument(
        "--max-distortion",
        type=float,
        default=None,
        metavar="F",
        help="largest acceptable consumer distortion, as a fraction of the "
        "observable signal. A recall target is not accepted: it is not "
        "convertible to a distortion by any distribution-free relation",
    )
    fs.add_argument(
        "--min-tau",
        type=float,
        default=None,
        help="Kendall-tau floor to answer through the rank certificate's own "
        "inversion (no conversion needed)",
    )
    fs.add_argument("--metric", choices=["cosine", "l2"], default="cosine")
    fs.add_argument(
        "--sample", type=int, default=20000, help="rows to use (default 20000)"
    )
    fs.add_argument("--seed", type=int, default=0)
    fs.add_argument("--out", help="write the report here")
    fs.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    fs.set_defaults(func=_cmd_feasibility)


def _add_plan_parser(sub: argparse._SubParsersAction) -> None:
    # plan (nested) — task-aware recipe planner
    pn = sub.add_parser(
        "plan", help="task-aware recipe planner (embeddings | kv | weights)"
    )
    pnsub = pn.add_subparsers(dest="plan_command", required=True)
    pe = pnsub.add_parser(
        "embeddings", help="auto_compress + rank-certificate preview -> plan.json"
    )
    pe.add_argument("--embeddings", required=True, help=".npy of embeddings (n, d)")
    pe.add_argument(
        "--target",
        default="recall@10 >= 0.90",
        help="auto_compress target — prefer a measured recall@k "
        "(e.g. 'recall@10 >= 0.90'); 'cosine > 0.97' / 'ratio > 20' are "
        "reconstruction-only. The plan's overall acceptance is the "
        "rank-certificate preview, not this.",
    )
    pe.add_argument(
        "--max-bytes-per-vector",
        type=float,
        default=None,
        help="byte-budget constraint on the recommended recipe",
    )
    pe.add_argument(
        "--sample",
        type=int,
        default=1000,
        help="rows held out of the PCA fit to measure quality on (default 1000)",
    )
    pe.add_argument(
        "--seed", type=int, default=42, help="determinism seed (default 42)"
    )
    pe.add_argument("--out", help="write plan.json here")
    pe.add_argument(
        "--format", choices=["json", "text"], default="json", help="stdout format"
    )
    pe.set_defaults(func=_cmd_plan_embeddings)
    pk = pnsub.add_parser("kv", help="AutoConfig KV key/value policy -> kv_plan.json")
    pk.add_argument("--model", required=True, help="model name (registry) or HF path")
    pk.add_argument(
        "--target",
        choices=["quality", "balanced", "compression", "extreme"],
        default="balanced",
        help="compression preset (default balanced)",
    )
    pk.add_argument(
        "--context",
        type=int,
        default=None,
        help="context-length override (max_seq_len)",
    )
    pk.add_argument("--out", help="write kv_plan.json here")
    pk.add_argument(
        "--format", choices=["json", "text"], default="json", help="stdout format"
    )
    pk.set_defaults(func=_cmd_plan_kv)
    pw = pnsub.add_parser(
        "weights",
        help="exact mixed-precision weight allocation -> weight_plan.json",
    )
    pw.add_argument("--costs", required=True, help="tqp.weight_cost_table/1 JSON")
    pw.add_argument("--bytes", type=int, help="stored-size budget in bytes")
    pw.add_argument(
        "--bits-per-weight",
        type=float,
        help="budget as code bits per weight (plus the same per-group overhead)",
    )
    pw.add_argument(
        "--max-states",
        type=int,
        default=5_000_000,
        help="refuse (never approximate) above this many lattice states",
    )
    pw.add_argument(
        "--pin",
        action="append",
        default=[],
        metavar="NAME=BITS",
        help="pin a matrix to a specific bit width (repeatable)",
    )
    pw.add_argument(
        "--codec",
        choices=["gptq", "rtn"],
        default="gptq",
        help="encoder the plan is for (default gptq). One diagonal-Fisher table "
        "serves both: per-codec tables did not help (Part III-c, C3)",
    )
    pw.add_argument("--out", help="write weight_plan.json here")
    pw.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    pw.set_defaults(func=_cmd_plan_weights)
    pq = pnsub.add_parser(
        "encode-weights",
        help="write a weight_plan.json into a HF causal LM with GPTQ (or RTN)",
    )
    pq.add_argument("--plan", required=True, help="tqp.weight_plan/1 JSON")
    pq.add_argument("--model-path", required=True, help="HF model directory or id")
    pq.add_argument(
        "--calib-text",
        help="UTF-8 calibration text for GPTQ (the study used WikiText-2 train)",
    )
    pq.add_argument(
        "--n-calib", type=int, default=128, help="calibration windows (default 128)"
    )
    pq.add_argument(
        "--seq", type=int, default=1024, help="tokens per window (default 1024)"
    )
    pq.add_argument(
        "--codec",
        choices=["gptq", "rtn"],
        default=None,
        help="override the plan's codec (default: the plan's, else gptq)",
    )
    pq.add_argument("--device", default="cuda", help="torch device (default cuda)")
    pq.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="model dtype (default float16, as measured)",
    )
    pq.add_argument(
        "--out",
        required=True,
        help="directory for weights.tqpw (the packed matrices, at the plan's "
        "stored bytes) and weight_encoding.json",
    )
    pq.add_argument(
        "--save-model",
        action="store_true",
        help="also save the HF model with weights.tqpw decoded into it",
    )
    pq.set_defaults(func=_cmd_plan_encode_weights)
    pd = pnsub.add_parser(
        "decode-weights",
        help="a HF model from a base checkpoint and a weights.tqpw",
    )
    pd.add_argument("--packed", required=True, help="tqp.packed_weights/1 (.tqpw)")
    pd.add_argument(
        "--model-path", required=True, help="the base model the plan was made for"
    )
    pd.add_argument("--device", default="cpu", help="torch device (default cpu)")
    pd.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="model dtype (default float16)",
    )
    pd.add_argument("--out", required=True, help="directory for the HF model")
    pd.set_defaults(func=_cmd_plan_decode_weights)
    _add_plan_run_parsers(pnsub)


# ------------------------------------------------------------------ #
# plan run / explain / replay -- the quantization control plane       #
# ------------------------------------------------------------------ #


def _load_npy(path: str, what: str):
    import numpy as np

    try:
        return np.asarray(np.load(path))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"plan run: cannot load {what} {path!r}: {e}") from None


def _cmd_plan_run(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro.planner import (
        ABSTAIN,
        Artifact,
        Budget,
        CompressionPlanner,
        QualityFloor,
        WorkloadSpec,
    )

    data = _load_npy(args.artifact, "artifact")
    context = {}
    if args.queries:
        context["queries"] = _load_npy(args.queries, "queries")

    consumer_config = {}
    if args.consumer_config:
        try:
            consumer_config = json.loads(args.consumer_config)
        except ValueError as e:
            print(f"plan run: --consumer-config is not JSON: {e}", file=sys.stderr)
            return 2

    contract = None
    if getattr(args, "observer", None):
        contract = _load_observer_or_none(args.observer, "plan run")
        if contract is None:
            return 2
        spec = contract.to_workload_spec(
            candidates=tuple(args.candidates.split(",")) if args.candidates else None,
            objective=args.objective,
            seed=args.seed,
            n_boot=args.n_boot,
        )
    else:
        spec = WorkloadSpec(
            target=args.target,
            consumer=args.consumer,
            consumer_config=consumer_config,
            budget=Budget(
                max_bytes_per_vector=args.max_bytes_per_vector,
                max_bits=args.max_bits,
            ),
            floor=(
                QualityFloor(minimum=args.floor, confidence=args.confidence)
                if args.floor is not None
                else None
            ),
            candidates=tuple(args.candidates.split(",")) if args.candidates else None,
            objective=args.objective,
            seed=args.seed,
            n_boot=args.n_boot,
        )
    plan = CompressionPlanner(spec).plan(Artifact(data, context=context))
    doc = plan.as_dict()
    if contract is not None:
        doc["observer"] = contract.reference()
    if not _emit_doc(doc, args.out, args.format, plan.explain()):
        return 2
    return 1 if plan.selected_codec == ABSTAIN else 0


def _cmd_plan_refine(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro.refinement import (
        ObserverGeometry,
        observer_operator,
        refinement_report,
    )

    if len(args.observer) != 2:
        print(
            "plan refine: give exactly two --observer contracts "
            f"(got {len(args.observer)})",
            file=sys.stderr,
        )
        return 2
    contracts = []
    for path in args.observer:
        c = _load_observer_or_none(path, "plan refine")
        if c is None:
            return 2
        if not c.budget.get("max_bytes_per_vector"):
            print(
                f"plan refine: contract {path!r} ({c.observer}) has no "
                "budget.max_bytes_per_vector; the refinement is planned at each "
                "observer's byte budget",
                file=sys.stderr,
            )
            return 2
        contracts.append(c)
    data = _load_npy(args.artifact, "artifact")
    x = np.asarray(data, dtype=np.float32).reshape(-1, np.shape(data)[-1])
    if args.sample and x.shape[0] > args.sample:
        rng = np.random.default_rng(args.seed)
        x = x[rng.choice(x.shape[0], args.sample, replace=False)]
    queries = _load_npy(args.queries, "queries") if args.queries else None
    geoms = []
    for c in contracts:
        try:
            P = observer_operator(c, x, queries=queries)
        except Exception as e:  # noqa: BLE001 - a provider that cannot build
            # its operator is a reason to stop, not to substitute identity
            print(f"plan refine: observer {c.observer!r}: {e}", file=sys.stderr)
            return 2
        geoms.append(
            ObserverGeometry(
                c.observer,
                P,
                float(c.budget["max_bytes_per_vector"]),
                meta=c.reference(),
            )
        )
    report = refinement_report(x, geoms[0], geoms[1], tax_threshold=args.tax_threshold)
    doc = report.as_dict()
    doc["observers"] = [g.meta for g in geoms]
    doc["artifact"] = {
        "path": args.artifact,
        "rows_used": int(x.shape[0]),
        "dim": int(x.shape[1]),
    }
    if not _emit_doc(doc, args.out, args.format, report.explain()):
        return 2
    return 0


def _cmd_plan_leakage(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro.leakage import (
        Block,
        described_components,
        fit_holder,
        frontier,
        noise_floor,
        tradeoff_report,
    )
    from turboquant_pro.refinement import observer_operator

    x = np.asarray(_load_npy(args.artifact, "artifact"), dtype=np.float64)
    s = np.asarray(_load_npy(args.holder, "holder observation"), dtype=np.float64)
    x = x.reshape(-1, x.shape[-1])
    s = s.reshape(s.shape[0], -1)
    if s.shape[0] != x.shape[0]:
        print(
            f"plan leakage: the holder's observation has {s.shape[0]} rows, the "
            f"artifact {x.shape[0]}; they must be paired row by row",
            file=sys.stderr,
        )
        return 2
    if args.sample and x.shape[0] > args.sample:
        idx = np.random.default_rng(args.seed).choice(x.shape[0], args.sample, False)
        x, s = x[idx], s[idx]
    contract = None
    if args.observer:
        contract = _load_observer_or_none(args.observer, "plan leakage")
        if contract is None:
            return 2
        queries = _load_npy(args.queries, "queries") if args.queries else None
        try:
            Q = observer_operator(contract, x, queries=queries)
        except Exception as e:  # noqa: BLE001 - a provider that cannot build stops
            print(f"plan leakage: observer {contract.observer!r}: {e}", file=sys.stderr)
            return 2
    else:
        Q = np.eye(x.shape[1])

    xc = x - x.mean(axis=0)
    Sigma_full = xc.T @ xc / max(x.shape[0] - 1, 1)
    d_max_full = float(np.trace(Q @ Sigma_full))
    D_full = args.distortion
    if D_full is None:
        D_full = args.relative_distortion * d_max_full
    unread = 0.0
    if args.pca:
        # Describe only the top principal components. These are uncorrelated
        # with the rest, so the K-dimensional problem with the holder fitted
        # to (T_K, S) gives such designs' exact rate and leakage; the rest is
        # undescribed and adds its own distortion. Achievable, not optimal.
        w, V = np.linalg.eigh(Sigma_full)
        V = V[:, np.argsort(w)[::-1]]
        Vk, Vr = V[:, : args.pca], V[:, args.pca :]
        unread = float(np.trace(Vr.T @ Q @ Vr @ (Vr.T @ Sigma_full @ Vr)))
        x_fit, Q_fit = xc @ Vk, Vk.T @ Q @ Vk
    else:
        x_fit, Q_fit = xc, Q
    D = D_full - unread
    try:
        holder, Sigma = fit_holder(x_fit, s)
        block = Block.from_model(Q_fit, Sigma, holder)
        if not 0.0 < D < block.d_max:
            raise ValueError(
                f"distortion {D_full:.6g} is not inside (unread {unread:.6g}, "
                f"no description {d_max_full:.6g})"
            )
        alphas = [float(a) for a in np.linspace(1.0, 0.0, max(args.alphas, 2))]
        points = frontier([block], D=D, alphas=alphas)
        # The holder is estimated, so an uninformed one fitted to the same
        # sample (rows shuffled) sets the noise floor the verdict is read against.
        perm = np.random.default_rng(args.seed + 1).permutation(s.shape[0])
        control_holder, _ = fit_holder(x_fit, s[perm])
        floor = noise_floor(
            Block.from_model(Q_fit, Sigma, control_holder),
            next(p for p in points if p.alpha == 1.0),
            D=D,
        )
        report = tradeoff_report(
            points, noise_floor=floor, noise_factor=args.noise_factor
        )
    except ValueError as e:
        print(f"plan leakage: {e}", file=sys.stderr)
        return 2

    by_alpha = {p.alpha: p for p in points}
    designs, tops = {}, []
    for name, a in (("rate_optimal", 1.0), ("leakage_optimal", 0.0)):
        comp = described_components(by_alpha[a], 0, block)
        tops.append(comp["reduction_directions"][:, :1])
        designs[name] = {
            "components": comp["components"],
            "bits": [float(b) for b in comp["bits"][:16]],
        }
    angle = None
    if tops[0].size and tops[1].size:
        cos = abs(float(tops[0][:, 0] @ tops[1][:, 0]))
        angle = float(np.degrees(np.arccos(min(1.0, cos))))
    doc = {
        **report,
        "designs": designs,
        "turning_degrees": angle,
        "holder": {
            "dim": int(holder.H.shape[0]),
            "information_trace": float(np.trace(holder.information @ Sigma)),
        },
        "artifact": {
            "path": args.artifact,
            "rows": int(x.shape[0]),
            "dim": int(x.shape[1]),
        },
        "distortion": {
            "requested": float(D_full),
            "no_description": d_max_full,
            "unread_by_pca": unread,
            "pca": args.pca,
        },
    }
    if contract is not None:
        doc["observer"] = contract.reference()
    lines = [
        f"plan leakage: {report['verdict']} at distortion {D_full:.6g} "
        f"(no description {d_max_full:.6g})",
        f"  the consumer-only design leaks {report['excess_leakage_bits']:.4g} bits "
        "per vector more than it must;",
        f"  the least-leaking design costs {report['rate_premium_bits']:.4g} bits of "
        "rate more than the least rate",
        "  noise floor (the same fit with the holder's rows shuffled): "
        f"{floor['excess_leakage_bits']:.3g} / {floor['rate_premium_bits']:.3g} bits; "
        f"TRADEOFF needs both above {report['threshold_bits']:.3g}",
    ]
    if angle is not None:
        lines.append(f"  their leading directions differ by {angle:.2f} degrees")
    lines.append("  alpha    rate    leakage")
    for p in points:
        lines.append(f"  {p.alpha:5.2f} {p.rate:8.4f} {p.leakage:9.4f}")
    if args.pca:
        lines.append(
            f"  designs restricted to the top {args.pca} principal components: "
            "achievable points, not the full frontier"
        )
    lines.append(f"  scope: {report['scope']}")
    if not report["solver_ok"]:
        lines.append("  WARNING: the solver did not converge monotonically")
    if not _emit_doc(doc, args.out, args.format, "\n".join(lines)):
        return 2
    return 0 if report["solver_ok"] else 1


def _plan_weight_and_budget(args, x, who):
    """The weight (a contract's read operator, or identity) and the distortion,
    as ``--distortion`` or a fraction of describing nothing. ``None`` on error."""
    import numpy as np

    from turboquant_pro.refinement import observer_operator

    contract, Q = None, np.eye(x.shape[1])
    if getattr(args, "observer", None):
        contract = _load_observer_or_none(args.observer, who)
        if contract is None:
            return None
        queries = _load_npy(args.queries, "queries") if args.queries else None
        try:
            Q = observer_operator(contract, x, queries=queries)
        except Exception as e:  # noqa: BLE001 - a provider that cannot build stops
            print(f"{who}: observer {contract.observer!r}: {e}", file=sys.stderr)
            return None
    xc = x - x.mean(axis=0)
    d_max = float(np.trace(Q @ (xc.T @ xc)) / max(x.shape[0] - 1, 1))
    D = args.distortion
    if D is None:
        D = args.relative_distortion * d_max
    return Q, D, d_max, contract


def _cmd_plan_strata(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro.leakage import fit_holder, pooling_gain

    x = np.asarray(_load_npy(args.artifact, "artifact"), dtype=np.float64)
    x = x.reshape(-1, x.shape[-1])
    labels = np.asarray(_load_npy(args.labels, "labels")).reshape(-1)
    if labels.shape[0] != x.shape[0]:
        print("plan strata: labels must have one entry per row", file=sys.stderr)
        return 2
    got = _plan_weight_and_budget(args, x, "plan strata")
    if got is None:
        return 2
    Q, D, d_max, contract = got
    names, counts = np.unique(labels, return_counts=True)
    thin = [f"{n} ({c})" for n, c in zip(names, counts) if c <= x.shape[1]]
    if thin:
        print(
            f"plan strata: a {x.shape[1]}-dimensional covariance needs more than "
            f"{x.shape[1]} rows per stratum; too few in: " + ", ".join(map(str, thin)),
            file=sys.stderr,
        )
        return 2
    covs = [np.cov(x[labels == n], rowvar=False) for n in names]
    lam = counts / counts.sum()
    means = np.stack([x[labels == n].mean(axis=0) for n in names])
    centred = means - lam @ means
    between = float(np.trace(Q @ (centred.T @ (centred * lam[:, None]))))
    # Corollary 6's program is on the centred strata: its no-description
    # distortion is tr(Q K_bar), without the between-means term, and the
    # holder is fitted to rows centred within their own stratum.
    d_max = float(np.trace(Q @ sum(li * K for li, K in zip(lam, covs))))
    if args.distortion is None:
        D = args.relative_distortion * d_max
    index = np.searchsorted(names, labels)
    holder = None
    if args.holder:
        s = np.asarray(_load_npy(args.holder, "holder observation"), dtype=np.float64)
        s = s.reshape(s.shape[0], -1)
        if s.shape[0] != x.shape[0]:
            print("plan strata: the holder must have one row per row", file=sys.stderr)
            return 2
        s_means = np.stack([s[labels == n].mean(axis=0) for n in names])
        holder, _ = fit_holder(x - means[index], s - s_means[index])
    try:
        reports = [pooling_gain(covs, counts, Q, D=D, alpha=1.0, holder=holder)]
        if holder is not None:
            reports.append(pooling_gain(covs, counts, Q, D=D, alpha=0.0, holder=holder))
    except ValueError as e:
        print(f"plan strata: {e}", file=sys.stderr)
        return 2
    doc = {
        "strata": [{"label": str(n), "rows": int(c)} for n, c in zip(names, counts)],
        "distortion": {
            "requested": D,
            "no_description": d_max,
            "no_description_note": "of the centred strata, tr(Q K_bar)",
        },
        "rate": reports[0],
        "leakage": reports[1] if holder is not None else None,
        "holder_assumption": (
            "one holder model, fitted to all rows centred within their stratum, "
            "for every stratum (Corollary 6 needs a common holder)"
            if holder is not None
            else None
        ),
        "between_means": {
            "trace_Q_B": between,
            "note": "the pooled cost above averages the strata's own covariances "
            "(Corollary 6, centred strata); a pooled code that does not subtract "
            "each stratum's mean also faces this between-means term",
        },
        "artifact": {
            "path": args.artifact,
            "rows": int(x.shape[0]),
            "dim": int(x.shape[1]),
        },
    }
    if contract is not None:
        doc["observer"] = contract.reference()
    r = reports[0]
    lines = [
        f"plan strata: {len(names)} strata, distortion {D:.6g}",
        f"  pooled code {r['pooled_cost_bits']:.4f} bits per vector, per-stratum "
        f"codes under one level {r['stratified_cost_bits']:.4f}: saves "
        f"{r['gain_bits']:.4f} bits (labels cost at most {r['label_entropy_bits']:.3f} "
        "if the decoder must be told)",
        "  rate per stratum: "
        + ", ".join(f"{n}={v:.3f}" for n, v in zip(names, r["rate_per_stratum"])),
    ]
    if holder is not None:
        lk = reports[1]
        lines.append(
            f"  leakage: pooled {lk['pooled_cost_bits']:.4f}, per stratum "
            f"{lk['stratified_cost_bits']:.4f}, saves {lk['gain_bits']:.4f} bits"
        )
    if not _emit_doc(doc, args.out, args.format, "\n".join(lines)):
        return 2
    return 0 if all(rep["solver_ok"] for rep in reports) else 1


def _cmd_plan_sequence(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro.leakage import sequence_gain

    x = np.asarray(_load_npy(args.artifact, "artifact"), dtype=np.float64)
    x = x.reshape(-1, x.shape[-1])
    got = _plan_weight_and_budget(args, x, "plan sequence")
    if got is None:
        return 2
    Q, D, d_max, contract = got
    try:
        rep = sequence_gain(x, Q, D=D, nfft=args.nfft)
    except ValueError as e:
        print(f"plan sequence: {e}", file=sys.stderr)
        return 2
    doc = {
        **rep,
        "distortion": {"requested": D, "no_description": d_max},
        "artifact": {
            "path": args.artifact,
            "rows": int(x.shape[0]),
            "dim": int(x.shape[1]),
        },
    }
    if contract is not None:
        doc["observer"] = contract.reference()
    low = sum(
        b["bits"]
        for b in rep["rate_by_frequency"]
        if abs(b["cycles_per_step"]) <= 0.125
    )
    lines = [
        "plan sequence: coding each vector alone needs "
        f"{rep['memoryless_rate_bits']:.4f} bits, coding along the sequence "
        f"{rep['sequence_rate_bits']:.4f}: saves "
        f"{rep['gain_bits']:.4f} bits per vector at distortion {D:.6g}",
        f"  {low:.4f} of the sequence bits sit at frequencies below 1/8 cycle per step",
        f"  scope: {rep['scope']}",
    ]
    if not _emit_doc(doc, args.out, args.format, "\n".join(lines)):
        return 2
    return 0 if rep["solver_ok"] else 1


def _cmd_plan_compat(args: argparse.Namespace) -> int:
    import numpy as np

    from turboquant_pro.refinement import (
        ObserverGeometry,
        compatibility_matrix,
        observer_operator,
    )

    if len(args.observer) < 2:
        print(
            "plan compat: give two or more --observer contracts "
            f"(got {len(args.observer)})",
            file=sys.stderr,
        )
        return 2
    contracts = []
    for path in args.observer:
        c = _load_observer_or_none(path, "plan compat")
        if c is None:
            return 2
        if args.budget_bytes is None and not c.budget.get("max_bytes_per_vector"):
            print(
                f"plan compat: contract {path!r} ({c.observer}) has no "
                "budget.max_bytes_per_vector; give --budget-bytes, or declare one",
                file=sys.stderr,
            )
            return 2
        contracts.append(c)
    data = _load_npy(args.artifact, "artifact")
    x = np.asarray(data, dtype=np.float32).reshape(-1, np.shape(data)[-1])
    if args.sample and x.shape[0] > args.sample:
        rng = np.random.default_rng(args.seed)
        x = x[rng.choice(x.shape[0], args.sample, replace=False)]
    queries = _load_npy(args.queries, "queries") if args.queries else None
    geoms = []
    for c in contracts:
        try:
            P = observer_operator(c, x, queries=queries)
        except Exception as e:  # noqa: BLE001 - a provider that cannot build
            # its operator stops the matrix rather than becoming identity
            print(f"plan compat: observer {c.observer!r}: {e}", file=sys.stderr)
            return 2
        geoms.append(
            ObserverGeometry(
                c.observer,
                P,
                float(c.budget.get("max_bytes_per_vector") or args.budget_bytes),
                meta=c.reference(),
            )
        )
    matrix = compatibility_matrix(
        x, geoms, budget_bytes=args.budget_bytes, safe_ratio=args.safe_ratio
    )
    doc = matrix.as_dict()
    doc["observers"] = [g.meta for g in geoms]
    doc["artifact"] = {
        "path": args.artifact,
        "rows_used": int(x.shape[0]),
        "dim": int(x.shape[1]),
    }
    doc["unsafe_pairs"] = [
        {"built_for": a, "read_by": b} for a, b in matrix.unsafe_pairs()
    ]
    if not _emit_doc(doc, args.out, args.format, matrix.explain()):
        return 2
    return 1 if matrix.unsafe_pairs() else 0


def _cmd_plan_explain(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro.planner import (
        ABSTAIN,
        CandidateResult,
        CompressionPlan,
        QualityEstimate,
    )

    try:
        with open(args.record, encoding="utf-8") as f:
            doc = json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"plan explain: cannot read {args.record!r}: {e}", file=sys.stderr)
        return 2

    def _q(d):
        return QualityEstimate.from_dict(d)

    cands = []
    for c in doc.get("candidate_results", []):
        c = dict(c)
        c["quality"] = _q(c.get("quality"))
        c["holdout_quality"] = _q(c.get("holdout_quality"))
        cands.append(CandidateResult(**c))
    plan = CompressionPlan(
        target=doc["target"],
        consumer=doc["consumer"],
        operator_regime=doc.get("operator_regime", {}),
        candidate_results=cands,
        selected_codec=doc["selected_codec"],
        selected_parameters=doc.get("selected_parameters", {}),
        expected_cost=doc.get("expected_cost", {}),
        expected_quality=_q(doc.get("expected_quality")),
        certificate_requirement=doc.get("certificate_requirement", {}),
        fallback_policy=doc.get("fallback_policy", {}),
        evidence=doc.get("evidence", []),
        selection=doc.get("selection", {}),
        workload=doc.get("workload", {}),
        preflight=doc.get("preflight", {}),
        environment=doc.get("environment", {}),
        artifact=doc.get("artifact", {}),
        created_utc=doc.get("created_utc", ""),
    )
    print(plan.explain())
    return 1 if plan.selected_codec == ABSTAIN else 0


def _cmd_plan_replay(args: argparse.Namespace) -> int:
    import json

    from turboquant_pro.planner import Artifact, replay_plan

    try:
        with open(args.record, encoding="utf-8") as f:
            doc = json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"plan replay: cannot read {args.record!r}: {e}", file=sys.stderr)
        return 2
    data = _load_npy(args.artifact, "artifact")
    context = {}
    if args.queries:
        context["queries"] = _load_npy(args.queries, "queries")
    result = replay_plan(doc, Artifact(data, context=context))
    summary = "\n".join(
        [
            "# tqp plan replay",
            f"artifact identity matches: {result['artifact_identity_matches']}",
            f"recorded codec: {result['recorded_codec']}",
            f"replayed codec: {result['replayed_codec']}",
            f"codec agrees:   {result['codec_agrees']}",
            f"delta mean:     {result['delta_mean']}",
            f"reproduced:     {result['reproduced']}",
        ]
    )
    if not _emit_doc(result, args.out, args.format, summary):
        return 2
    return 0 if result["reproduced"] else 1


def _add_plan_run_parsers(pnsub: argparse._SubParsersAction) -> None:
    pr = pnsub.add_parser(
        "run",
        help="control plane: choose a codec for a declared consumer and budget",
        description=(
            "Measure every registered codec against the consumer's own metric "
            "on a calibration split, verify the winner once on held-out data, "
            "and emit the plan record. Exits 1 when the plane abstains."
        ),
    )
    pr.add_argument("--artifact", required=True, help=".npy of the vectors/keys")
    pr.add_argument(
        "--target",
        default="embedding",
        choices=["embedding", "kv_key", "kv_value", "weight"],
        help="what is being compressed (default embedding)",
    )
    pr.add_argument(
        "--consumer",
        default="topk_inner_product",
        help="registered consumer metric (tqp plan consumers lists them)",
    )
    pr.add_argument(
        "--consumer-config",
        default=None,
        help="JSON config for the consumer, e.g. '{\"k\": 10}'",
    )
    pr.add_argument(
        "--queries", default=None, help=".npy query sample the consumer reads with"
    )
    pr.add_argument(
        "--candidates",
        default=None,
        help="comma-separated codec names (default: every codec for the target)",
    )
    pr.add_argument(
        "--floor",
        type=float,
        default=None,
        help="minimum consumer metric; the interval's conservative end must clear it",
    )
    pr.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="one-sided confidence for the floor (default 0.95)",
    )
    pr.add_argument("--max-bytes-per-vector", type=float, default=None)
    pr.add_argument(
        "--max-bits", type=float, default=None, help="bit-width budget, e.g. 4"
    )
    pr.add_argument(
        "--objective", choices=["max_quality", "min_cost"], default="max_quality"
    )
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--n-boot", type=int, default=512, help="bootstrap resamples")
    pr.add_argument(
        "--observer",
        metavar="CONTRACT",
        help="observer contract (.tqo): its target, primary consumer, floor and "
        "budget replace --target/--consumer/--consumer-config/--floor/"
        "--confidence/--max-*; the plan record names the contract by hash",
    )
    pr.add_argument("--out", help="write the plan record here")
    pr.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    pr.set_defaults(func=_cmd_plan_run)

    rf = pnsub.add_parser(
        "refine",
        help="successive refinement: can two observers share a progressive code?",
        description=(
            "Reads two observer contracts and a corpus sample, builds each "
            "observer's read operator, and predicts from the Lloyd-Max distortion "
            "table whether a base code for the smaller budget can be refined into "
            "one for the larger without paying twice: the refinement tax against "
            "one flat code, the overlap of the two operators, and a verdict. "
            "Nothing is built; the layered container is a later phase (#174)."
        ),
    )
    rf.add_argument("--artifact", required=True, help=".npy of the vectors")
    rf.add_argument(
        "--observer",
        action="append",
        required=True,
        metavar="CONTRACT",
        help="an observer contract (.tqo); give exactly two, each with "
        "budget.max_bytes_per_vector",
    )
    rf.add_argument(
        "--queries",
        default=None,
        help=".npy query sample a retrieval consumer reads with",
    )
    rf.add_argument(
        "--sample",
        type=int,
        default=20000,
        help="rows of the artifact to use (default 20000)",
    )
    rf.add_argument(
        "--tax-threshold",
        type=float,
        default=0.15,
        help="largest refinement tax at which a progressive code is recommended "
        "(default 0.15)",
    )
    rf.add_argument("--seed", type=int, default=0)
    rf.add_argument("--out", help="write the report here")
    rf.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    rf.set_defaults(func=_cmd_plan_refine)

    lk = pnsub.add_parser(
        "leakage",
        help="rate against leakage to a holder who already knows something",
        description=(
            "Reads the vectors and, row for row, what a holder already observes "
            "about them (a public-model embedding of the same items, metadata, a "
            "projection), fits the holder as S = H T + U, and computes the "
            "rate-leakage frontier at the consumer's distortion (paper I of the "
            "rate-leakage-distortion series, Theorem 7, by Proposition 11's "
            "iteration): what the consumer-only design leaks beyond the least "
            "possible, what the least-leaking design costs in rate, and how far "
            "their directions turn apart. Gaussian-model test channels from the "
            "sample's second moments: achievable for these moments, not a "
            "measurement of a quantizer."
        ),
    )
    lk.add_argument("--artifact", required=True, help=".npy of the vectors (n, p)")
    lk.add_argument(
        "--holder",
        required=True,
        help=".npy of the holder's observation of the same rows (n, r)",
    )
    lk.add_argument(
        "--observer", help="contract (.tqo) whose read operator is the weight"
    )
    lk.add_argument("--queries", help=".npy query sample for query-reading consumers")
    dist = lk.add_mutually_exclusive_group(required=True)
    dist.add_argument(
        "--distortion", type=float, help="consumer distortion tr(Q Delta)"
    )
    dist.add_argument(
        "--relative-distortion",
        type=float,
        help="distortion as a fraction of describing nothing, in (0, 1)",
    )
    lk.add_argument(
        "--alphas", type=int, default=5, help="frontier points from 1 to 0 (default 5)"
    )
    lk.add_argument(
        "--pca",
        type=int,
        default=None,
        help="describe only the top K principal components (achievable, faster)",
    )
    lk.add_argument(
        "--noise-factor",
        type=float,
        default=10.0,
        help="TRADEOFF needs both excess and premium above this multiple of the "
        "shuffled-holder noise floor (default 10)",
    )
    lk.add_argument("--sample", type=int, default=50000, help="rows to use")
    lk.add_argument("--seed", type=int, default=0)
    lk.add_argument("--out", help="write the report here")
    lk.add_argument("--format", choices=["json", "text"], default="text")
    lk.set_defaults(func=_cmd_plan_leakage)

    def budget_args(p):
        p.add_argument(
            "--observer", help="contract (.tqo) whose read operator is the weight"
        )
        p.add_argument(
            "--queries", help=".npy query sample for query-reading consumers"
        )
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument(
            "--distortion", type=float, help="consumer distortion tr(Q Delta)"
        )
        g.add_argument(
            "--relative-distortion",
            type=float,
            help="distortion as a fraction of describing nothing, in (0, 1)",
        )
        p.add_argument("--out", help="write the report here")
        p.add_argument("--format", choices=["json", "text"], default="text")

    st = pnsub.add_parser(
        "strata",
        help="what coding strata apart under one water level saves over pooling",
        description=(
            "Per-stratum Gaussian codes that share one water level against one code "
            "for the pooled covariance, at the same distortion (paper III of the "
            "rate-leakage-distortion series, Corollary 6 and Proposition 23): the "
            "saving is never negative. With --holder, the same for leakage."
        ),
    )
    st.add_argument("--artifact", required=True, help=".npy of the vectors (n, p)")
    st.add_argument("--labels", required=True, help=".npy of one stratum label per row")
    st.add_argument("--holder", help=".npy of a holder's observation of the same rows")
    budget_args(st)
    st.set_defaults(func=_cmd_plan_strata)

    sq = pnsub.add_parser(
        "sequence",
        help="what coding along a sequence (tokens, time) saves over each vector alone",
        description=(
            "Rows in order are a stationary vector sequence (a KV cache along its "
            "tokens, a sensor stream). Estimates its spectral density (Welch, Hann, "
            "half overlap) and compares the memoryless Gaussian rate with paper II's "
            "spectral rate, frequency by frequency under one level, at the same "
            "distortion."
        ),
    )
    sq.add_argument("--artifact", required=True, help=".npy of the sequence (time, p)")
    sq.add_argument("--nfft", type=int, default=64, help="segment length (default 64)")
    budget_args(sq)
    sq.set_defaults(func=_cmd_plan_sequence)

    cp = pnsub.add_parser(
        "compat",
        help="cross-observer compatibility: is a code built for one reader "
        "safe for the others?",
        description=(
            "There is no observer-independent distortion. For each observer this "
            "allocates the code that observer would choose at the budget, then "
            "reads it with every observer's operator and reports what each one "
            "loses against its own code. Exits 1 when any pair is unsafe."
        ),
    )
    cp.add_argument("--artifact", required=True, help=".npy of the vectors")
    cp.add_argument(
        "--observer",
        action="append",
        required=True,
        metavar="CONTRACT",
        help="an observer contract (.tqo); give two or more",
    )
    cp.add_argument(
        "--queries",
        default=None,
        help=".npy query sample a retrieval consumer reads with",
    )
    cp.add_argument(
        "--budget-bytes",
        type=float,
        default=None,
        help="bytes per vector every code is built at (default: the smallest "
        "budget among the contracts)",
    )
    cp.add_argument(
        "--safe-ratio",
        type=float,
        default=1.25,
        help="largest multiple of its own distortion a reader may be left with "
        "and still count as safe (default 1.25)",
    )
    cp.add_argument(
        "--sample", type=int, default=20000, help="rows of the artifact to use"
    )
    cp.add_argument("--seed", type=int, default=0)
    cp.add_argument("--out", help="write the matrix here")
    cp.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    cp.set_defaults(func=_cmd_plan_compat)

    px = pnsub.add_parser("explain", help="render a plan record for a person")
    px.add_argument("record", help="plan record JSON written by `tqp plan run --out`")
    px.set_defaults(func=_cmd_plan_explain)

    pp = pnsub.add_parser(
        "replay", help="re-run a plan's verification and report whether it holds"
    )
    pp.add_argument("record", help="plan record JSON")
    pp.add_argument("--artifact", required=True, help=".npy of the vectors/keys")
    pp.add_argument("--queries", default=None)
    pp.add_argument("--out", help="write the replay report here")
    pp.add_argument(
        "--format", choices=["json", "text"], default="text", help="stdout format"
    )
    pp.set_defaults(func=_cmd_plan_replay)

    pc = pnsub.add_parser(
        "consumers", help="list registered consumer metrics and codecs"
    )
    pc.add_argument(
        "--target",
        default=None,
        choices=["embedding", "kv_key", "kv_value", "weight"],
    )
    pc.set_defaults(func=_cmd_plan_consumers)


def _cmd_plan_consumers(args: argparse.Namespace) -> int:
    from turboquant_pro import consumers as consumers_mod
    from turboquant_pro import plugins

    specs = consumers_mod.available_consumers(target=args.target)
    print("consumer metrics" + (f" for {args.target}" if args.target else "") + ":")
    for name, spec in specs.items():
        kind = "exact" if spec.exact else "proxy"
        print(f"  {name:<24} [{kind}/{spec.evidence_kind}] {spec.description}")
    codecs = plugins.available_plugins(target=args.target)
    print("\ncodecs" + (f" for {args.target}" if args.target else "") + ":")
    for name, spec in codecs.items():
        print(f"  {name:<24} [{spec.tier}] {spec.description.splitlines()[0][:60]}")
    if not codecs:
        print("  <none registered for this target>")
    return 0


def _replay_check_expected(claim: dict, cwd: str):
    """Load the claim's JSON outputs and check them against ``expected`` ranges.

    Keys ending ``_min``/``_max`` bound the like-named metric; a bare key
    requires exact equality. Returns ``(measured, checks)``.
    """
    import json
    import os

    results: dict = {}
    for out in claim.get("outputs", []) or []:
        if str(out).endswith(".json"):
            path = os.path.join(cwd, out)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    results.update(json.load(f))
    measured: dict = {}
    checks: dict = {}
    for key, bound in (claim.get("expected") or {}).items():
        if key.endswith("_min"):
            metric = key[:-4]
            ok = metric in results and results[metric] >= bound
        elif key.endswith("_max"):
            metric = key[:-4]
            ok = metric in results and results[metric] <= bound
        else:
            metric = key
            ok = results.get(metric) == bound
        measured[metric] = results.get(metric)
        checks[key] = bool(ok)
    return measured, checks


def _replay_summary(doc: dict) -> str:
    s = doc["summary"]
    lines = [
        f"# tqp replay  claims={s['n']}  reproduced={s['reproduced']}  "
        f"regressed={s['regressed']}  error={s['error']}  "
        f"manual={s['manual']}  dry_run={s['dry_run']}",
    ]
    for r in doc["claims"]:
        extra = ""
        if "duration_s" in r:
            extra = f"  ({r['duration_s']}s)"
        lines.append(f"  [{r['verdict']:>10}] {r['id']}{extra}")
    return "\n".join(lines)


def _cmd_replay(args: argparse.Namespace) -> int:
    import subprocess
    import time

    try:
        import yaml
    except ImportError:
        print(
            "tqp replay needs PyYAML:\n  pip install 'turboquant-pro[yaml]'",
            file=sys.stderr,
        )
        return 2

    try:
        with open(args.claims, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"replay: claims file not found: {args.claims}", file=sys.stderr)
        return 2
    except yaml.YAMLError as e:
        print(f"replay: cannot parse {args.claims}: {e}", file=sys.stderr)
        return 2

    claims = (data or {}).get("claims", {})
    if not claims:
        print(f"replay: no claims found in {args.claims}", file=sys.stderr)
        return 2

    if args.list:
        print(f"{'ID':<32} {'TRACK':<10} {'STATUS':<14} HARDWARE")
        for cid, c in claims.items():
            print(
                f"{cid:<32} {str(c.get('track', '?')):<10} "
                f"{str(c.get('status', '?')):<14} {c.get('hardware', '?')}"
            )
        return 0

    if args.target == "all":
        ids = [
            cid
            for cid, c in claims.items()
            if args.track is None or c.get("track") == args.track
        ]
    elif args.target is None:
        print(
            "replay: specify a claim id or 'all' (or --list). "
            "See `tqp replay --list`.",
            file=sys.stderr,
        )
        return 2
    elif args.target not in claims:
        print(
            f"replay: unknown claim {args.target!r}; see `tqp replay --list`",
            file=sys.stderr,
        )
        return 2
    else:
        ids = [args.target]
    if not ids:
        print("replay: no claims matched the selection", file=sys.stderr)
        return 2

    reports = []
    counts = {
        "reproduced": 0,
        "regressed": 0,
        "error": 0,
        "manual": 0,
        "dry_run": 0,
    }
    for cid in ids:
        c = claims[cid]
        cmd = c.get("full_command") if args.full else c.get("command")
        entry = {"id": cid, "track": c.get("track"), "status": c.get("status")}
        if not cmd:
            entry["verdict"] = "manual"
            entry["reference"] = c.get("reference", "")
            counts["manual"] += 1
            reports.append(entry)
            continue
        entry["command"] = cmd
        if args.dry_run:
            entry["verdict"] = "dry_run"
            counts["dry_run"] += 1
            reports.append(entry)
            continue
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                cwd=args.cwd,
            )
        except subprocess.TimeoutExpired:
            entry["verdict"] = "error"
            entry["drift_class"] = f"environment (timed out after {args.timeout}s)"
            counts["error"] += 1
            reports.append(entry)
            continue
        entry["duration_s"] = round(time.perf_counter() - t0, 3)
        entry["exit_code"] = proc.returncode
        if proc.returncode != 0:
            entry["verdict"] = "error"
            entry["drift_class"] = "environment or code (command exited non-zero)"
            entry["stderr_tail"] = proc.stderr.strip().splitlines()[-5:]
            counts["error"] += 1
            reports.append(entry)
            continue
        measured, checks = _replay_check_expected(c, args.cwd)
        entry["measured"] = measured
        entry["checks"] = checks
        if all(checks.values()):
            entry["verdict"] = "reproduced"
            counts["reproduced"] += 1
        else:
            entry["verdict"] = "regressed"
            entry["drift_class"] = "metric or data (results outside expected range)"
            counts["regressed"] += 1
        reports.append(entry)

    from turboquant_pro import __version__

    doc = {
        "schema": "turboquant-pro/replay-report",
        "schema_version": 1,
        "tool_version": __version__,
        "created_utc": _now_utc(),
        "claims_file": args.claims,
        "claims": reports,
        "summary": {"n": len(reports), **counts},
    }
    fmt = "text" if args.out is None and not args.json else "json"
    if not _emit_doc(doc, args.out, fmt, _replay_summary(doc)):
        return 2
    return 1 if (counts["regressed"] or counts["error"]) else 0


def _add_replay_parser(sub: argparse._SubParsersAction) -> None:
    # replay — execute claim reproductions from claims.yaml
    rp = sub.add_parser(
        "replay",
        help="execute claim reproductions from claims.yaml",
        description=(
            "Run each claim's reproduction command from a claims file. The "
            "commands run through the shell with your privileges: replaying a "
            "claims file you did not write runs its author's code. Read it first."
        ),
    )
    rp.add_argument("target", nargs="?", default=None, help="claim id, or 'all'")
    rp.add_argument(
        "--claims", default="claims.yaml", help="claims file (default claims.yaml)"
    )
    rp.add_argument("--track", help="filter 'all' by track (e.g. embedding | kv)")
    rp.add_argument(
        "--full", action="store_true", help="use full_command instead of command"
    )
    rp.add_argument("--list", action="store_true", help="list claims and exit")
    rp.add_argument(
        "--dry-run", action="store_true", help="show what would run, do not execute"
    )
    rp.add_argument("--cwd", default=".", help="working dir for commands (default .)")
    rp.add_argument(
        "--timeout", type=int, default=1800, help="per-command timeout s (default 1800)"
    )
    rp.add_argument("--json", action="store_true", help="emit the report as JSON")
    rp.add_argument("--out", help="write report.json here")
    rp.set_defaults(func=_cmd_replay)


def _load_ids(spec: str):
    """Ids from a path (one per line) or a literal comma-separated list."""
    import os

    import numpy as np

    if os.path.exists(spec):
        return np.loadtxt(spec, dtype=np.int64).reshape(-1)
    return np.array([int(t) for t in spec.split(",") if t.strip()], dtype=np.int64)


def _index_stats_summary(stats: dict) -> str:
    return (
        f"v{stats['format_version']} index: {stats['n_live']} live "
        f"/ {stats['n_rows']} rows ({stats['n_tombstoned']} tombstoned), "
        f"{stats['input_dim']}->{stats['output_dim']}d @ {stats['bits']}b, "
        f"~{stats['compression_ratio']}x, originals={stats['has_originals']}"
    )


def _cmd_index_create(args: argparse.Namespace) -> int:
    import numpy as np

    from .index import TQEIndex

    emb = np.asarray(np.load(args.embeddings))
    if emb.ndim != 2:
        print(f"index create: embeddings must be 2-D, got {emb.shape}", file=sys.stderr)
        return 2

    if getattr(args, "shard_size", 0):
        # Sharded: --out is a directory holding shard_*.tqe + manifest.json.
        from .sharded_index import ShardedIndex

        sh = ShardedIndex.create(
            emb,
            args.out,
            shard_size=args.shard_size,
            output_dim=args.output_dim,
            bits=args.bits,
            seed=args.seed,
            rotation=args.rotation,
            codebook=args.codebook,
            whiten=args.whiten,
            metric=args.metric,
            keep_originals=not args.no_originals,
        )
        print(f"wrote {args.out}/manifest.json ({sh.n_shards} shards)")
        print(
            f"sharded index: {sh.n_rows} rows across {sh.n_shards} shards, "
            f"metric={sh.stats()['metric']}"
        )
        return 0

    ids = _load_ids(args.ids) if args.ids else None
    idx = TQEIndex.create(
        emb,
        output_dim=args.output_dim,
        bits=args.bits,
        seed=args.seed,
        rotation=args.rotation,
        codebook=args.codebook,
        whiten=args.whiten,
        metric=args.metric,
        keep_originals=not args.no_originals,
        ids=ids,
    )
    idx.save(args.out)
    print(f"wrote {args.out}")
    print(_index_stats_summary(idx.stats()))
    return 0


def _open_index_for_search(path: str, mmap: bool):
    """Open a single index or a shard set for search, auto-detecting a manifest."""
    import os

    from .index import TQEIndex

    manifest = path
    if os.path.isdir(path):
        manifest = os.path.join(path, "manifest.json")
    if manifest.endswith("manifest.json") and os.path.exists(manifest):
        from .sharded_index import ShardedIndex

        return ShardedIndex.open(manifest, mmap=mmap)
    return TQEIndex.open(path, mmap=mmap)


def _cmd_index_add(args: argparse.Namespace) -> int:
    import numpy as np

    from .index import TQEIndex

    idx = TQEIndex.open(args.index)
    emb = np.asarray(np.load(args.embeddings))
    ids = _load_ids(args.ids) if args.ids else None
    new_ids = idx.add(emb, ids=ids)
    out = args.out or args.index
    idx.save(out)
    print(f"added {len(new_ids)} vectors -> {out}")
    print(_index_stats_summary(idx.stats()))
    return 0


def _cmd_index_delete(args: argparse.Namespace) -> int:
    from .index import TQEIndex

    idx = TQEIndex.open(args.index)
    deleted = idx.delete(_load_ids(args.ids))
    out = args.out or args.index
    idx.save(out)
    print(f"tombstoned {deleted} rows -> {out}")
    print(_index_stats_summary(idx.stats()))
    return 0


def _cmd_index_compact(args: argparse.Namespace) -> int:
    from .index import TQEIndex

    idx = TQEIndex.open(args.index)
    reclaimed = idx.compact()
    out = args.out or args.index
    idx.save(out)
    print(f"compacted: reclaimed {reclaimed} rows -> {out}")
    print(_index_stats_summary(idx.stats()))
    return 0


def _cmd_index_migrate(args: argparse.Namespace) -> int:
    from .index import TQEIndex

    idx = TQEIndex.open(args.index)
    before = idx.stats()["format_version"]
    idx.migrate(args.to_version)
    out = args.out or args.index
    idx.save(out)
    print(f"migrated format v{before} -> v{args.to_version} -> {out}")
    return 0


def _cmd_index_search(args: argparse.Namespace) -> int:
    import numpy as np

    idx = _open_index_for_search(args.index, mmap=getattr(args, "mmap", False))
    q = np.asarray(np.load(args.queries))
    ids, scores = idx.search(
        q, k=args.k, rerank=args.rerank, block=getattr(args, "block", None)
    )
    doc = {
        "schema": "turboquant-pro/index-search",
        "schema_version": 1,
        "index": args.index,
        "k": args.k,
        "rerank": args.rerank,
        "n_queries": int(len(ids)),
        "results": [
            {
                "query": i,
                "ids": [int(v) for v in row if v >= 0],
                "scores": [float(s) for s, v in zip(srow, row) if v >= 0],
            }
            for i, (row, srow) in enumerate(zip(ids, scores))
        ],
    }
    summary = f"searched {len(ids)} queries, top-{args.k} ids per query"
    return 0 if _emit_doc(doc, args.out, args.format, summary) else 2


def _cmd_index_certify(args: argparse.Namespace) -> int:
    from turboquant_pro import __version__

    from .index import TQEIndex

    idx = TQEIndex.open(args.index)
    try:
        cert = idx.certify(sample=args.sample, n_anchors=args.anchors, seed=args.seed)
    except ValueError as e:
        print(f"index certify: {e}", file=sys.stderr)
        return 2
    c = cert.as_dict()
    passed = not cert.vacuous
    if args.min_tau is not None:
        import numpy as np

        passed = bool(np.isfinite(cert.tau_floor) and cert.tau_floor >= args.min_tau)
    doc = {
        "schema": "turboquant-pro/index-certificate",
        "schema_version": 1,
        "tool_version": __version__,
        "index": args.index,
        "metric": idx.stats()["metric"],
        "n_live": idx.stats()["n_live"],
        "sample": args.sample,
        "certificate": c,
        "passed": passed,
    }
    summary = (
        f"index certificate: tau floor >= {c['tau_floor']}, "
        f"vacuous={cert.vacuous}, passed={passed}"
    )
    ok = _emit_doc(doc, args.out, args.format, summary)
    if not ok:
        return 2
    return 0 if passed else 1


def _cmd_index_drift(args: argparse.Namespace) -> int:
    import numpy as np

    from .index import TQEIndex

    idx = TQEIndex.open(args.index)
    emb = np.asarray(np.load(args.embeddings))
    report = idx.drift(
        emb, var_drop_threshold=args.threshold, max_recall_drop=args.max_recall_drop
    )
    doc = {
        "schema": "turboquant-pro/index-drift",
        "schema_version": 1,
        "index": args.index,
        "drift": report.as_dict(),
    }
    verdict = {True: "STALE", False: "fresh", None: "UNDETERMINED"}[report.stale]
    summary = (
        f"drift: {verdict}: {report.reason}\n"
        f"  [diagnostic] retained var {report.retained_var_fit:.3f} (fit) -> "
        f"{report.retained_var_new:.3f} (new), mean-shift {report.mean_shift:.3f}"
    )
    ok = _emit_doc(doc, args.out, args.format, summary)
    if not ok:
        return 2
    # Undetermined is not "fresh": exit 1 so a pipeline does not proceed on it.
    return 0 if report.stale is False else 1


def _cmd_index_info(args: argparse.Namespace) -> int:
    from .index import TQEIndex, index_info

    info = {
        "schema": "turboquant-pro/index-info",
        "schema_version": 1,
        **index_info(args.index),
        "stats": TQEIndex.open(args.index).stats(),
    }
    summary = _index_stats_summary(info["stats"])
    return 0 if _emit_doc(info, args.out, args.format, summary) else 2


def _cmd_index_verify(args: argparse.Namespace) -> int:
    """Check every section's CRC32 and the layout, reading in chunks."""
    from .index_file import IndexCorruptionError, verify_sections

    try:
        names = verify_sections(args.index)
    except IndexCorruptionError as e:
        print(f"CORRUPT {args.index}: {e}")
        return 1
    print(f"ok {args.index}: {len(names)} sections, every CRC matches")
    return 0


def _add_index_parser(sub: argparse._SubParsersAction) -> None:
    # index (nested) — production vector-index lifecycle
    ix = sub.add_parser("index", help="persisted vector-index lifecycle (TQE)")
    ixsub = ix.add_subparsers(dest="index_command", required=True)

    ic = ixsub.add_parser("create", help="fit + build an index from embeddings")
    ic.add_argument("--embeddings", required=True, help=".npy of embeddings (n, d)")
    ic.add_argument("--out", required=True, help="index path to write (e.g. index.tqe)")
    ic.add_argument(
        "--output-dim", type=int, default=None, help="PCA dim (default: full dim)"
    )
    ic.add_argument("--bits", type=int, default=3, help="quantizer bits (default 3)")
    ic.add_argument("--seed", type=int, default=42, help="determinism seed")
    ic.add_argument("--rotation", default="qr", choices=["qr", "hadamard"])
    ic.add_argument(
        "--codebook",
        default="legacy",
        choices=["legacy", "lloyd-max"],
        help="scalar codebook (default legacy; lloyd-max lowers 3/4-bit error, "
        "written as index format v4)",
    )
    ic.add_argument("--whiten", action="store_true", help="whiten PCA (hurts recall)")
    ic.add_argument("--metric", default="cosine", choices=list(METRICS))
    ic.add_argument(
        "--no-originals",
        action="store_true",
        help="do not store fp32 originals (disables exact rerank + certify)",
    )
    ic.add_argument("--ids", help="ids file (one per line) or comma-separated list")
    ic.add_argument(
        "--shard-size",
        type=int,
        default=0,
        help="rows per shard (>0 writes a sharded index: --out is a directory of "
        "shard_*.tqe + manifest.json, one shared PCA basis; 0 = single file)",
    )
    ic.set_defaults(func=_cmd_index_create)

    ia = ixsub.add_parser("add", help="append new vectors (same basis, no refit)")
    ia.add_argument("index", help="index path")
    ia.add_argument("--embeddings", required=True, help=".npy of new embeddings")
    ia.add_argument("--ids", help="ids for the new vectors (file or comma list)")
    ia.add_argument("--out", help="write here instead of in place")
    ia.set_defaults(func=_cmd_index_add)

    idel = ixsub.add_parser("delete", help="tombstone rows by external id")
    idel.add_argument("index", help="index path")
    idel.add_argument("--ids", required=True, help="ids file or comma-separated list")
    idel.add_argument("--out", help="write here instead of in place")
    idel.set_defaults(func=_cmd_index_delete)

    icomp = ixsub.add_parser("compact", help="physically drop tombstoned rows")
    icomp.add_argument("index", help="index path")
    icomp.add_argument("--out", help="write here instead of in place")
    icomp.set_defaults(func=_cmd_index_compact)

    imig = ixsub.add_parser("migrate", help="upgrade the on-disk format version")
    imig.add_argument("index", help="index path")
    imig.add_argument(
        "--to-version", type=int, required=True, help="target format version (e.g. 2)"
    )
    imig.add_argument("--out", help="write here instead of in place")
    imig.set_defaults(func=_cmd_index_migrate)

    isea = ixsub.add_parser("search", help="top-k search (excludes tombstones)")
    isea.add_argument("index", help="index path")
    isea.add_argument("--queries", required=True, help=".npy of query vectors (n, d)")
    isea.add_argument("--k", type=int, default=10, help="neighbours per query")
    isea.add_argument(
        "--rerank",
        type=int,
        default=0,
        help="exact-rerank oversample factor (needs stored originals for exact)",
    )
    isea.add_argument(
        "--mmap",
        action="store_true",
        help="memory-map the index (bounded RAM; for indexes too large to load). "
        "A directory or manifest.json path is searched as a shard set.",
    )
    isea.add_argument(
        "--block",
        type=int,
        default=None,
        help="row-block size for the bounded-memory blocked search",
    )
    isea.add_argument("--out", help="write results.json here")
    isea.add_argument("--format", choices=["json", "text"], default="json")
    isea.set_defaults(func=_cmd_index_search)

    icert = ixsub.add_parser(
        "certify", help="rank certificate over stored originals (keep-originals on)"
    )
    icert.add_argument("index", help="index path")
    icert.add_argument("--sample", type=int, default=512, help="live rows to sample")
    icert.add_argument("--anchors", type=int, default=200, help="certificate anchors")
    icert.add_argument("--seed", type=int, default=0, help="sampling seed")
    icert.add_argument(
        "--min-tau",
        type=float,
        default=None,
        help="gate: exit 1 unless the Kendall tau floor >= this",
    )
    icert.add_argument("--out", help="write certificate.json here")
    icert.add_argument("--format", choices=["json", "text"], default="json")
    icert.set_defaults(func=_cmd_index_certify)

    idr = ixsub.add_parser("drift", help="check whether the PCA basis is stale")
    idr.add_argument("index", help="index path")
    idr.add_argument(
        "--embeddings", required=True, help=".npy of new-distribution vectors"
    )
    idr.add_argument(
        "--max-recall-drop",
        type=float,
        default=0.05,
        help="stale if probe recall@10 falls by more than this (default 0.05)",
    )
    idr.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="retained-variance drop reported as a diagnostic (default 0.05); "
        "it no longer decides staleness",
    )
    idr.add_argument("--out", help="write drift.json here")
    idr.add_argument("--format", choices=["json", "text"], default="json")
    idr.set_defaults(func=_cmd_index_drift)

    iinf = ixsub.add_parser("info", help="container + stats summary")
    iinf.add_argument("index", help="index path")
    iinf.add_argument("--out", help="write info.json here")
    iinf.add_argument("--format", choices=["json", "text"], default="json")
    iinf.set_defaults(func=_cmd_index_info)

    ivf_ = ixsub.add_parser(
        "verify",
        help="check every section's CRC (a memory-mapped open does not)",
    )
    ivf_.add_argument("index", help="index path")
    ivf_.set_defaults(func=_cmd_index_verify)


def _load_labels(path: str) -> list[str]:
    """Per-row labels from .npy or a newline-separated text file."""
    import numpy as np

    if path.endswith(".npy"):
        return [str(v) for v in np.load(path, allow_pickle=False)]
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def _resolve_area_map(args: argparse.Namespace, base) -> object:
    """Resolve --strata / --by into an AreaMap (STRATA_RFC §2.1)."""
    import numpy as np

    from .strata import AreaMap, build_area_map

    if args.by:
        if not args.labels:
            raise SystemExit(f"--by {args.by} requires --labels FILE")
        labels = _load_labels(args.labels)
        return build_area_map(
            base,
            f"by:{args.by}",
            seed=args.seed if hasattr(args, "seed") else 0,
            labels=np.asarray(labels),
            assignment_rule=f"metadata-key {args.by}",
        )
    spec = args.strata
    if spec.startswith("kmeans:"):
        return build_area_map(base, spec, seed=args.seed)
    with open(spec, encoding="utf-8") as f:
        return AreaMap.from_json(f.read())


def _cmd_anatomy(args: argparse.Namespace) -> int:
    import numpy as np

    from .anatomy import hub_anatomy

    base = np.load(args.npy, mmap_mode="r")
    base = np.asarray(base[: args.limit] if args.limit else base)
    queries = None
    if args.queries:
        queries = np.asarray(np.load(args.queries, mmap_mode="r"))

    if args.strata or args.by:
        from .strata import report_exit_code, stratified_anatomy

        area_map = _resolve_area_map(args, base)
        if args.save_map:
            with open(args.save_map, "w", encoding="utf-8") as f:
                f.write(area_map.to_json())
        # Phase-1 battery: corpus->corpus unless real queries are given
        # (query labels then come from the same labels file semantics —
        # corpus->corpus is the declared primary run; see the prereg).
        report = stratified_anatomy(
            base,
            area_map,
            k=args.k,
            n_min=args.min_stratum_n,
            q_min=args.min_stratum_q,
            seed=args.seed,
        )
        n_ab = report["summary"]["n_abstain"]
        lines = [
            f"strata k={args.k} map {area_map.digest[:12]}… "
            f"areas {report['summary']['n_areas']} (ABSTAIN {n_ab})"
        ]
        for a in report["areas"]:
            if a["verdict"] == "ABSTAIN":
                lines.append(
                    f"  {a['id']}: ABSTAIN ({a['cause']}, n={a['n']}, "
                    f"q={a['n_queries']})"
                )
            else:
                lines.append(
                    f"  {a['id']}: n={a['n']} S_k {a['count_skew']:.2f} "
                    f"maxN {a['max_Nk']:.0f} tau {a['tau_mean']:.2f} "
                    f"RH {a['robin_hood_index']:.3f} class {a['class']}"
                )
        if not _emit_doc(report, args.out, args.format, "\n".join(lines)):
            return 2
        return report_exit_code(report, abstain_fails=args.abstain_fails)

    doc = {
        "schema": "turboquant-pro/hub-anatomy",
        "schema_version": 1,
        **hub_anatomy(base, queries, k=args.k, hub_quantile=args.hub_quantile),
    }
    c, a = doc["hub_vs_all_median_centrality"]
    summary = (
        f"{doc['battery']} k={doc['k']} n={doc['n_base']} "
        f"[{doc['estimator']}, {doc['corr_method']}, "
        f"data {doc['dataset_fingerprint']}]: "
        f"count skew {doc['count_skew']:.2f} (RH {doc['robin_hood_index']:.3f}) "
        f"max {doc['count_max']:.0f}; "
        f"corr(count, -d_k) {doc['corr_count_neg_dk']:+.2f} "
        f"corr(count, centrality) {doc['corr_count_centrality']:+.2f}; "
        f"hub/all centrality {c:.3f}/{a:.3f} | "
        f"hub types central {doc['hub_frac_central']:.2f} "
        f"dense {doc['hub_frac_dense_noncentral']:.2f} | "
        f"mechanism: {doc['mechanism']} -> {doc['prescription']}"
    )
    return 0 if _emit_doc(doc, args.out, args.format, summary) else 2


def _add_anatomy_parser(sub: argparse._SubParsersAction) -> None:
    # anatomy — the hub anatomy vector (scalar hubness is non-identifying)
    an = sub.add_parser(
        "anatomy",
        help="hub anatomy vector of a corpus (what the hubs ARE, not just skew)",
        description=(
            "Reverse-kNN count tail plus what the hubs are: rank correlations "
            "of the count with centrality, local density (-d_k) and "
            "nearest-pair distance (-d_1), and hub-vs-population medians. Two "
            "corpora can share the same scalar hubness with opposite anatomy "
            "and opposite ANN behaviour — report the anatomy, not the scalar."
        ),
    )
    an.add_argument("--npy", required=True, help=".npy corpus embeddings")
    an.add_argument(
        "--queries",
        help=".npy query embeddings (query->corpus battery; default corpus->corpus)",
    )
    an.add_argument("--k", type=int, default=10, help="neighbourhood size")
    an.add_argument(
        "--limit", type=int, help="use only the first N corpus rows (memory guard)"
    )
    an.add_argument(
        "--hub-quantile",
        type=float,
        default=0.99,
        help="count quantile defining the hub set (default 0.99)",
    )
    an.add_argument("--out", help="write anatomy.json here")
    an.add_argument(
        "--format",
        choices=["json", "summary"],
        default="summary",
        help="stdout format when --out is not given (default summary)",
    )
    # STRATA Phase 1 (docs/STRATA_RFC.md §2): stratified measurement.
    an.add_argument(
        "--strata",
        help="area map: kmeans:N (computed, then fingerprinted) or a saved "
        "tqp-area-map/1 artifact JSON; report becomes tqp-strata-report/1",
    )
    an.add_argument(
        "--by",
        metavar="KEY",
        help="derive the area map from per-row labels (with --labels); KEY "
        "names the metadata key, e.g. language",
    )
    an.add_argument(
        "--labels",
        help=".npy or newline-separated text file of per-row labels (--by)",
    )
    an.add_argument("--seed", type=int, default=0, help="strata seed (kmeans)")
    an.add_argument(
        "--min-stratum-n",
        type=int,
        default=2000,
        help="n_min: strata below this many corpus rows ABSTAIN (default 2000)",
    )
    an.add_argument(
        "--min-stratum-q",
        type=int,
        default=500,
        help="q_min: strata below this many queries ABSTAIN (default 500)",
    )
    an.add_argument(
        "--save-map", help="write the resolved tqp-area-map/1 artifact here"
    )
    an.add_argument(
        "--abstain-fails",
        action="store_true",
        help="map exit 3 (only-ABSTAIN) to 1 for CI",
    )
    an.set_defaults(func=_cmd_anatomy)


def build_console_session(args: argparse.Namespace, http: bool):
    """The console session ``tqp console`` arguments describe: (server, setup).
    Raises OSError / ValueError on bad input. Used by --web, --style vector and the
    terminal UI's engine process alike."""
    import json

    import numpy as np

    from .console.server import ConsoleServer, demo_index

    if args.demo:
        index, queries, originals, source, codec = demo_index()
        rerank = args.rerank or 4
    elif not args.index:  # the NATS fabric alone
        index = queries = originals = codec = None
        rerank, source = 0, {}
    else:
        if not args.queries:
            raise ValueError("--queries is required with --index")
        index = _open_index_for_search(args.index, mmap=True)
        queries = np.load(args.queries)
        originals = np.load(args.originals, mmap_mode="r") if args.originals else None
        rerank = args.rerank
        source = {"index": args.index, "queries": args.queries}
        codec = None
    observer = None
    if args.observer:
        from .observer import load_contract

        observer = load_contract(args.observer)
    setup = None
    if args.setup:
        from .console.setup import load as load_setup

        setup = load_setup(args.setup)  # validated before anything starts
    cert = None
    if args.certificate:
        with open(args.certificate, encoding="utf-8") as f:
            cert = json.load(f)
    fabric = None
    if args.nats:
        from .console.fabric import FabricMonitor

        fabric = FabricMonitor(args.nats, redact=args.redact)
        source = dict(source, nats=args.nats)
    machine = None
    if getattr(args, "machine", False):
        from .console.machine import MachineMonitor

        machine = MachineMonitor()
    dht = None
    if getattr(args, "dht", None):
        from .console.dht import DhtMonitor

        dht = DhtMonitor(args.dht)
        source = dict(source, dht=args.dht)
    srv = ConsoleServer(
        index,
        queries,
        qps=args.qps,
        k=args.k,
        rerank=rerank,
        originals=originals,
        observer=observer,
        certificate=cert,
        host=args.host,
        port=args.port,
        sample_rate=args.sample_rate,
        source=source,
        http=http,
        codec=codec,
        fabric=fabric,
        machine=machine,
        dht=dht,
    ).start()
    return srv, setup


def console_client_binary() -> str | None:
    """The terminal client: $TQP_CONSOLE_CLIENT, `tqp-console` on PATH, the one
    bundled in a Linux wheel (console/bin/tqp-console), or the one built in this
    source tree (go/tqp-console/tqp-console)."""
    import os
    import shutil
    from pathlib import Path

    env = os.environ.get("TQP_CONSOLE_CLIENT")
    if env:
        return env if os.access(env, os.X_OK) else None
    found = shutil.which("tqp-console")
    if found:
        return found
    here = Path(__file__).resolve().parent
    for cand in (
        here / "console" / "bin" / "tqp-console",
        here.parent / "go" / "tqp-console" / "tqp-console",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _console_terminal(argv: list[str], args: argparse.Namespace) -> int:
    """The terminal UI: start the engine (its own process and session, so no
    terminal signal or thermal pause of it touches the screen), wait until it
    serves, then become the client. The engine's lifeline is its standard input;
    the client inherits the other end, so the engine exits whenever the client
    does, however it exits."""
    import json
    import os
    import subprocess
    import tempfile

    client = console_client_binary()
    if client is None:
        print(
            "console: no terminal client found. The Linux x86_64 and aarch64\n"
            "wheels include it. On another Linux system, build it once from a\n"
            "source checkout with Go 1.22+:\n"
            "  cd go/tqp-console && go build -o tqp-console .\n"
            "(or set TQP_CONSOLE_CLIENT). The client runs on Linux only;\n"
            "elsewhere, use --web.",
            file=sys.stderr,
        )
        return 2
    run_dir = tempfile.mkdtemp(prefix="tqp-console-")  # 0700
    sock = os.path.join(run_dir, "engine.sock")
    log = os.path.join(run_dir, "engine.log")
    engine_argv = argv[1:] if argv[:1] == ["console"] else list(argv)
    with open(log, "w", encoding="utf-8") as lf:
        eng = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "turboquant_pro.console.engine",
                "--socket",
                sock,
                "--log",
                log,
                "--argv",
                json.dumps(engine_argv),
                "--export-dir",
                os.getcwd(),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=lf,
            start_new_session=True,
        )
    print("console: starting the engine...", file=sys.stderr, flush=True)
    line = eng.stdout.readline()  # "ready", or EOF if the engine failed
    if line.strip() != b"ready":
        eng.wait(timeout=30)
        with open(log, encoding="utf-8", errors="replace") as f:
            tail = f.read()[-2000:]
        print(f"console: the engine did not start:\n{tail}", file=sys.stderr)
        return 2
    lifeline = eng.stdin.fileno()
    os.set_inheritable(lifeline, True)
    os.execv(
        client,
        [
            client,
            "--socket",
            sock,
            "--engine-pid",
            str(eng.pid),
            "--lifeline-fd",
            str(lifeline),
            "--export-dir",
            os.getcwd(),
        ],
    )
    return 0  # not reached


def _cmd_console(args: argparse.Namespace) -> int:
    """The console: a terminal UI by default (btop-style, works over SSH); ``--web``
    serves the same session as a local web page instead."""
    import time

    from .console.threads import limit_blas_threads

    if args.threads < 1:
        print("console: --threads must be at least 1", file=sys.stderr)
        return 2
    # measured on Atlas: the console's kernels (one query, one sweep) are
    # milliseconds long and fastest on one BLAS thread; more threads only spin
    limit_blas_threads(args.threads)

    vector = getattr(args, "style", "btop") == "vector"
    if vector:
        if args.web:
            print(
                "console: --style vector is a window; --web is a page", file=sys.stderr
            )
            return 2
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print(
                "console: --style vector needs matplotlib "
                "(pip install 'turboquant-pro[console]')",
                file=sys.stderr,
            )
            return 2
    elif not args.web:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            print(
                "console: the terminal UI needs a terminal; use --web to serve a "
                "page instead",
                file=sys.stderr,
            )
            return 2
    if args.web and args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"console: binding to {args.host} exposes it beyond this machine; the "
            "session token is the only guard. Prefer an SSH tunnel.",
            file=sys.stderr,
        )
    if not (args.index or args.demo or args.nats or args.machine or args.dht):
        print(
            "console: attach a source: --index (with --queries), --demo, --nats, "
            "--machine or --dht",
            file=sys.stderr,
        )
        return 2
    if (args.machine or args.dht) and (vector or args.web):
        print(
            "console: --machine and --dht are drawn by the terminal console only "
            "(not --web or --style vector)",
            file=sys.stderr,
        )
        return 2
    if args.web and not (args.index or args.demo):
        print("console: the web page needs --index or --demo", file=sys.stderr)
        return 2
    if not (vector or args.web):
        return _console_terminal(list(_ARGV or sys.argv[1:]), args)
    try:
        srv, setup = build_console_session(args, http=args.web)
    except (OSError, ValueError) as e:
        print(f"console: {e}", file=sys.stderr)
        return 2
    if vector:
        from .console.vector_view import run as run_vector

        try:
            run_vector(srv, setup=setup)
        except RuntimeError as e:
            print(f"console: {e}", file=sys.stderr)
            return 2
        finally:
            srv.stop()
        return 0
    print(f"TurboQuant console (web): {srv.url}")
    print("read-only; Ctrl+C stops it. Keep the URL private: it carries the token.")
    if args.open:
        import webbrowser

        webbrowser.open(srv.url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.stop()
    return 0


def _cmd_hubdiff(args: argparse.Namespace) -> int:
    import numpy as np

    from .anatomy import hub_differential, knn_exact

    mode = "id_arrays"
    if args.exact and args.approx:
        exact = np.asarray(np.load(args.exact, mmap_mode="r"))
        approx = np.asarray(np.load(args.approx, mmap_mode="r"))
        n_base = args.n_base or int(max(exact.max(), approx.max())) + 1
    elif args.original and args.reconstructed:
        mode = "reconstructed_vectors"
        orig = np.asarray(np.load(args.original, mmap_mode="r"), dtype=np.float32)
        recon = np.asarray(np.load(args.reconstructed, mmap_mode="r"), dtype=np.float32)
        if orig.shape != recon.shape:
            print(
                f"shape mismatch: original {orig.shape} vs "
                f"reconstructed {recon.shape}",
                file=sys.stderr,
            )
            return 2
        if args.queries:
            q = np.asarray(np.load(args.queries, mmap_mode="r"), dtype=np.float32)
            _, exact = knn_exact(orig, q, args.k)
            _, approx = knn_exact(recon, q, args.k)
        else:  # corpus->corpus: queries are the original rows in both searches
            _, exact = knn_exact(orig, orig, args.k, exclude_self=True)
            _, approx = knn_exact(recon, orig, args.k)
        n_base = len(orig)
    else:
        print(
            "hubdiff needs either --exact/--approx neighbour-id .npy arrays "
            "(system-agnostic) or --original/--reconstructed embeddings "
            "(tqp-compression differential)",
            file=sys.stderr,
        )
        return 2
    if args.strata or args.labels:
        from .strata import (
            AreaMap,
            build_area_map,
            report_exit_code,
            stratified_hub_differential,
        )

        if not args.labels:
            print("stratified hubdiff requires --labels (per-query)", file=sys.stderr)
            return 2
        q_labels = _load_labels(args.labels)
        if args.strata and not str(args.strata).startswith("kmeans:"):
            with open(args.strata, encoding="utf-8") as f:
                area_map = AreaMap.from_json(f.read())
        else:
            # Labels-only run: the map is the labels file itself, content-
            # addressed against the ground-truth id array (the artifact the
            # gate is actually judged on).
            area_map = build_area_map(
                np.ascontiguousarray(exact),
                "labels-file",
                labels=np.asarray(q_labels),
                assignment_rule="per-query labels",
                query_assignment="labels-file",
            )
        report = stratified_hub_differential(
            exact,
            approx,
            n_base,
            area_map,
            q_labels,
            k=args.k,
            anti_quantile=args.anti_quantile,
            min_anti_recall=args.min_anti_recall,
            n_min=args.min_stratum_n,
            q_min=args.min_stratum_q,
        )
        s = report["summary"]
        lines = [
            f"strata hubdiff k={args.k} map {area_map.digest[:12]}… "
            f"areas {s['n_areas']} (ABSTAIN {s['n_abstain']}, "
            f"failed {s['n_failed']}) "
            f"min-over-strata anti-hub recall "
            f"{s['min_over_strata_anti_hub_recall']}"
        ]
        for a in report["areas"]:
            if a["verdict"] == "ABSTAIN":
                lines.append(f"  {a['id']}: ABSTAIN ({a['cause']}, q={a['n_queries']})")
            else:
                ar = a["anti_hub_recall"]
                lines.append(
                    f"  {a['id']}: q={a['n_queries']} "
                    f"recall {a['recall_at_k']:.4f} "
                    f"p05 {a['p05_recall']:.4f} "
                    f"anti-hub {ar if ar is None else format(ar, '.4f')} "
                    f"-> {a['verdict']}"
                )
        if not _emit_doc(report, args.out, args.format, "\n".join(lines)):
            return 2
        return report_exit_code(report, abstain_fails=args.abstain_fails)

    doc = {
        "schema": "turboquant-pro/hub-differential",
        "schema_version": 1,
        **hub_differential(
            exact,
            approx,
            n_base,
            k=args.k,
            hub_quantile=args.hub_quantile,
            anti_quantile=args.anti_quantile,
            mode=mode,
        ),
    }
    gap = doc["recall_at_k"] - doc["anti_hub_recall"]
    summary = (
        f"[{doc['mode']}] "
        f"recall@{doc['k']} {doc['recall_at_k']:.4f} (p05 {doc['recall_p05']:.4f}) | "
        f"hub-rank corr {doc['hub_rank_corr']:+.3f} "
        f"hub-set Jaccard {doc['hub_set_jaccard']:.3f} | "
        f"anti-hub recall {doc['anti_hub_recall']:.4f} "
        f"({doc['anti_hub_query_frac'] * 100:.1f}% of queries)"
        + (
            f" — WARNING: anti-hub gap {gap:.3f}; the mean is hiding a tail"
            if np.isfinite(gap) and gap > args.gap_warn
            else ""
        )
        + (
            " — NOTE: vector mode measures decompressed-vector geometry, a "
            "PROXY for the production ranking (ADC ranks by asymmetric "
            "distance); certify with --exact/--approx id arrays from the "
            "real systems"
            if mode == "reconstructed_vectors"
            else ""
        )
    )
    ok = _emit_doc(doc, args.out, args.format, summary)
    if not ok:
        return 2
    if args.min_anti_recall is not None and not (
        doc["anti_hub_recall"] >= args.min_anti_recall
    ):
        return 1
    return 0


def _add_hubdiff_parser(sub: argparse._SubParsersAction) -> None:
    # hubdiff — compression differential oracle: the tail the mean recall hides
    hd = sub.add_parser(
        "hubdiff",
        help="differential oracle: exact vs compressed top-k — hub-rank "
        "divergence + anti-hub recall (the tail aggregate recall hides)",
        description=(
            "PRIMARY workflow: --exact/--approx neighbour-id .npy arrays "
            "from the REAL systems (exact vs HNSW/ADC, two build orders, two "
            "shardings) — this measures the production neighbour graphs. "
            "Convenience PROXY: --original/--reconstructed embeddings "
            "(decompressed-vector geometry; ADC ranks by asymmetric "
            "distance, a subtly different graph — report and summary say "
            "so). Acceptance stays coherent with the rest of tqp: rank "
            "fidelity at the TAIL, never an aggregate alone — gate with "
            "--min-anti-recall; in CI pin seeds and fingerprint the dataset "
            "or the gate flaps. Report field names and warning strings are "
            "API (closed registry; additions only)."
        ),
    )
    hd.add_argument("--original", help=".npy of original embeddings")
    hd.add_argument("--reconstructed", help=".npy of reconstructed embeddings")
    hd.add_argument("--queries", help=".npy query embeddings (with --original)")
    hd.add_argument("--exact", help=".npy (n_q, >=k) exact neighbour ids")
    hd.add_argument("--approx", help=".npy (n_q, >=k) approximate neighbour ids")
    hd.add_argument("--n-base", type=int, help="base row count (with --exact/--approx)")
    hd.add_argument("--k", type=int, default=10, help="neighbourhood size")
    hd.add_argument("--hub-quantile", type=float, default=0.99)
    hd.add_argument(
        "--anti-quantile",
        type=float,
        default=0.10,
        help="exact-count quantile defining anti-hub rows (default 0.10)",
    )
    hd.add_argument(
        "--gap-warn",
        type=float,
        default=0.05,
        help="warn when recall@k - anti_hub_recall exceeds this (default 0.05)",
    )
    hd.add_argument(
        "--min-anti-recall",
        type=float,
        default=None,
        help="gate: exit 1 unless anti-hub recall >= this",
    )
    hd.add_argument("--out", help="write hubdiff.json here")
    hd.add_argument(
        "--format",
        choices=["json", "summary"],
        default="summary",
        help="stdout format when --out is not given (default summary)",
    )
    # STRATA Phase 1: per-stratum gates, min over eligible strata.
    hd.add_argument(
        "--strata",
        help="saved tqp-area-map/1 artifact JSON, or with --labels a "
        "descriptive id; gates become min over eligible (non-ABSTAIN) strata",
    )
    hd.add_argument(
        "--labels",
        help=".npy or text file of per-QUERY labels (strata assignment)",
    )
    hd.add_argument(
        "--min-stratum-q",
        type=int,
        default=500,
        help="q_min: strata below this many queries ABSTAIN (default 500)",
    )
    hd.add_argument(
        "--min-stratum-n",
        type=int,
        default=2000,
        help="n_min recorded in report thresholds (default 2000)",
    )
    hd.add_argument(
        "--abstain-fails",
        action="store_true",
        help="map exit 3 (only-ABSTAIN) to 1 for CI",
    )
    hd.set_defaults(func=_cmd_hubdiff)

    cs = sub.add_parser(
        "console",
        help="live console in the terminal (btop-style): telemetry, queries, ReadScope",
    )
    src = cs.add_mutually_exclusive_group()
    src.add_argument("--index", help="a TQE index file or a sharded manifest")
    src.add_argument(
        "--demo", action="store_true", help="a synthetic in-memory index and workload"
    )
    cs.add_argument("--queries", help=".npy queries the console replays (with --index)")
    cs.add_argument("--originals", help=".npy fp32 corpus for exact rerank")
    cs.add_argument("--qps", type=float, default=20.0, help="target query rate")
    cs.add_argument("--k", type=int, default=10)
    cs.add_argument("--rerank", type=int, default=0, help="rerank k*R candidates")
    cs.add_argument("--observer", help="an observer contract (.tqo) to attach")
    cs.add_argument("--certificate", help="a rank certificate JSON to show")
    cs.add_argument(
        "--sample-rate", type=float, default=1.0, help="trace a share of calls"
    )
    cs.add_argument("--host", default="127.0.0.1", help="bind address (keep local)")
    cs.add_argument("--port", type=int, default=0, help="0 picks a free port")
    cs.add_argument(
        "--web",
        action="store_true",
        help="serve a local web page instead of the terminal UI (prints its URL)",
    )
    cs.add_argument("--open", action="store_true", help="with --web: open a browser")
    cs.add_argument(
        "--setup", help="recall an instrument setup (.tqs) saved with S in the console"
    )
    cs.add_argument(
        "--nats",
        metavar="URL",
        help="also watch a NATS server through its monitoring port (read-only), "
        "e.g. http://127.0.0.1:8222; alone, the console shows only the fabric",
    )
    cs.add_argument(
        "--redact",
        action="store_true",
        help="with --nats: show IP addresses as a short hash",
    )
    cs.add_argument(
        "--dht",
        metavar="URL",
        help="also watch a tqp-dht daemon (plugins/tqp-dht) through its snapshot, "
        "e.g. http://127.0.0.1:8290 (read-only): a page of its own",
    )
    cs.add_argument(
        "--machine",
        action="store_true",
        help="also watch this machine (read-only, from /proc and /sys): CPU, "
        "temperatures, memory, disks, network, GPUs; a page of its own (< > pages)",
    )
    cs.add_argument(
        "--threads",
        type=int,
        default=1,
        help="BLAS threads for the console's own workload (default 1: a monitor "
        "should stay light)",
    )
    cs.add_argument(
        "--style",
        choices=["btop", "vector"],
        default="btop",
        help="btop: character cells in the terminal (default); vector: the same "
        "grid drawn with matplotlib in a window, like an ATC display",
    )
    cs.set_defaults(func=_cmd_console)


def _cmd_query(args: argparse.Namespace) -> int:
    import json
    import os

    from .query import (
        AnalyzeStmt,
        QuerySyntaxError,
        SelectStmt,
        analyze,
        catalog_path,
        execute,
        explain,
        parse,
    )

    try:
        stmt = parse(args.statement)
    except QuerySyntaxError as e:
        print(f"query: {e}", file=sys.stderr)
        return 2

    if isinstance(stmt, AnalyzeStmt):
        doc = analyze(stmt)
        g = doc["geometry"]
        calib = doc.get("calibration")
        summary = (
            f"catalog -> {catalog_path(stmt.index)}: n={g['n']} dim={g['dim']} "
            f"id={g['id_twonn'] if g['id_twonn'] is None else round(g['id_twonn'], 1)} "
            f"eff_rank={g['eff_rank']:.1f} bb_skew={g['hubness']['bb_skew']:.2f}; "
            + (
                f"calibrated {len(calib['sweep'])} operating points at k={calib['k']}"
                if calib
                else "NO calibration (no originals) — planner unavailable"
            )
        )
        return 0 if _emit_doc(doc, args.out, args.format, summary) else 2

    assert isinstance(stmt, SelectStmt)
    catalog = None
    cpath = catalog_path(stmt.index)
    if os.path.exists(cpath):
        with open(cpath, encoding="utf-8") as f:
            catalog = json.load(f)

    if stmt.explain:
        if catalog is None:
            print(
                f"query: no statistics catalog for {stmt.index!r}; run "
                f"tqp query \"ANALYZE INDEX '{stmt.index}'\" first",
                file=sys.stderr,
            )
            return 2
        doc = explain(stmt, catalog)
        plan = doc["plan"]
        pred = plan.get("predicted") or {}
        summary = (
            f"plan: rerank={plan['rerank']} ({plan['chosen_by']})"
            + (
                f" -> predicted recall {pred['recall']:.3f} "
                f"@ ~{pred['latency_us']:.0f}us/query"
                if pred
                else ""
            )
            + ("  [TARGET UNREACHABLE]" if plan.get("target_unreachable") else "")
        )
        return 0 if _emit_doc(doc, args.out, args.format, summary) else 2

    if not args.queries:
        print("query: SELECT needs --queries q.npy to bind :q", file=sys.stderr)
        return 2
    import numpy as np

    q = np.asarray(np.load(args.queries))
    try:
        doc = execute(stmt, q, catalog)
    except RuntimeError as e:
        print(f"query: {e}", file=sys.stderr)
        return 2
    summary = (
        f"{doc['n_queries']} queries, top-{stmt.limit}, rerank={doc['plan']['rerank']} "
        f"({doc['plan']['chosen_by']}), ~{doc['mean_latency_us']:.0f}us/query"
    )
    return 0 if _emit_doc(doc, args.out, args.format, summary) else 2


def _add_query_parser(sub: argparse._SubParsersAction) -> None:
    qy = sub.add_parser(
        "query",
        help="SQL-ish workload interface: ANALYZE INDEX / EXPLAIN SELECT / SELECT",
        description=(
            "One statement per invocation. ANALYZE INDEX 'x.tqe' [USING QUERIES "
            "'q.npy'] builds the statistics catalog (geometry + a measured "
            "recall/latency calibration sweep). EXPLAIN SELECT ... WITH (RECALL "
            ">= 0.95) shows the calibration-based plan. SELECT id, score FROM "
            "'x.tqe' ORDER BY COSINE(:q) LIMIT 10 WITH (RECALL >= 0.95[, "
            "CERTIFY]) executes it (:q binds --queries)."
        ),
    )
    qy.add_argument("statement", help="the SQL-ish statement (quote it)")
    qy.add_argument("--queries", help=".npy query vectors bound to :q (SELECT)")
    qy.add_argument("--out", help="write the result document to this JSON path")
    qy.add_argument(
        "--format",
        choices=("json", "summary"),
        default="summary",
        help="stdout format when --out is not given (default: summary)",
    )
    qy.set_defaults(func=_cmd_query)


# ------------------------------------------------------------------ parser
def _cmd_fabric(args: argparse.Namespace) -> int:
    import time

    from .console.fabric import FabricMonitor

    if args.interval <= 0:
        print("fabric: --interval must be positive", file=sys.stderr)
        return 2
    mon = FabricMonitor(args.url, timeout=args.timeout, redact=args.redact)
    if args.record:
        return _fabric_record(mon, args)
    # One document: two polls ``interval`` apart, so its rates are measured over
    # a known interval rather than left empty.
    mon.poll()
    time.sleep(args.interval)
    doc = mon.poll()
    if not doc["reachable"]:
        print(f"fabric: {doc['errors'].get('varz')}", file=sys.stderr)
    leafs = doc["leafs"]
    summary = f"{args.url}: " + (
        "UNREACHABLE"
        if not doc["reachable"]
        else f"{len(leafs)} leaf link(s), {len(doc['connections'])} clients, "
        f"{len(doc['events'])} event(s) over {doc['interval_s']:.1f} s"
    )
    for lf in leafs:
        r = lf["rates"]
        summary += (
            f"\n  leaf {str(lf['name'])[:12]} {lf['ip']}:{lf['port']} rtt "
            f"{lf['rtt_ms']} ms, msgs/s in {r['in_msgs_per_s']} out "
            f"{r['out_msgs_per_s']}, subjects {', '.join(lf['subjects'])}"
        )
    if not _emit_doc(doc, args.out, args.format, summary):
        return 2
    return 0 if doc["reachable"] else 1


def _fabric_record(mon, args) -> int:
    """Headless: one snapshot per line, every --interval s, for --duration s."""
    import json
    import time

    if not args.duration or args.duration <= 0:
        print("fabric: --record needs a positive --duration", file=sys.stderr)
        return 2
    end = time.monotonic() + args.duration
    n = unreachable = 0
    try:
        f = open(args.record, "w", encoding="utf-8")
    except OSError as e:
        print(f"fabric: cannot write {args.record!r}: {e}", file=sys.stderr)
        return 2
    with f:
        nxt = time.monotonic()
        while True:
            doc = _json_safe(_stamped(mon.poll()) if n == 0 else mon.poll())
            f.write(json.dumps(doc, allow_nan=False) + "\n")
            f.flush()
            n += 1
            unreachable += not doc["reachable"]
            nxt += args.interval
            if nxt >= end:
                break
            time.sleep(max(0.0, nxt - time.monotonic()))
    print(f"wrote {args.record}: {n} snapshots, {unreachable} unreachable")
    return 0 if unreachable == 0 else 1


def _add_fabric_parser(sub: argparse._SubParsersAction) -> None:
    fb = sub.add_parser(
        "fabric",
        help="the NATS fabric (server, leaf links, clients) from its monitoring port",
        description=(
            "Read-only view of a NATS server through its HTTP monitoring port "
            "(http_port): leaf-node links such as an NRP namespace's, client "
            "connections and the subjects they read, rates between polls, and "
            "events (a link appearing or going, a restart, slow consumers). It "
            "opens no NATS connection and reads no message content. Prints one "
            "turboquant-pro/fabric-snapshot measured over --interval seconds "
            "(--out writes it); --record keeps polling. To watch it live, use "
            "`tqp console --nats URL` (panel 1; z zooms it)."
        ),
    )
    fb.add_argument(
        "--url",
        default="http://127.0.0.1:8222",
        help="the server's monitoring URL (default http://127.0.0.1:8222)",
    )
    fb.add_argument(
        "--interval", type=float, default=2.0, help="seconds between polls (2)"
    )
    fb.add_argument("--timeout", type=float, default=3.0, help="HTTP timeout (s)")
    fb.add_argument(
        "--redact",
        action="store_true",
        help="replace IP addresses with a short hash (for sharing a snapshot)",
    )
    fb.add_argument(
        "--once",
        action="store_true",
        help="print one snapshot and exit (the default; kept for scripts)",
    )
    fb.add_argument("--out", help="write the snapshot JSON here")
    fb.add_argument(
        "--record",
        help="headless: append one snapshot per poll to this JSON-lines file "
        "(the first carries the invocation); needs --duration",
    )
    fb.add_argument("--duration", type=float, help="seconds to --record for")
    fb.add_argument("--format", choices=["json", "text"], default="text")
    fb.set_defaults(func=_cmd_fabric)


def _cmd_geometry_profile(args: argparse.Namespace) -> int:
    import numpy as np

    from .geometry import geometry_profile

    try:
        base = np.asarray(np.load(args.embeddings, mmap_mode="r"))
        shrink = args.shrinkage
        if shrink != "ledoit-wolf":
            shrink = float(shrink)
        doc, _w, _c = geometry_profile(
            base,
            k=args.k,
            sample=args.sample,
            shrinkage=shrink,
            eig_floor=args.eig_floor,
            central_quantile=args.central_quantile,
            hub_quantile=args.hub_quantile,
            anti_quantile=args.anti_quantile,
            seed=args.seed,
            metric=args.metric,
        )
    except (OSError, ValueError) as e:
        print(f"geometry profile: {e}", file=sys.stderr)
        return 2
    rc, reg = doc["region_counts"], doc["regularization"]
    summary = (
        f"geometry n={doc['n_base']} d={doc['dim']} k={doc['k']} "
        f"[{doc['estimator']['estimator']} N_k, shrinkage {reg['shrinkage']:.3f}, "
        f"{reg['n_floored']} floored, eff. rank "
        f"{doc['spectrum']['effective_rank']:.1f}]: "
        f"corr(N_k, centrality) {doc['corr_n_k_centrality']:+.2f}; "
        f"central hubs {rc['central_hub']}, peripheral hubs {rc['peripheral_hub']}, "
        f"central anti-hubs {rc['central_anti_hub']}; "
        f"hub stability k->2k {doc['hub_stability_k_2k']:.2f}"
    )
    return 0 if _emit_doc(doc, args.out, args.format, summary) else 2


def _add_geometry_parser(sub: argparse._SubParsersAction) -> None:
    ge = sub.add_parser(
        "geometry",
        help="corpus geometry: Mahalanobis centrality vs reverse-kNN hubness",
    )
    gesub = ge.add_subparsers(dest="geometry_command", required=True)
    gp = gesub.add_parser(
        "profile",
        help="regularized Mahalanobis centrality, N_k, hub regions (issue #162)",
    )
    gp.add_argument("--embeddings", required=True, help=".npy corpus, shape (n, d)")
    gp.add_argument("--k", type=int, default=10, help="neighbourhood size (10)")
    gp.add_argument(
        "--metric",
        default="l2",
        choices=["cosine", "l2", "inner_product"],
        help="consumer metric used for reverse-kNN hubness (l2)",
    )
    gp.add_argument(
        "--sample",
        type=int,
        default=None,
        help="estimate N_k (and fit the covariance) from this many rows; "
        "default exact over all rows",
    )
    gp.add_argument(
        "--shrinkage",
        default="ledoit-wolf",
        help="'ledoit-wolf' (default) or a fixed intensity in [0, 1]",
    )
    gp.add_argument(
        "--eig-floor",
        type=float,
        default=1e-6,
        help="eigenvalue floor relative to the largest eigenvalue (1e-6)",
    )
    gp.add_argument("--central-quantile", type=float, default=0.25)
    gp.add_argument("--hub-quantile", type=float, default=0.99)
    gp.add_argument("--anti-quantile", type=float, default=0.10)
    gp.add_argument("--seed", type=int, default=0)
    gp.add_argument("--out", help="write the profile JSON here")
    gp.add_argument("--format", choices=["json", "text"], default="text")
    gp.set_defaults(func=_cmd_geometry_profile)


def _cmd_fuzz_retrieval(args: argparse.Namespace) -> int:
    import numpy as np

    from .fuzz import run_campaign

    try:
        corpus = np.asarray(np.load(args.embeddings, mmap_mode="r"))
        queries = np.asarray(np.load(args.queries, mmap_mode="r"))
        shrink = args.shrinkage
        if shrink != "ledoit-wolf":
            shrink = float(shrink)
        run = run_campaign(
            corpus,
            queries,
            args.out,
            k=args.k,
            budget=args.budget,
            seed=args.seed,
            mutators=tuple(m for m in args.mutators.split(",") if m),
            recall_floor=args.recall_floor,
            bits=args.bits,
            out_dim=args.out_dim,
            codec_seed=args.codec_seed,
            train_rows=args.train_rows,
            metric=args.metric,
            scorer=args.scorer,
            shrinkage=shrink,
            eig_floor=args.eig_floor,
            profile_sample=args.sample,
            corpus_path=args.embeddings,
            log=None if args.format == "json" else print,
        )
    except (OSError, ValueError) as e:
        print(f"fuzz retrieval: {e}", file=sys.stderr)
        return 2
    bc = run["by_class"]
    summary = (
        f"fuzz {run['budget']} candidates from {run['n_seed_queries']} queries, "
        f"seed {run['seed']}: {run['cells_covered']} cells, {run['retained']} cases "
        f"(certified violations {bc['certified_violation']}, consumer regressions "
        f"{bc['consumer_regression']}, stress discoveries {bc['stress_discovery']}); "
        f"worst recall@{run['k']} {run['worst_recall_at_k']:.2f}; cases in "
        f"{args.out}/cases"
    )
    if not _emit_doc(run, None, args.format, summary):
        return 2
    return 1 if bc["certified_violation"] else 0


def _cmd_fuzz_replay(args: argparse.Namespace) -> int:
    import numpy as np

    from .fuzz import BundleError, replay_bundle

    corpus = None
    try:
        if args.embeddings:
            corpus = np.asarray(np.load(args.embeddings, mmap_mode="r"))
        doc = replay_bundle(args.case, corpus)
    except BundleError as e:
        print(f"fuzz replay: INVALID bundle: {e}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print(f"fuzz replay: {e}", file=sys.stderr)
        return 2
    verdict = "REPRODUCED" if doc["reproduced"] else "MISMATCH"
    lines = [
        f"{doc['case_id']}: {verdict} (recorded recall "
        f"{doc['recorded']['recall_at_k']:.2f} {doc['recorded']['classification']}; "
        f"replayed {doc['replayed']['recall_at_k']:.2f} "
        f"{doc['replayed']['classification']})"
    ]
    lines += [
        f"  {d['field']}: recorded {d['recorded']} replayed {d['replayed']}"
        for d in doc["differences"]
    ]
    if not _emit_doc(doc, args.out, args.format, "\n".join(lines)):
        return 2
    return 0 if doc["reproduced"] else 1


def _add_fuzz_parser(sub: argparse._SubParsersAction) -> None:
    fz = sub.add_parser(
        "fuzz",
        help="geometry-aware retrieval fuzzing: exact vs compressed (issue #162)",
    )
    fzsub = fz.add_subparsers(dest="fuzz_command", required=True)
    fr = fzsub.add_parser(
        "retrieval",
        help="coverage-guided query mutation; retains cases as replay bundles",
    )
    fr.add_argument("--embeddings", required=True, help=".npy corpus, shape (n, d)")
    fr.add_argument("--queries", required=True, help=".npy seed queries, shape (m, d)")
    fr.add_argument("--out", required=True, help="campaign directory (must be empty)")
    fr.add_argument("--k", type=int, default=10)
    fr.add_argument("--budget", type=int, default=1000, help="mutated candidates")
    fr.add_argument("--seed", type=int, default=42)
    fr.add_argument("--mutators", default="radial,shell")
    fr.add_argument(
        "--recall-floor",
        type=float,
        default=0.9,
        help="recall@k below this is a consumer regression (0.9)",
    )
    fr.add_argument("--bits", type=int, default=4, choices=[2, 3, 4])
    fr.add_argument("--out-dim", type=int, default=None, help="PCA dimension")
    fr.add_argument("--codec-seed", type=int, default=0)
    fr.add_argument("--train-rows", type=int, default=20000, help="PCA fit rows")
    fr.add_argument(
        "--metric", default="cosine", choices=["cosine", "l2", "inner_product"]
    )
    fr.add_argument(
        "--scorer",
        default="exact",
        choices=["exact", "fast"],
        help="ADC scorer: 'exact' numpy reference (replays anywhere, default) "
        "or 'fast' (AVX2 kernel where present)",
    )
    fr.add_argument("--shrinkage", default="ledoit-wolf")
    fr.add_argument("--eig-floor", type=float, default=1e-6)
    fr.add_argument(
        "--sample", type=int, default=None, help="rows for the geometry profile"
    )
    fr.add_argument("--format", choices=["json", "text"], default="text")
    fr.set_defaults(func=_cmd_fuzz_retrieval)
    rp = fzsub.add_parser("replay", help="re-evaluate a case bundle; fails closed")
    rp.add_argument("case", help="a case directory (cases/case-NNNNNN)")
    rp.add_argument(
        "--embeddings", help="the corpus, when the bundle does not embed it"
    )
    rp.add_argument("--out", help="write the replay report JSON here")
    rp.add_argument("--format", choices=["json", "text"], default="text")
    rp.set_defaults(func=_cmd_fuzz_replay)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tqp",
        description="turboquant-pro unified CLI: trace, probe, plan, certify, "
        "verify, replay, monitor, observer, plugins, geometry, fuzz.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    _add_version_parser(sub)
    _add_plugin_parser(sub)
    _add_trace_parser(sub)
    _add_probe_parser(sub)
    _add_monitor_parser(sub)
    _add_certify_parser(sub)
    _add_verify_parser(sub)
    _add_plan_parser(sub)
    _add_observer_parser(sub)
    _add_feasibility_parser(sub)
    _add_capabilities_parser(sub)
    _add_compose_parser(sub)
    _add_replay_parser(sub)
    _add_index_parser(sub)
    _add_query_parser(sub)
    _add_anatomy_parser(sub)
    _add_hubdiff_parser(sub)
    _add_fabric_parser(sub)
    _add_geometry_parser(sub)
    _add_fuzz_parser(sub)
    return p


# The argv of the running command, for the ``invocation`` block (set by main()).
_ARGV: list[str] | None = None


def main(argv: list[str] | None = None) -> int:
    global _ARGV
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    _ARGV = argv
    try:
        return args.func(args)
    finally:
        _ARGV = None


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
