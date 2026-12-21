# TurboQuant Pro: Open-source TurboQuant for LLM KV cache compression
# Copyright (c) 2025 Andrew H. Bond
# MIT License

"""
General-purpose auto-compression with Pareto sweep.

Sweeps PCA dimensions, bit widths, and packing strategies to find the
Pareto-optimal compression configuration that meets a quality target.

Prefer a retrieval target (``recall@k``) — it is the signal that matches how the
vectors are used, and it is *measured*, not approximated. ``cosine`` is also
accepted, but it is a reconstruction diagnostic that can read high while ranking
collapses, so it is the weaker choice for an accept/reject decision.

Usage::

    from turboquant_pro.auto_compress import auto_compress

    result = auto_compress(
        embeddings,                  # (n, dim) float32
        target="recall@10 >= 0.90",  # acceptance signal: measured recall@k
    )

    print(result.config)             # Best config found
    print(result.compressed)         # Compressed embeddings
    print(result.ratio)              # Achieved compression ratio
"""

from __future__ import annotations

import logging
import re
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Result dataclass                                                     #
# ------------------------------------------------------------------ #


@dataclass
class AutoCompressResult:
    """Result of an auto_compress sweep.

    Attributes:
        config: Dictionary describing the chosen configuration.
        compressed: List of compressed embedding objects.
        ratio: Achieved compression ratio (original / compressed).
        mean_cosine: Mean cosine similarity of round-trip reconstruction.
        min_cosine: Minimum cosine similarity.
        candidates: All Pareto-optimal configurations found.
        met_target: Whether ``config`` meets the target. ``False`` means no
            candidate met it and ``config`` is the best on the target's own
            axis: report it, do not accept it.
        target: The target the sweep selected on.
        skipped: Candidates the sample could not support, each with a reason
            (a PCA dimension needs at least that many fitting rows).
        fit_overlaps_eval: True when the corpus was too small to hold the
            evaluation rows out of the PCA fit, so quality reads optimistic.
    """

    config: dict
    compressed: list
    ratio: float
    mean_cosine: float
    min_cosine: float
    candidates: list[dict]
    met_target: bool = False
    target: str = ""
    skipped: list[dict] = field(default_factory=list)
    fit_overlaps_eval: bool = False


# ------------------------------------------------------------------ #
# Target parsing                                                       #
# ------------------------------------------------------------------ #

_TARGET_PATTERN = re.compile(r"(cosine|recall@\d+|ratio)\s*(>|>=|<|<=)\s*([\d.]+)")


def _parse_target(target: str) -> tuple[str, str, float]:
    """Parse a target constraint string.

    Returns (metric, operator, threshold).

    Supported formats:
        - ``"cosine > 0.97"``
        - ``"cosine >= 0.95"``
        - ``"ratio > 20"``
        - ``"recall@10 > 0.90"``
    """
    m = _TARGET_PATTERN.match(target.strip())
    if not m:
        raise ValueError(
            f"Cannot parse target '{target}'. "
            f"Expected format like 'cosine > 0.97' or 'ratio > 20'."
        )
    return m.group(1), m.group(2), float(m.group(3))


def _meets_target(metric: str, op: str, threshold: float, result: dict) -> bool:
    """Check whether a candidate result meets the target constraint.

    Each metric reads its *own* measured field. A ``recall@k`` target is never
    silently answered with cosine — if recall was not measured for this candidate
    (``recall_ks`` not threaded through the sweep), this raises rather than
    substituting a different, over-optimistic signal.
    """
    if metric == "ratio":
        value = result["ratio"]
    elif metric == "cosine":
        value = result["mean_cosine"]
    elif metric.startswith("recall@"):
        if metric not in result:
            raise ValueError(
                f"target metric {metric!r} was not measured for this candidate; "
                "recall must be measured, not aliased to cosine"
            )
        value = result[metric]
    else:
        raise ValueError(f"unknown target metric {metric!r}")

    if op == ">":
        return value > threshold
    if op == ">=":
        return value >= threshold
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    return False


#: The retrieval metric a ``ratio`` target is traded against (a ratio target
#: says how small, not how good; quality is still judged on retrieval).
RATIO_QUALITY = "recall@10"

#: PCA is fitted on at least this many rows, and on at least twice the
#: output dimension when the corpus has them.
MIN_FIT_ROWS = 1000


def quality_key(metric: str) -> str:
    """The candidate field a target's metric ranks on."""
    if metric == "cosine":
        return "mean_cosine"
    if metric == "ratio":
        return RATIO_QUALITY
    return metric


def select_candidate(candidates: list[dict], target: str) -> tuple[dict, bool]:
    """Pick the candidate a target asks for; return ``(best, met_target)``.

    Among candidates meeting the target: the most compressed for a quality
    target (recall, cosine), the best recall for a ratio target. When none
    meets it, the best on the target's own axis, with ``met_target`` False.
    Used by :func:`auto_compress` and by ``tqp plan embeddings`` under a
    byte budget, so both select on the declared metric (issue #356).
    """
    if not candidates:
        raise ValueError("no candidates to select from")
    metric, op, threshold = _parse_target(target)
    q = quality_key(metric)
    meeting = [c for c in candidates if _meets_target(metric, op, threshold, c)]
    if meeting:
        if metric == "ratio":
            return max(meeting, key=lambda c: (c[q], c["ratio"])), True
        return max(meeting, key=lambda c: (c["ratio"], c[q])), True
    return max(candidates, key=lambda c: (c[q], c["ratio"])), False


def fit_pca(fit_rows: np.ndarray, pca_dim: int):
    """Fit ``PCAMatryoshka`` to ``pca_dim`` on ``max(MIN_FIT_ROWS, 2 * pca_dim)``
    of ``fit_rows`` (all of them if fewer). Raises ``ValueError`` when there are
    fewer rows than components."""
    from .pca import PCAMatryoshka

    n_fit = min(len(fit_rows), max(MIN_FIT_ROWS, 2 * pca_dim))
    if n_fit < pca_dim:
        raise ValueError(
            f"PCA to {pca_dim} dimensions needs at least {pca_dim} fitting rows; "
            f"{len(fit_rows)} are available"
        )
    pca = PCAMatryoshka(input_dim=fit_rows.shape[1], output_dim=pca_dim)
    pca.fit(fit_rows[:n_fit])
    return pca


def split_eval_fit(
    n: int, sample_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Indices ``(eval, fit, overlaps)``: ``sample_size`` evaluation rows held
    out of the fitting rows. When ``n <= sample_size`` every row does both and
    ``overlaps`` is True."""
    if n <= sample_size:
        idx = np.arange(n)
        return idx, idx, True
    perm = rng.permutation(n)
    return np.sort(perm[:sample_size]), np.sort(perm[sample_size:]), False


# ------------------------------------------------------------------ #
# Sweep engine                                                         #
# ------------------------------------------------------------------ #


def _evaluate_config(
    pca,
    sample: np.ndarray,
    pca_dim: int | None,
    bits: int,
    weighted: bool,
    avg_bits: float,
    seed: int,
    recall_ks: tuple[int, ...] = (),
) -> dict:
    """Evaluate one compression configuration on the held-out ``sample``.

    ``pca`` is the basis already fitted for ``pca_dim`` (``None`` when no PCA
    is applied); it is fitted once per dimension, not once per configuration.
    ``recall_ks`` names the retrieval cut-offs the target actually cares about;
    for each ``k`` a true recall@k (exact vs. reconstructed rankings, via
    :func:`~turboquant_pro.autotune.compute_recall_at_k`) is measured and stored
    as ``result["recall@k"]``. Cosine is kept only as a labeled diagnostic.
    """
    from .autotune import compute_recall_at_k
    from .pgvector import TurboQuantPGVector

    dim = sample.shape[1]
    label_parts = []

    t0 = time.perf_counter()

    if pca is not None and pca_dim is not None and pca_dim < dim:
        label_parts.append(f"PCA-{pca_dim}")
        if weighted:
            pipeline = pca.with_weighted_quantizer(avg_bits=avg_bits, seed=seed)
            label_parts.append("+".join(f"{n}d@{b}b" for n, b in pipeline.bit_schedule))
            compressed_list = [pipeline.compress(emb) for emb in sample]
            recons = np.stack([pipeline.decompress(c) for c in compressed_list])
        else:
            pipeline = pca.with_quantizer(bits=bits, seed=seed)
            label_parts.append(f"TQ{bits}")
            compressed_list = pipeline.compress_batch(sample)
            recons = np.asarray(pipeline.decompress_batch(compressed_list))
        ratio = pipeline.compression_ratio
    else:
        # No PCA, just TurboQuant
        tq = TurboQuantPGVector(dim=dim, bits=bits, seed=seed)
        label_parts.append(f"TQ{bits}")
        compressed_list = tq.compress_batch(sample)
        recons = np.asarray(tq.decompress_batch(compressed_list))
        bytes_per_emb = compressed_list[0].size_bytes
        ratio = (dim * 4) / bytes_per_emb

    recons = recons.astype(np.float32, copy=False)
    num = np.einsum("ij,ij->i", sample, recons)
    den = np.linalg.norm(sample, axis=1) * np.linalg.norm(recons, axis=1) + 1e-30
    sims_arr = num / den

    # Measure true recall@k for the cut-offs the target asks about. Queries and
    # corpus are split out of the evaluation sample (as compute_recall_at_k does),
    # comparing exact rankings against rankings over the reconstructed vectors.
    recall_metrics: dict[str, float] = {}
    if recall_ks:
        recon_arr = recons
        sample_arr = np.asarray(sample, dtype=np.float32)
        # A fifth of the held-out sample queries the other four fifths.
        n_queries = max(1, min(len(sample_arr) // 5, 200))
        for k in recall_ks:
            recall_metrics[f"recall@{k}"] = round(
                compute_recall_at_k(sample_arr, recon_arr, n_queries, k), 6
            )

    elapsed = time.perf_counter() - t0

    return {
        "label": " + ".join(label_parts),
        "pca_dim": pca_dim,
        "bits": bits,
        "weighted": weighted,
        "avg_bits": round(avg_bits if weighted else bits, 2),
        "mean_cosine": round(float(sims_arr.mean()), 6),
        "min_cosine": round(float(sims_arr.min()), 6),
        "std_cosine": round(float(sims_arr.std()), 6),
        "ratio": round(ratio, 1),
        "time_s": round(elapsed, 3),
        "compressed": compressed_list,
        **recall_metrics,
    }


def _pareto_filter(
    candidates: list[dict], quality_key: str = "mean_cosine"
) -> list[dict]:
    """Keep only Pareto-optimal candidates (quality vs compression).

    ``quality_key`` is the quality axis to trade against compression ratio. It
    must match the target metric so a genuinely-best candidate is never pruned on
    a different axis (e.g. a recall target must rank the frontier by recall, not
    by the cosine diagnostic).
    """
    # Sort by ratio descending (most compression first)
    candidates.sort(key=lambda c: c["ratio"], reverse=True)

    pareto = []
    best_quality = -1.0
    for c in candidates:
        if c[quality_key] > best_quality:
            best_quality = c[quality_key]
            pareto.append(c)

    return pareto


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #


def auto_compress(
    embeddings: np.ndarray,
    target: str = "recall@10 >= 0.90",
    sample_size: int = 1000,
    pca_dims: list[int] | None = None,
    bit_widths: list[int] | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> AutoCompressResult:
    """Automatically find the best compression for embeddings.

    Sweeps PCA dimensions, bit widths (2/3/4), and uniform vs
    eigenvalue-weighted quantization.  Returns the configuration with
    the highest compression ratio that meets the quality target.

    Args:
        embeddings: 2D float32 array of shape ``(n, dim)``.
        target: Quality constraint string.  Supported formats:

            - ``"recall@10 >= 0.90"`` (the default) — true recall@k (exact vs.
              reconstructed rankings); the acceptance signal that matches how
              the vectors are used.
            - ``"ratio > 20"`` — minimum compression ratio; among recipes that
              reach it, the one with the best recall@10 is chosen.
            - ``"cosine > 0.97"`` — mean cosine similarity. A reconstruction
              diagnostic, not a retrieval guarantee (it can read high while
              ranking collapses); accepted with a warning.

        sample_size: Rows held out to measure quality on (default 1000). A
            fifth of them query the rest. PCA is fitted on the other rows, on
            ``max(1000, 2 * pca_dim)`` of them; a PCA dimension the corpus
            cannot fit is skipped and listed in ``skipped``. When the corpus
            has no more than ``sample_size`` rows, every row both fits and
            evaluates and ``fit_overlaps_eval`` is set. Recall on a sample is
            higher than on a full corpus (fewer near neighbours to confuse).
        pca_dims: PCA output dimensions to sweep.  ``None`` auto-selects
            based on input dim (e.g., ``[dim, dim//2, dim//4]``).
        bit_widths: Bit widths to sweep.  Default ``[2, 3, 4]``.
        seed: Random seed for reproducibility.
        verbose: Print progress and results.

    Returns:
        AutoCompressResult with the best config, compressed data, all
        Pareto-optimal candidates and ``met_target``. When nothing meets the
        target, ``config`` is the best on the target's axis and
        ``met_target`` is False.

    Example::

        result = auto_compress(embeddings, target="recall@10 >= 0.90")
        print(f"Best: {result.config['label']} at {result.ratio}x")
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    n, dim = embeddings.shape
    metric, op, threshold = _parse_target(target)
    if metric == "cosine":
        warnings.warn(
            "a cosine target selects on reconstruction cosine, a diagnostic that "
            "can read high while ranking collapses; prefer 'recall@10 >= 0.90'",
            UserWarning,
            stacklevel=2,
        )

    # Recall is measured at the target's own k (never aliased to cosine), and
    # always at 10 so every recipe carries a retrieval number; a ratio target
    # is traded against recall@10.
    ks = {int(RATIO_QUALITY.split("@", 1)[1])}
    if metric.startswith("recall@"):
        ks.add(int(metric.split("@", 1)[1]))
    recall_ks = tuple(sorted(ks))

    if bit_widths is None:
        bit_widths = [2, 3, 4]

    if pca_dims is None:
        # Auto-select PCA dims based on input dimension
        candidates_dims = [dim]  # No PCA
        for frac in [0.75, 0.5, 0.375, 0.25, 0.125]:
            d = max(16, int(dim * frac))
            if d < dim:
                candidates_dims.append(d)
        pca_dims = sorted(set(candidates_dims), reverse=True)

    # Evaluation rows are held out of the PCA fit (issue #355).
    rng = np.random.default_rng(seed)
    eval_idx, fit_idx, overlaps = split_eval_fit(n, sample_size, rng)
    sample = embeddings[eval_idx]
    fit_rows = embeddings[fit_idx]

    if verbose:
        print(f"Auto-compress: {n:,} x {dim}d, target: {target}")
        print(f"Sweeping: PCA dims {pca_dims}, bits {bit_widths}")
        print()

    candidates = []
    skipped: list[dict] = []

    for pca_dim in pca_dims:
        effective_dim = pca_dim if pca_dim < dim else None
        pca = None
        if effective_dim is not None and len(fit_rows) < effective_dim:
            skipped.append(
                {
                    "pca_dim": effective_dim,
                    "reason": (
                        f"PCA to {effective_dim} dimensions needs at least "
                        f"{effective_dim} fitting rows; {len(fit_rows)} are "
                        "available"
                    ),
                }
            )
            if verbose:
                print(f"  skip PCA-{effective_dim}: {skipped[-1]['reason']}")
            continue
        if effective_dim is not None:
            pca = fit_pca(fit_rows, effective_dim)  # once per dimension

        for bits in bit_widths:
            # Uniform quantization
            result = _evaluate_config(
                pca,
                sample,
                effective_dim,
                bits,
                weighted=False,
                avg_bits=float(bits),
                seed=seed,
                recall_ks=recall_ks,
            )
            candidates.append(result)

            if verbose:
                _print_candidate(result, recall_ks)

        # Eigenweighted (only if PCA is applied)
        if effective_dim is not None:
            for avg in [2.5, 3.0, 3.5]:
                result = _evaluate_config(
                    pca,
                    sample,
                    effective_dim,
                    3,
                    weighted=True,
                    avg_bits=avg,
                    seed=seed,
                    recall_ks=recall_ks,
                )
                candidates.append(result)

                if verbose:
                    _print_candidate(result, recall_ks)

    if not candidates:
        raise ValueError(
            f"no candidate could be evaluated on {n} rows: "
            + "; ".join(sk["reason"] for sk in skipped)
        )

    # Pareto frontier and selection, both on the target's own quality axis.
    pareto = _pareto_filter(candidates, quality_key=quality_key(metric))
    best, met = select_candidate(pareto, target)
    if not met:
        # The frontier keeps the best on the axis, so this is the overall best.
        logger.warning("no configuration meets target %r", target)
        if verbose:
            print(
                f"\nWARNING: No config meets target '{target}'. "
                f"Returning the best on {quality_key(metric)}, not accepted."
            )

    if verbose:
        print(f"\nBest: {best['label']} — ratio={best['ratio']}x, met={met}")

    # Strip compressed lists from candidates for memory
    pareto_clean = [{k: v for k, v in c.items() if k != "compressed"} for c in pareto]

    return AutoCompressResult(
        config={k: v for k, v in best.items() if k != "compressed"},
        compressed=best["compressed"],
        ratio=best["ratio"],
        mean_cosine=best["mean_cosine"],
        min_cosine=best["min_cosine"],
        candidates=pareto_clean,
        met_target=met,
        target=target,
        skipped=skipped,
        fit_overlaps_eval=overlaps,
    )


def _print_candidate(result: dict, recall_ks: tuple[int, ...]) -> None:
    rec = "".join(f"recall@{k}={result[f'recall@{k}']:.4f}  " for k in recall_ks)
    print(
        f"  {result['label']:>30s}  {rec}"
        f"ratio={result['ratio']:>5.1f}x  "
        f"[cosine {result['mean_cosine']:.4f}]  "
        f"({result['time_s']:.2f}s)"
    )
