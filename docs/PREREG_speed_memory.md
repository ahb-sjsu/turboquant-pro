# Pre-registration: speed at fixed recall and bytes in RAM, against peers on one machine

**Status: REGISTERED 2026-12-23.** This file and the harness in `benchmarks/speed378/`
were committed together before any method ran on a registered arm. From here it is never
edited to fit results. Changes go in the amendment log (section 10) with a date and a
reason.

Issue: [#378](https://github.com/ahb-sjsu/turboquant-pro/issues/378). It also gives
[#379](https://github.com/ahb-sjsu/turboquant-pro/issues/379) its yardstick, since that
issue asks for each throughput step to be measured with this benchmark.

> **The question.** At the same recall@10 and the same bytes held in RAM, how many queries
> per second does turboquant-pro answer on one machine, compared with FAISS (including its
> own TurboQuant), RaBitQ, ScaNN, SVS and usearch?

The public comparison (`docs/PREREG_rabitq_public.md`, `benchmarks/RESULTS_rabitq_public.md`)
scored recall against **stored** bytes. It recorded search time and left it out, ran every
IVF baseline exhaustively, and counted packed bytes where RAM held more. This design
measures the three things it did not: speed, bytes in RAM, and routed search.

---

## 0. Decisions, settled by the owner on 2026-12-23

The draft of this file put six decisions to the owner, each with a recommendation. The
owner accepted all six as recommended.

| # | Decision | Settled as |
|---|---|---|
| D1 | Arms (section 2) | The four listed, with the 10M arm included |
| D2 | Peer list (section 3) | As listed. All five peer libraries install and import on Atlas (versions in section 3) |
| D3 | Verdict bars (section 6) | Ratio 1.25 and the A/A noise check |
| D4 | The `gatebrain` service on Atlas during timing | Stopped for the timed waves and restarted after. Each stop needs the owner's yes at the time |
| D5 | What a result may change (section 7) | As listed |
| D6 | Run it on Atlas only | Yes |

**What had run before registration.** The harness was exercised end to end (staging,
all builds, timed repeats, scoring) on a synthetic fixture of 30,000 rows in 64
dimensions (`stage.py --smoke`), which is not an arm. Each peer library's interface was
probed on small random arrays. No method had been built on or queried against a
registered arm, and the arms had not been staged.

One thing that fixture run showed bears on execution. Atlas was busy with other work at
the time (load average 13 to 17), and the same index measured twice per repeat gave
ratios of medians from 0.82 to 1.14. That is outside MC1's 0.90 to 1.10. MC1 is kept as
written. The timed waves therefore need a quieter machine than Atlas was at
registration, and a run taken on a machine that busy would be invalid by MC1.

## 1. What is claimed, and what the analyst already knows

No speed claim is under test, because the README makes none. The run produces a
measurement with a verdict per comparison (section 6) and one summary reading:

- **S1.** At matched bytes in RAM and recall@10 of at least 0.90, 0.95 and 0.99,
  turboquant-pro's throughput is FASTER than, COMPARABLE to, or SLOWER than each peer
  family.

**Prior knowledge, stated so it can be discounted.**

| Known before registration | Source | Consequence |
|---|---|---|
| Flat scan, wiki1024 1M rows at d512 and 3 bits, 8 threads: 16.0 ms per query | `docs/PLAN_scan_v3.md` | The analyst expects turboquant-pro's flat scan to be slower than fast-scan peers at one thread |
| Wikipedia 10M: 120 to 420 ms per query against 43 to 77 ms for an exhaustive rabitqlib IVF | `docs/PLAN_scan_v3.md` | The expected verdict against RaBitQ on the 10M arm is SLOWER |
| The kernel is AVX2 only and uses one core per query | issue #379 | Thread scaling with few queries is expected to be poor |
| FAISS's TurboQuant pull request reports lower recall than RaBitQ at equal bits | facebookresearch/faiss#5170, as cited in #378. Not re-read for this draft | No expectation is formed about speed from it |
| Recall of every method on GloVe-100, DBpedia 3-large and wiki1024 at matched stored bytes | `benchmarks/RESULTS_rabitq_public.md` | Recall on those arms is not blind. Speed and RAM are |

The expected outcome is therefore unfavourable to turboquant-pro on speed. A result of
SLOWER is not a failure of the run. It is the number #379 needs.

## 2. Arms

| Arm | Corpus | Dim | Rows | Queries | Metric | On Atlas today |
|---|---|---:|---:|---:|---|---|
| `glove-100-angular` | ann-benchmarks | 100 | 1,183,514 | 2,000 | cosine | yes, `/archive/ahb-sjsu/turboquant_bench` |
| `dbpedia-3large-1536-1m` | Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M | 1536 | 990,000 | 1,000 | cosine | yes, `/archive/tqp_real/dbpedia3072` |
| `wiki1024-10m` | CohereLabs/wikipedia-2023-11-embed-multilingual-v3 (en), rows 0 to 9,999,999 | 1024 | 9,999,000 | 1,000 | cosine | yes, `/archive/tqp_real/wiki1024` |
| `sift-128-euclidean` | ann-benchmarks | 128 | 1,000,000 | 2,000 | L2 | no, downloaded at staging |

- The first three arms are the public comparison's. `stage.py` reads them through that
  run's own `benchmarks/rabitq_public/datasets.py`, so the corpus rows, the queries and
  the normalization are the ones it used. The row counts in the table are that run's.
  Staging records the counts it finds.
- The cosine arms are staged L2-normalized. Peers run them as inner product, or as L2
  where that is the library's native metric (section 3). On unit vectors the three rank
  alike.
- `sift-128-euclidean` is the L2 arm the issue asks for. turboquant-pro lists L2 as a
  supported metric. `tq-flat` runs it through `TQEIndex(metric="l2")`. `IVFIndex` scores
  cosine only, so `tq-ivf` has no builds on this arm and is reported there as *not
  supported*. If the flat scan cannot run the arm either, that is reported the same way.
- Ground truth is exact top-10, computed by `stage.py` for every arm. Where a dataset
  ships neighbours (the two ann-benchmarks files) they are kept beside it, their
  agreement with the exact top-10 is recorded, and recall against them is also recorded.
- Data identities are sha256 hashes of the staged files, written to
  `benchmarks/speed378/DATA_MANIFEST.json`. That file is committed after staging and
  before any index is built. The draft said it would be committed with the harness.
  Staging comes after this registration, so the manifest follows it.
- Each arm's queries are split once, by a seeded shuffle (seed 378), into a **selection
  half** and a **report half**. Section 5 says how they are used.

## 3. Methods

Every method is swept over the registered grid in `benchmarks/speed378/families.py`. A
*build* is one stored index. A *search point* is one setting of the search knobs on a
build. `python run.py list` prints the grid of an arm. Below, `d` is the arm's dimension
and `nprobe` runs over 1, 2, 4, ..., 256.

| Family | Builds | Search points per build |
|---|---|---|
| `tq-flat` | turboquant-pro `TQEIndex`, bits 2, 3, 4, at dimension d, and also d/2 and d/4 by PCA on the two arms with d above 256 | rerank 0, 2, 5, 10, with `mode="fast"` |
| `tq-ivf` | turboquant-pro `IVFIndex`, bits 3, 4, at d, and also d/2 on the two arms with d above 256. Cosine arms only | nprobe, and the adaptive stop (`nprobe=None`), each with rerank 0 and 5 |
| `faiss-flat` | `IndexFlat` | one. The exact reference for speed and RAM |
| `faiss-sq` | `IndexScalarQuantizer` with `QT_4bit` and `QT_8bit`, and the fast-scan `SQ4fs` | rerank 0, 5 |
| `faiss-turboq` | FAISS's own TurboQuant: `IndexScalarQuantizer` with `QT_2bit_tq`, `QT_3bit_tq`, `QT_4bit_tq`, `QT_5bit_tq`, and `IVF{nlist},SQtq4` | rerank 0, 5. The IVF build also over nprobe |
| `faiss-pqfs` | `PQ{m}x4fs` and `IVF{nlist},PQ{m}x4fs` for m = d/2 and d/4 | rerank 0, 5. The IVF builds also over nprobe |
| `faiss-rabitq` | `IVF{nlist},RaBitQ`, `RaBitQ2`, `RaBitQ4`, and the fast-scan `RaBitQfs`, `RaBitQfs4`, in FAISS's L2 metric | nprobe, each with rerank 0 and 5 |
| `rabitqlib` | the official `rabitqlib.IvfIndex`, `nbits` 1, 2, 4, metric L2 | nprobe, each with rerank 0 and 5 |
| `scann` | tree with `nlist` leaves, asymmetric hashing with 2 dimensions per block, reorder. Anisotropic threshold 0.2 on the cosine arms | leaves searched over the nprobe values, reorder depth 50 and 200 |
| `usearch` | HNSW, connectivity 16, expansion at build 128, storage `i8` and `f16` | expansion at search 16, 32, 64, 128, 256, 512 |
| `svs` | Intel SVS Vamana, degree 32, build window 128, on LVQ8 and on LVQ4 with an 8-bit residual | search window 10, 20, 40, 80, 160, 320 |

Pinned versions, in a fresh environment on Atlas (`pip freeze` is saved with the
results): faiss-cpu 1.16.1, rabitqlib 0.10.1, scann 1.4.2, usearch 2.26.6,
scalable-vs 0.5.1, numpy 2.5.5. turboquant-pro is the commit that carries this
registration, with kernel version 5.

Rules that hold for every family:

- **Routed search is allowed.** `nlist = 2^round(log2(4 sqrt(N)))` for every IVF method.
  Every IVF method trains on the same seeded sample of 40 rows per cell. Flat quantizers
  that need training use the same seeded sample of 200,000 rows.
- **Rerank is one routine for every family that uses it.** A search point with rerank
  `r` asks the index for `10 r` candidates, and the harness re-scores them exactly from
  the float32 rows (`common.rerank`). The time is inside the timed batch. The rows it
  reads are counted in that point's RAM as `4 d` bytes per vector (section 4). ScaNN
  reorders from rows it keeps itself, which are already in its measured RAM. `usearch`
  and `svs` run as they are.
- **FAISS's TurboQuant** is exposed in 1.16.1 as scalar-quantizer types, not as an index
  class. The names in the table were read from the pinned library before registration.
  The library also has `tqmse` and `eden` types. They are not in the grid.
- **A family or build that does not build or does not run on Atlas's CPU** (Xeon
  E5-2690 v3, AVX2, no AVX-512) is reported as missing with the error. It is not
  replaced.
- Graph indexes (`usearch`, `svs`) hold a graph that the quantizer families do not.
  They are scored in the same memory windows on total bytes in RAM, graph included.

## 4. Measurement

One process per (arm, build) for building, and one per (arm, build, thread count,
repeat) for measuring. `benchmarks/speed378/config.json` holds every number below.

- **Build.** The index is built once with 12 threads and saved. Build time and the peak
  resident memory of the build are recorded and reported as description.
- **Bytes in RAM per vector.** The measuring process imports the family's library (for
  turboquant-pro it also builds and searches a throwaway index of 512 random rows, so
  that the compiled kernel and lazily imported modules are loaded), reads its resident
  set size, loads the index, runs 4 warm-up queries at the build's first and
  last search point, and reads its resident set size again. The index figure is the
  difference divided by N. A search point that reranks adds `4 d`, the float32 rows the
  rerank reads. The figure is the median over the repeats. It counts what the library
  holds for search: codes, norms, ids, graphs, centroids. The bytes of the saved index on
  disk are reported beside it. The draft promised an analytic size there. The disk size
  takes its place, because it is measured the same way for every library.
- **Recall@10** per query against the exact top-10, on each half of the queries.
- **Throughput.** Queries per second for each half submitted as one batch, at 1 thread
  and at 12 threads. The batch is submitted again, whole, until one second of search
  time has passed, and the rate is taken over all passes. Recall is from the first pass. The thread count is given to each library through its own control
  and through the environment, and checked against the process's CPU time (MC4).
- **Slow points.** Before timing a search point the harness runs 20 queries. If they run
  below 5 queries per second, the point is timed on the first 100 queries of each half
  and marked `short_batch`. Its recall is then over those 100 queries.
- **Latency.** One query per call at 1 thread, over the first 200 queries of the report
  half (20 for a `short_batch` point): p50 and p99.
- **Repeats.** Every measurement is taken 5 times. Within a repeat the (build, thread
  count) processes of all families run in a seeded shuffled order, so a slow period of
  the machine falls on every family. The figure reported is the median of 5.
- **Machine state.** Measuring processes are pinned with `taskset` to logical CPU 12 at
  1 thread and to CPUs 12 to 23 at 12 threads. These are 12 physical cores of one
  package and one NUMA node. Their hyperthread siblings are CPUs 36 to 47, which the
  harness does not use. The governor is `schedutil`. Package temperatures at the start
  and end of each process and the load average are recorded.

## 5. Operating points and matching

1. **Selection is done on the selection half only.** At a recall target R in {0.90,
   0.95, 0.99}, a search point is *qualified* when its recall@10 on the selection half,
   averaged over the repeats, is at least R. Among qualified points the fastest is the
   one with the highest median QPS on the selection half. A family with no qualified
   point at R has no operating point there. That is reported.
2. **Everything in a verdict comes from the report half.** The QPS and recall of a chosen
   point are those measured on queries that took no part in choosing it. Its report-half
   recall may fall below R. It is reported as measured and stays in.
3. **Memory matching is two-sided,** as in the public comparison. The anchors
   on the turboquant-pro side are the fastest qualified point of `tq-flat` and the
   fastest qualified point of `tq-ivf`. For an anchor holding B bytes in RAM per vector,
   the matched peer is the peer family's fastest qualified point holding between 0.80 B
   and 1.05 B. The anchor on the peer side is the family's fastest qualified point. For
   B' bytes, the matched turboquant-pro point is the fastest qualified point of either
   turboquant-pro family between 0.80 B' and 1.05 B'. A pair found from both sides counts once.
   An anchor with nothing in its window is a byte gap. It is reported and not scored.
4. **An unmatched view is also reported:** the QPS against recall curve of every family at
   each thread count, and the bytes in RAM of each point, with no matching. It carries no
   verdict.

## 6. Checks and verdicts

**Checks. All must pass or the run is invalid.**

- **MC1, the machine repeats itself.** On every arm, the `tq-flat` build at full
  dimension and 4 bits is measured a second time in every repeat, under the name
  `tq-flat-aa`, at a different place in the shuffled order. For each of its search
  points, each half and each thread count, the ratio of the two medians must lie between
  0.90 and 1.10. This is the noise the verdict bars are set against.
- **MC2, recall agrees with the public comparison.** For `tq-flat` at full dimension and
  4 bits with no rerank, recall@10 over all of an arm's queries must be within 0.02 of
  the single-pass value the public comparison recorded for the same configuration:
  0.8599 on `glove-100-angular` (`tq-d100-b4`, against the neighbours the dataset
  ships), 0.9710 on `dbpedia-3large-1536-1m` and 0.9622 on `wiki1024-10m` (`tqfix`, the
  corrected kernel). The draft compared the rerank-5 value within 0.01. That value is
  1.0000 on both high-dimensional arms, where nearly any index would pass, so the
  single-pass value is the stricter check. The tolerance is 0.02 because the kernel has
  changed from version 2 to version 5 since that run.
- **MC3, the exact baseline is exact.** `faiss-flat` recall@10 is at least 0.999 on every
  arm.
- **MC4, thread counts are real.** For every timed cell, CPU time divided by wall time is
  at most the requested thread count plus 0.5.
- **MC5, no repeat ran hot.** A repeat whose package temperature reached 90 °C is
  discarded and rerun, and the rerun is logged. A cell is never rerun for its result.

**Verdict per matched pair,** on the ratio `r` of turboquant-pro's median QPS to the
peer's, and on the 5 per-repeat ratios taken in interleaved order:

- FASTER if `r >= 1.25` and all 5 per-repeat ratios exceed 1.
- SLOWER if `r <= 0.80` and all 5 per-repeat ratios are below 1.
- COMPARABLE if `0.80 < r < 1.25`.
- INCONCLUSIVE otherwise, and whenever the two points do not share all 5 repeats.

The bar of 1.25 is two and a half times the widest spread MC1 tolerates. If MC1 shows a
spread above 1.10 the run is invalid, and the bar is not loosened to rescue it.

**Summary reading S1,** per peer family, over its scored pairs on all arms, recall targets
and both thread counts (INCONCLUSIVE stays in the denominator):

- turboquant-pro is **faster than** the family if FASTER is at least 2/3 of pairs and
  SLOWER is none.
- **slower than** the family if SLOWER is at least 2/3 of pairs.
- **comparable to** the family if FASTER plus COMPARABLE is at least 2/3 and SLOWER is at
  most 1/6.
- **mixed** otherwise.

Per-arm and per-thread-count tables are reported as description, not as separate tests.
Latency, build time and the unmatched curves carry no verdict.

## 7. What each outcome changes (decided now)

| Outcome | README and docs | Issues |
|---|---|---|
| Faster than or comparable to every peer family that ran | A speed statement may be added, scoped to the arms, recall targets, thread counts and this machine | #378 closes |
| Slower than one or more families | No speed claim. The README's retrieval paragraph gains one sentence giving the measured ratio against the fastest matched peer, with the arm and thread count | #378 closes. #379's steps are ordered by the largest measured gaps |
| Mixed | The measured table is linked. No summary adjective is used | #378 closes |
| Run invalid | Nothing changes. The failed check is reported | #378 stays open |

In every case `docs/DESIGN_fast_adc.md` section 4 gets the QPS against recall plot it
lists as open, and the bytes-in-RAM figures replace packed bytes wherever a document
states what the index holds in memory. Nothing is tuned on these outputs. A change to the
kernel made after this run is measured by a new run of the same harness, as #379 asks.

## 8. Execution rules

- Atlas only (HP Z840, two Xeon E5-2690 v3, 251 GB RAM), CPU only. No GPU is used.
- The order is: environment, staging with hashes, ground truth, builds, then a
  **calibration wave** (`run.py time --calibration`): one build per family on the
  smallest arm, measured once at each thread count and written apart from the results.
  It gives the time per process. The projected hours for the full grid are reported to
  the owner before the timed waves start. No estimate is given here, because none has
  been measured.
- Builds may use up to 12 threads and run outside the timed waves. During a timed wave
  nothing else of this project runs on Atlas.
- At most 12 threads are ever used, which is inside the machine's thermal limit of 20.
- A cell that fails for an operational reason (out of memory, a discarded hot repeat) is
  rerun unchanged and logged.
- No cell, configuration, family or arm is added or dropped after the timed waves start
  without an amendment.

## 9. Known limitations

- One machine and one CPU generation without AVX-512. Peers with AVX-512 paths (FAISS,
  SVS, ScaNN) would be faster on newer hardware, and so might the ratios differ.
- Atlas is shared. Other work on its CPUs is not under this run's control. Interleaved
  repeats and MC1 bound the effect. They do not remove it.
- Queries on the two embedding arms are held-out corpus rows, so they are in distribution.
- Recall on three of the four arms is not blind (section 1).
- Operating points are chosen from a registered grid. A peer tuned by its own authors
  beyond that grid could be faster.
- The shared rerank is Python and numpy. A library's own rescoring path could be faster.
  The cost falls on turboquant-pro and on the FAISS and rabitqlib families alike, and
  not on ScaNN, which reorders natively.
- Bytes in RAM come from the resident set size. Allocator slack and thread stacks are in
  the figure, and it is least exact on the smallest arm.
- At 12 threads the queries arrive as one batch. Throughput under many concurrent
  single-query callers is not measured.
- No filtered, streaming or out-of-distribution track, and no ann-benchmarks or
  big-ann-benchmarks submission. The issue lists those, and they are not in this run.
- Qdrant's TurboQuant and Weaviate's RQ are servers, not libraries. They are not in this
  run, because a client-server round trip would be measured along with the index.
- The largest arm is 10M rows.

## 10. Amendment log

**Amendment 1, 2026-12-24, before any index was built. Staging fix, no rule changed.**
`stage.py` could not download `sift-128-euclidean.hdf5`: the server refused Python's
default client name with HTTP 403, and the script then failed on a missing file instead
of stopping with the reason. The script now sends a generic client name and stops with
a message when a download fails. The other three arms had staged before the failure and
are unchanged. No measurement code, grid, bar or check is touched.

**Amendment 2, 2026-12-24, before any index of `wiki1024-10m` was built and before any
measurement. Build path of `tq-flat` on the 10M arm, no rule changed.** The one-shot
`TQEIndex.create` peaked at 38.6 GB of resident memory building from the 5.7 GB corpus
of `dbpedia-3large-1536-1m`. At that proportion the 41 GB corpus of `wiki1024-10m` would
not fit in Atlas's memory. On an arm above 2,000,000 rows `tq-flat` now creates the index
from the first 200,000 rows and adds the rest in blocks of 200,000 through
`TQEIndex.add`. The PCA basis is fitted on the same first 200,000 rows either way. On a
synthetic corpus of 30,000 rows the two paths returned scores within 0.0003 of each
other, and identical top-10 ids in three of four configurations; the fourth differed on
near ties. The three 1M-row arms were built one-shot, as registered, and are not
rebuilt. Build time and build memory on the 10M arm therefore describe the block-wise
path. The grid, the search path, the bars and the checks are unchanged.

**Amendment 3, 2026-12-24, before any timed wave. The slow-point rule, chosen by the
owner.**

*What was known.* All indexes of the three 1M-row arms were built. The calibration wave
had run on `glove-100-angular`: one build per family, once at each thread count, stored
apart from the results. No timed repeat existed. The calibration showed that exhaustive
scans without a fast path are very slow at one thread: about 1 query per second for
FAISS's 2-bit TurboQuant type, about 3 for its 4-bit scalar quantizer, 20 for
`faiss-flat` and 48 for `tq-flat` at 2 bits. A flat scan's cost grows with rows times
dimension, about 13 times GloVe's on `dbpedia-3large-1536-1m` and about 86 times on
`wiki1024-10m`. From that the analyst estimated about 470 hours for the registered
grid. The estimate is an extrapolation from one arm. The owner was given three options
(this rule, dropping one-thread measurement on the two large arms, or running as
registered) and chose this rule.

*The rule.* Every search point is first probed with 20 queries, as registered. If the
probe runs below 1 query per second:

- the point is recorded from the probe alone: its rate and its recall@10 over those 20
  queries (the first 20 queries of the arm, not a half), marked `probe_only`;
- it is measured in repeat 1 only. Later repeats of the same (build, thread count) skip
  it;
- it takes no part in selection, matching or any verdict, and it is not an operating
  point. `scored.json` lists every such point under `below_1_qps` with its probe rate,
  recall and bytes in RAM.

The rule is the same for every family, turboquant-pro's included. A point probed at or
above 1 query per second in repeat 1 that falls below it in a later repeat is recorded
from the probe in that repeat. It then lacks a repeat, and any pair it is in is
INCONCLUSIVE by the rule of section 6.

*What it costs the result.* A family whose only qualified points at a recall target
are below 1 query per second has no operating point there. Comparisons that would have
been scored against such points are not scored. From the calibration, most of those
are slow peer points (FAISS's scalar and TurboQuant types at one thread on the two
large arms), against which turboquant-pro would probably have been FASTER, and some
are `tq-flat` at one thread on `wiki1024-10m`. The summary reading S1 is therefore
taken over fewer pairs than registered, and the `below_1_qps` table must be read
beside it.

*One other change, to the same end.* The warm-up before the memory reading is 1 query
at the build's first and last search point, not 4. At 0.01 queries per second, 8
warm-up queries would take more than ten minutes in every process.

The estimate with this rule is about 70 to 75 hours. The grid, the bars, the checks
and section 7 are unchanged.

Differences between the draft of this file and the registered text are stated where
they occur (sections 2, 4 and 6) and were made before registration.
