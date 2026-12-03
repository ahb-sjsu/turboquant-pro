# Planner P0 exit test: results

Registered in `docs/PREREG_planner_exit.md` (#211, Amendment 1 #214). Issue #172. Scored 2026-12-03 by the
registered scorer, `python -m planner_exit.score`, on the 42 plan records committed at `cfed727` and the RaBitQ
campaign's grid results on the campaign volume. This file is written from the scorer's output,
`benchmarks/planner_exit/scored.json`; no number here was computed any other way.

## Verdict

**The planner does not pass P0.** Regret fails, planning cost fails, and calibration is inconclusive.

| component | verdict | measured | bar to pass | bar to fail |
|---|---|---|---|---|
| R, regret | **FAIL** | no regret in 29 of 42 runs (69%); largest loss to the best reachable configuration 0.176 | at least 80% of runs, and no byte-budget loss above 0.05 | under 60%, or any loss above 0.10 |
| K, planning cost | **FAIL** | planning cost above 25% of the grid's on 3 arms; at or below 10% on 0 | at most 10% on at least 5 of 6 arms | above 25% on at least 3 arms |
| C, calibration | **INCONCLUSIVE** | 5 same-scale violations in 40 non-abstaining runs | at most 4 | more than 8 |

R fails on its second clause: three byte-budget runs lose to the best reachable configuration by more than 0.10
(the table below). Its first clause is in the inconclusive band (69%, between 60% and 80%).

## Regret, run by run

`ok` = no regret. For byte-budget runs (B1 to B4) the figure is the loss in mean rr5 to the best reachable
configuration within the budget. For floor runs (F90 to F99), `floor missed` means the chosen configuration's
grid mean is below the floor.

| arm | no regret | B1 | B2 | B3 | B4 | F90 | F95 | F99 |
|---|---|---|---|---|---|---|---|---|
| glove-100-angular | 3 of 7 | abstained, ok | loses 0.040 | loses 0.122 | ok | floor missed | floor missed | ok |
| nytimes-256-angular | 6 of 7 | ok | ok | ok | ok | ok | ok | chose; no configuration clears the floor |
| deep-image-96-angular | 1 of 7 | abstained, ok | loses 0.176 | loses 0.148 | loses 0.035 | floor missed | floor missed | floor missed |
| wiki1024-10m | 6 of 7 | ok | ok | ok | ok | ok | ok | floor missed |
| dbpedia-ada002-1m | 6 of 7 | ok | ok | ok | ok | ok | ok | floor missed |
| dbpedia-3large-1536-1m | 7 of 7 | ok | ok | ok | ok | ok | ok | ok |

What the planner chose, and what the grid says was best (reachable configurations only):

| arm | run | planner chose | cheapest that clears the floor |
|---|---|---|---|
| glove-100-angular | F90 | opq-m25 | tq-d100-b2 |
| glove-100-angular | F95 | pq-m25 | tq-d100-b3 |
| nytimes-256-angular | F99 | tq-d256-b3 | none: an abstention was the correct answer |
| deep-image-96-angular | F90 | opq-m24 | tq-d96-b3 |
| deep-image-96-angular | F95 | opq-m24 | tq-d96-b3 |
| deep-image-96-angular | F99 | opq-m32 | tq-d96-b4 |
| wiki1024-10m | F99 | tq-d256-b3 | opq-m128 |
| dbpedia-ada002-1m | F99 | opq-m96 | tq-d384-b3 |

## Planning cost

Planner CPU core-seconds summed over the arm's seven runs, divided by the grid's core-seconds for the reachable
configurations on that arm.

| arm | planner core-seconds | ratio to the grid |
|---|---|---|
| glove-100-angular | 10,529 | not computed by the scorer (null) |
| nytimes-256-angular | 24,568 | not computed by the scorer (null) |
| deep-image-96-angular | 15,302 | 0.82 |
| wiki1024-10m | 157,733 | 0.20 |
| dbpedia-ada002-1m | 222,873 | 1.03 |
| dbpedia-3large-1536-1m | 233,882 | 1.09 |

The scorer returned no ratio for glove-100 and nytimes-256 because its grid cost for those arms summed to zero
(`score.grid_cost` adds `usage.mean_cpu_cores x usage.wall_s` over the arm's reachable cells): their grid cells
carry no CPU usage record. They probably ran before CPU metering was added to `cell.py` on 2026-09-15; that was
not checked.
On the four arms with a ratio, none is at or below 10%, so K could not have passed whatever those two are.

## Calibration

Same scale (scored): the chosen configuration's fresh-sample mean fell below its stated lower bound in
5 of 40 runs; the registered cap is 4. The violating runs: glove-100-angular F95, dbpedia-3large-1536-1m B1, dbpedia-3large-1536-1m B2, dbpedia-3large-1536-1m B3, dbpedia-3large-1536-1m B4.

Full scale (reported, not scored): the grid mean was below the stated lower bound in 36 of 40 runs. The
planner declares no scaling law from its 100,000-row sample to the full corpus, so this measures an
extrapolation it does not claim. Section 6 of the prereg names the consequence: a declared scaling law is
needed (P1).

## Consequences, as registered (section 6)

- **K fails:** P0 fails its exit test (`DESIGN_planner.md` section 6). Successive halving and priors do not keep
  planning cheap, and the search design changes before any claim.
- **R fails:** the caveat "not a validated one" stays. The failing runs are to be diagnosed by the stage at which
  the best configuration left the search (prior, halving, frontier, verification). The diagnosis is below.
- **C inconclusive:** no consequence is registered for this outcome. One violation above the cap.
- **Full-scale calibration poor:** reported as the need for a declared scaling law, not as a P0 failure.

## Diagnosis of the failing runs (added 2026-12-03)

Produced by `python benchmarks/planner_exit/diagnose.py` from the committed records and `scored.json`. For each
of the 13 runs with regret it finds the configuration the grid says was right, and reports where that
configuration left the planner's search and the planner's own evidence about it. "n=500" is the number of
planning queries.

| arm | run | outcome | planner chose (its evidence) | should have chosen | where it left the search | the planner's evidence on it |
|---|---|---|---|---|---|---|
| dbpedia-ada002-1m | F99 | floor missed | opq-m96 (mean 0.9972, bound 0.9960, n=500; 96.0 B) | tq-d384-b3 | verification | mean 0.9970, bound 0.9958, n=500; 148.0 B |
| deep-image-96-angular | B2 | loses 0.176 | opq-m24 (mean 0.9834, bound 0.9802, n=500; 24.0 B) | tq-d96-b2 | halving round 1 (n=17500) | mean 0.9742, bound 0.9701, n=500; 28.0 B |
| deep-image-96-angular | B3 | loses 0.148 | opq-m32 (mean 0.9982, bound 0.9972, n=500; 32.0 B) | tq-d96-b3 | frontier | mean 0.9816, bound 0.9777, n=500; 40.0 B |
| deep-image-96-angular | B4 | loses 0.035 | opq-m48 (mean 1.0000, bound 1.0000, n=500; 48.0 B) | tq-d96-b4 | frontier | mean 0.9992, bound 0.9982, n=500; 52.0 B |
| deep-image-96-angular | F90 | floor missed | opq-m24 (mean 0.9834, bound 0.9802, n=500; 24.0 B) | tq-d96-b3 | frontier | mean 0.9816, bound 0.9777, n=500; 40.0 B |
| deep-image-96-angular | F95 | floor missed | opq-m24 (mean 0.9834, bound 0.9802, n=500; 24.0 B) | tq-d96-b3 | frontier | mean 0.9816, bound 0.9777, n=500; 40.0 B |
| deep-image-96-angular | F99 | floor missed | opq-m32 (mean 0.9982, bound 0.9972, n=500; 32.0 B) | tq-d96-b4 | frontier | mean 0.9992, bound 0.9982, n=500; 52.0 B |
| glove-100-angular | B2 | loses 0.040 | opq-m25 (mean 0.9540, bound 0.9486, n=500; 25.0 B) | tq-d100-b2 | halving round 2 (n=35000) | mean 0.9218, bound 0.9140, n=500; 29.0 B |
| glove-100-angular | B3 | loses 0.122 | opq-m25 (mean 0.9540, bound 0.9489, n=500; 25.0 B) | tq-d100-b3 | verification | mean 0.9916, bound 0.9892, n=500; 43.0 B |
| glove-100-angular | F90 | floor missed | opq-m25 (mean 0.9540, bound 0.9489, n=500; 25.0 B) | tq-d100-b2 | frontier | mean 0.8996, bound 0.8910, n=500; 29.0 B |
| glove-100-angular | F95 | floor missed | pq-m25 (mean 0.9566, bound 0.9515, n=500; 25.0 B) | tq-d100-b3 | verification | mean 0.9916, bound 0.9892, n=500; 43.0 B |
| nytimes-256-angular | F99 | should have abstained | tq-d256-b3 (mean 0.9956, bound 0.9938, n=500; 100.0 B) | none (abstain) | n/a |  |
| wiki1024-10m | F99 | floor missed | tq-d256-b3 (mean 0.9936, bound 0.9916, n=500; 100.0 B) | opq-m128 | verification | mean 1.0000, bound 1.0000, n=500; 128.0 B |

Stage at which the right configuration left the search, over the failing runs: frontier: 6, verification: 4, halving: 2, n/a: 1.

**Reading.**

- **No right configuration was lost to the prior**, and none was missing from the candidates. The search ran as
  designed in every failing run.
- **In 11 of the 13 runs the planner's own evidence favoured its choice.** On its 100,000-row sample the chosen
  configuration scored higher than the right one, or cleared the floor at fewer bytes. Six right configurations
  were dropped at the frontier as "dominated on both stored bytes and consumer quality", two in a halving round
  for scoring below the round's best interval, and three cleared the floor on held-out data but were not the
  cheapest to do so.
- **The sample's ranking does not hold at full scale.** deep-image-96, budget B2: the planner measured OPQ m=24
  at 0.983 and TurboQuant 2-bit at 0.974 (in its first halving round, 17,500 rows). On the 10-million-row corpus
  the campaign measured TurboQuant 2-bit at 0.863 (`RESULTS_rabitq_public.md`), and the scorer puts OPQ m=24
  0.176 below it, so about 0.688. OPQ lost about 0.30 from sample to corpus; TurboQuant at 3 bits moved from
  0.982 on the sample to 0.982 on the corpus. The same pattern holds on glove-100: TurboQuant 3-bit is 0.992 on
  the sample and 0.988 on the corpus, while the chosen OPQ m=25, 0.954 on the sample, is 0.122 below it on the
  corpus.
- **nytimes-256 F99** is the same failure seen from the other side. On the sample TurboQuant 3-bit cleared 0.99
  (bound 0.994). On the corpus it scores 0.982 and no reachable configuration clears 0.99, so the correct answer
  was to abstain.
- **glove-100 B3 is a byte-accounting mismatch, not a search failure, and the planner's count was the right
  one** (corrected 2026-12-03). The planner excluded TurboQuant 3-bit because it measured 43.0 stored bytes
  against the 42-byte budget. That is what the codec stores: the 3-bit code stream pads to whole 8-value groups,
  so 100 dimensions take 39 bytes, not the 38 that `ceil(3 x 100 / 8)` gives, plus 4 for the norm. The campaign's
  cells, and the registered budget, used the formula `ceil(d b / 8) + 4` = 42. So the grid's "best within
  budget" for this run is a configuration that does not fit the budget when its bytes are measured. Every other
  grid dimension is a multiple of 8, where the formula and the stored size agree. The declared size now equals
  the stored size (`tq_bytes_per_vector`, with tests). The registered harness and this run's verdict are not
  changed: R fails without it (deep-image-96 B2 and B3 each lose by more than 0.10).

**What this means for the registered consequences.** R failed because the planner ranks candidates on a
100,000-row sample and that ranking changes with corpus size, most for PQ and OPQ on the two low-dimensional
arms. This is the same gap the full-scale calibration reading shows (36 of 40), and section 6 names its remedy:
a declared scaling law (P1). On this evidence, changing the halving schedule or the priors alone would not have changed these choices: the
sample itself ranks them this way.
One defect was independent of scale: the declared byte formula for TurboQuant under-counted by one byte at 100
dimensions and 3 bits. It is fixed (see glove-100 B3 above).

Limits of this diagnosis: the corpus-scale figures for OPQ are derived (the campaign's TurboQuant mean minus the
scorer's regret), not read directly; and whether a larger planning sample would restore the right ranking was
not tested.

## What the table shows, without diagnosis

- On the two 1536-dimensional and the 1024-dimensional arms the planner's choices were right in 19 of 21 runs.
- The regret is concentrated on the two low-dimensional arms, deep-image-96 (1 of 7) and glove-100 (3 of 7).
  There the planner chose PQ or OPQ configurations in every non-abstaining run, while the grid's cheapest
  configuration clearing the floor was a TurboQuant one in five of the six floor runs.
- nytimes-256 F99: no reachable configuration clears 0.99 on the grid. The planner chose one where the
  registered correct answer was to abstain.

## Deviations and operations

- The scorer lists 5 grid configurations with missing seeds: wiki1024-10m-rabitqlib_ivf-b5-n16384 (seeds 0); wiki1024-10m-pq-m128 (seeds 0, 2); wiki1024-10m-rabitqlib_ivf-b4-n16384 (seeds 0); dbpedia-3large-1536-1m-pca_rabitq_ivf-d768-b3-n4096 (seeds 0); dbpedia-3large-1536-1m-pca_rabitq_ivf-d384-b1-n4096 (seeds 0). Only
  one is a reachable method (wiki1024-10m pq-m128).
- All 42 runs used run code `b52c189`. No run was repeated because of its result. Reruns were for operational
  failures only: a node loss (2026-09-25), out-of-memory kills of the large-arm floor runs at 4 to 7 GiB
  (2026-11-14 to 16), and one utilization-guard stop (2026-12-02).
- The large-arm floor runs were resized after an Atlas diagnostic measured a 10.0 GiB peak; its record was
  deleted unread. The three wiki1024 floor runs read their corpus rows from a row pack that is verified to be
  byte-identical to what the registered loader reads (`benchmarks/planner_exit/rowpack.py`).
- The records were committed (`cfed727`) before the scorer read any grid result, as section 5.3 requires.
- Record CPU seconds time the planning call only, on NRP pods at 2 CPU.

## Larger planning samples (exploratory, added 2026-12-03)

Not preregistered and not part of the exit test. `benchmarks/planner_exit/scale_curve.py` (commit d85b766) scores
named configurations with the planner's own evaluation (`run.fresh_estimate`: 500 planning queries, top 10 with
5x exact rerank, against the exact top 10 within the sample) on nested random samples of growing size. Run on
NRP, one Job per arm. Figures are means over the 500 queries.

| arm | configuration | 30,000 rows | 100,000 rows | about 300,000 rows | campaign, full corpus |
|---|---|---|---|---|---|
| deep-image-96 (10 M) | OPQ m=24 (chosen in B2) | 0.983 | 0.953 | 0.910 | about 0.688 |
| | TurboQuant 2-bit (right for B2) | 0.961 | 0.907 | 0.850 | 0.863 |
| | OPQ m=32 (chosen in B3) | 0.998 | 0.987 | 0.970 | |
| | TurboQuant 3-bit (right for B3) | 0.995 | 0.978 | 0.947 | 0.982 |
| glove-100 (1.18 M) | OPQ m=25 (chosen in B2, B3) | 0.946 | 0.921 | 0.897 | |
| | PQ m=25 | 0.948 | 0.921 | 0.893 | |
| | TurboQuant 2-bit (right for B2) | 0.923 | 0.888 | 0.870 | |
| | TurboQuant 3-bit (right for B3) | 0.988 | 0.978 | 0.970 | 0.988 |
| nytimes-256 (290 k) | TurboQuant 3-bit (chosen in F99) | 0.995 | 0.992 | 0.983 (289,000: the corpus) | 0.982 |
| | OPQ m=64 | 0.981 | 0.974 | 0.969 | |
| | TurboQuant 4-bit | 0.998 | 0.994 | 0.988 | |

The third size is 300,000 rows on deep-image-96 and glove-100. The campaign column repeats the figures quoted in
the diagnosis above.

What this shows.

- **A larger sample did not restore the grid's ranking, up to 300,000 rows.** On deep-image-96 the planner's
  figure puts OPQ m=24 ahead of TurboQuant 2-bit at every size, and the lead grows: 0.022, 0.046, 0.060. On
  glove-100 OPQ m=25 leads TurboQuant 2-bit by 0.023, 0.033 and 0.027. The campaign has TurboQuant ahead on both.
- **On nytimes-256 the sample explains the failure.** At the whole corpus the planner's figure for TurboQuant
  3-bit is 0.983, the campaign's 0.982, and the 0.99 floor is missed. At 100,000 rows it read 0.992. A sample
  the size of the corpus would have abstained.
- **The planner's figure for TurboQuant falls below the campaign's full-corpus figure well before the full
  corpus.** deep-image-96 at 300,000 rows: 0.850 against 0.863 at 10 million (2-bit), 0.947 against 0.982
  (3-bit). glove-100 at 300,000 rows: 0.970 against 0.988 at 1.18 million. Recall at a fixed code is expected to
  fall as the corpus grows, so a sample-size effect alone does not produce this. The two pipelines are not
  measuring TurboQuant the same way on these two arms. The cause is not established here. On nytimes-256 the two
  agree.

So the diagnosis's sentence "the sample's ranking does not hold at full scale" needs a second reading for the
low-dimensional arms: part of the difference is between the planner's evaluation of a TurboQuant configuration
and the campaign's, and that has to be found before any scaling law is fitted.

Limits of this run. Sizes above 300,000 were not reached: the evaluation holds about 10 KB per sample row, and
the Jobs for 1 million rows (glove-100, deep-image-96) ran out of memory at 4 and 12 GiB. A chunked evaluator is
needed to go further. One seed, one random order (20261203).
