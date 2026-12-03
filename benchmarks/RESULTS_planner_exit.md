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

The scorer returned no ratio for glove-100 and nytimes-256. The reason was not investigated for this report.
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
  the best configuration left the search (prior, halving, frontier, verification). That diagnosis is not done
  here.
- **C inconclusive:** no consequence is registered for this outcome. One violation above the cap.
- **Full-scale calibration poor:** reported as the need for a declared scaling law, not as a P0 failure.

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
