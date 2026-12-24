# Issue #365: the shipped `TurboQuantCache` against fp16, end to end

Registered before any graded run. The parameters and bars are in
[`config.json`](config.json); this file says what they mean and what each outcome
changes.

## Question

The README says `robust()` "stayed near-fp16 across every architecture tested", and
`TurboQuantCache` uses the same key codebook. The LongBench numbers behind that sentence
come from a different configuration (`benchmarks/RESULTS_rope_offsets.md`): 4-bit keys in
32-token groups, 4 fp16 sink tokens, a 128-token hot window, uniform 4-bit values, and
the prefill quantized once. Does the configuration that ships keep LongBench task scores
near fp16?

## Design

- **Task.** LongBench qasper, all 200 questions, scored with LongBench's `qa_f1_score`.
  This is the task where symmetric NF4 collapses on Qwen2.5-7B (4.69 against 43.77).
- **Models.** Qwen2.5-7B-Instruct (GQA with 7 query heads per KV head; the model where
  the collapse lives) and Llama-3.1-8B-Instruct (the `unsloth` copy cached on Atlas).
  Both are truncated to 31,500 tokens, which is the published Qwen setting.
- **Harness.** `benchmarks/tq_zp_lb_shard.py`, unchanged, for every arm. Prompts,
  truncation, chat template, greedy decoding with 128 new tokens, forced
  memory-efficient attention and GQA expansion are the same in all arms.
  `run.py` only selects the cache.
- **Arms.**
  - `fp16` is the plain `DynamicCache`.
  - `recipe` is the published configuration.
  - `shipped` is `TurboQuantCache(config=model.config)` with every default:
    - a 512-token hot window and 256-token spill blocks;
    - asym-NF4 keys with per-block statistics and 2% fp16 outliers;
    - PolarQuant 4-bit values.

  On qasper, generation never pushes the hot window past a spill, so generated tokens
  stay in fp16 here, as they do in `recipe`.
- **One accommodation.** The shipped cache decodes every spilled block on the host at
  every step. `run.py` keeps each block's decoded tensors after their first decode.
  Decoding is a pure function of the stored block, so attention sees the same numbers.
  Check MC1 verifies this before the graded run.

## Checks (all must pass, or the run is invalid)

- **MC1** (amended on 2026-12-22, before any graded run; see [Amendments](#amendments)).
  Before the graded runs, on each model, the memo must hand attention exactly what the
  shipped cache hands it. In one run with the memo on, on 3 questions that spill, at
  every call of the prefill and of 8 greedy steps, the keys and values it returns must be
  bit-for-bit equal to those the shipped `_full` returns for the same cache. The logits
  differences between a run with the memo off and one with it on, and between two runs
  with it on, are reported and not gated.
- **MC2.** The `recipe` arm on Qwen2.5-7B reproduces the July run of the same harness
  (`~/item4c/out_zp_nf4a`, 42.35). The paired difference must be within 2 standard errors
  of 0, or exactly 0 if every prediction is identical.
- **MC3.** Every arm scores all 200 questions.
- **MC4.** Every shipped-arm question long enough to spill (768 tokens or more in total)
  did spill.

## Bars

For each model, `d` is the per-question F1 difference and SE is `sd(d)/sqrt(200)`.

- **B1.** `mean(F1_shipped - F1_fp16) >= -2 SE`. The shipped cache is not detectably worse
  than fp16.
- **B2.** `mean(F1_shipped - F1_recipe) >= -2 SE`. The shipped cache is not detectably worse
  than the published configuration.

Reported, not gated:
- `recipe - fp16` with its SE.
- **E1**, an equivalence reading. Is the 95% paired-bootstrap interval of
  `shipped - fp16` above -1.86 F1? That is the published recipe's own gap to fp16
  (43.77 - 41.91), fixed before this run. The answer is *inside*, *outside* or *not
  determined*.
- The shipped cache's stored bytes over fp16 bytes, and seconds per question. Seconds
  per question includes the memo, so it is not a speed figure for the shipped cache.

## What 200 questions can and cannot show

B1 and B2 are the ordinary two-standard-error bar. A true loss `L` is caught with
probability about `Phi(L/SE - 2)`, which is 80% at `L = 2.8 SE`. Paired F1 differences on
qasper have an SE of roughly 1 to 1.5 points, so losses of about 3 to 4 F1 points
(7-9% of fp16's score) would show. Smaller losses would not. Passing B1 therefore means
"no loss larger than that", not "equal to fp16". E1 is stated so the equivalence question
gets its own answer, and with 200 questions it may well be *not determined*.

## What each outcome changes

- **B1 and B2 pass on both models.** The README's KV sentence is rewritten to give this
  measurement and its resolution, in place of the "not yet measured" note.
- **B1 fails on a model.** The README says by how much the shipped cache lost on that
  model. Shipping the measured configuration (groups, sinks) becomes a new, separately
  registered change; it is not tuned here.
- **B2 fails while B1 passes.** Both readings are reported. The README notes that the
  shipped configuration scores below the published one.

Nothing is tuned on graded outputs. Development runs, which check the harness, its speed
and MC1, use Qwen2.5-1.5B-Instruct and are not part of the result.

## Amendments

**2026-12-22, MC1, before any graded run.** As first registered, MC1 read: "with and
without the memo, the logits of the prefill and of 8 greedy steps must be bit-for-bit
equal on 3 questions that spill". On Qwen2.5-7B-Instruct it held on questions 0 and 1
and failed on question 2. The graded runner stopped there, as registered, so no graded
output exists. Three diagnostic runs on question 2 found the following. None of them is
part of the result.

- Within one run, the keys and values the memo returned were bit-for-bit equal to those
  of the shipped `_full` at all 252 calls (28 layers, 9 steps).
- With the memo off, every stored block decoded to the same bits at every step. Twenty
  repeated decodes of one block were identical.
- Three runs with the memo on differed from each other by up to 0.14 in a logit, with
  the same 9 tokens. This also held when the host waited for the GPU after every call
  to the cache.
- Runs with the memo off were bit-for-bit reproducible every time. A plausible reason,
  not shown, is that decoding on the host at every step serializes the GPU work.

The logits check therefore measured whether the GPU repeats itself at full speed, not
whether the memo changes what attention sees. MC1 now checks that directly. Every arm
runs at full GPU speed, so the same run-to-run variation is part of each arm's
per-question scores and of their standard errors. The bars, the arms and the other
checks are unchanged.

**2026-12-24, a note after the graded run, not an amendment.** The last two sentences of
the amendment above were wrong: not every arm carries the same run-to-run variation. Run
again after grading, the fp16 arm gave the same prediction on 199 of 200 questions on
Qwen and 200 of 200 on Llama, while the shipped arm on Qwen gave the same prediction on
167 of 200. A check of attention on MC1's 3 questions found no overflow and did not
reproduce the variation. The figures are in RESULTS.md, "Run-to-run variation". The
amendment's text above is left as it was written; nothing registered changes.
