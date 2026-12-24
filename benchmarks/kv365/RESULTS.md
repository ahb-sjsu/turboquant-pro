# Issue #365 result: the shipped `TurboQuantCache` against fp16 on LongBench qasper

The plan, the bars and the checks were registered before the run in
[`REGISTRATION.md`](REGISTRATION.md) and [`config.json`](config.json). This page reports
what the run gave. Numbers come from [`scored.json`](scored.json), which
[`score.py`](score.py) wrote from the per-question outputs in [`results/`](results/).

## Outcome

The run is valid (MC1 to MC4 pass) and both registered bars pass on both models. On
200 qasper questions the shipped cache is not detectably worse than fp16 or than the
published configuration. A loss smaller than about 2.5 to 3 F1 points would usually
not have shown (see [Resolution](#resolution)), and on Qwen2.5-7B the shipped cache's
score is 1.39 points below fp16, which is inside that range.

## Scores

LongBench qasper, 200 questions, `qa_f1_score`, mean F1 times 100.

| Model | fp16 | recipe | shipped |
|---|---|---|---|
| Qwen2.5-7B-Instruct | 43.82 | 43.40 | 42.42 |
| Llama-3.1-8B-Instruct | 45.49 | 45.29 | 46.29 |

`fp16` is the plain `DynamicCache`. `recipe` is the published LongBench configuration
(4-bit asym-NF4 keys in 32-token groups, 4 sink tokens, 128-token hot window, uniform
4-bit values). `shipped` is `TurboQuantCache(config=model.config)` with every default.

## Bars

`diff` is the mean per-question F1 difference, SE is `sd(diff)/sqrt(200)`, and a bar
passes when `diff >= -2 SE`. The interval is the 95% paired bootstrap (10,000 resamples,
seed 365).

| Model | Bar | diff | SE | floor (-2 SE) | 95% interval | Result |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | B1 shipped - fp16 | -1.39 | 0.91 | -1.82 | -3.15 to 0.42 | pass |
| Qwen2.5-7B | B2 shipped - recipe | -0.97 | 0.94 | -1.89 | -2.81 to 0.88 | pass |
| Llama-3.1-8B | B1 shipped - fp16 | +0.80 | 1.05 | -2.10 | -1.11 to 3.06 | pass |
| Llama-3.1-8B | B2 shipped - recipe | +1.00 | 1.04 | -2.07 | -0.93 to 3.21 | pass |

On Qwen2.5-7B, B1 passes with 0.43 points of margin (1.53 SE below zero against a bar
at 2 SE). That is a pass as registered. It is not evidence that the shipped cache
equals fp16 on this model.

## Reported, not gated

| Model | recipe - fp16 | SE | E1: is shipped - fp16 above -1.86 F1? |
|---|---|---|---|
| Qwen2.5-7B | -0.42 | 1.01 | not determined (interval -3.15 to 0.42 crosses -1.86) |
| Llama-3.1-8B | -0.20 | 0.88 | inside (interval -1.11 to 3.06) |

| Model | stored bytes over fp16 bytes | share of tokens in the cold store | seconds per question, shipped |
|---|---|---|---|
| Qwen2.5-7B | 0.372 | 0.882 | 27.7 |
| Llama-3.1-8B | 0.375 | 0.878 | 61.9 |

The stored-bytes ratio counts the 512-token fp16 hot window. On these prompts (about
3,000 to 4,500 tokens) the hot window is roughly 12% of the tokens, so the ratio would
be lower on longer prompts and higher on shorter ones.

Seconds per question is not a speed figure for the shipped cache. The run keeps each
spilled block's decoded tensors after their first decode, which the shipped cache does
not do, so the shipped cache is slower than this. Even with that help the shipped arm
took 5,562 s on Qwen and 12,411 s on Llama for 200 questions, against 427 s and 585 s
for fp16 on the same GPU. This run was registered to measure task scores. It did not
measure where that time goes.

## Checks

- **MC1 passes on both models.** On 3 questions that spill, the keys and values the
  memo returned were bit-for-bit equal to those of the shipped `_full` at every call
  (252 of 252 per question on Qwen, 288 of 288 on Llama). The logit differences are
  reported and not gated, as amended before the run. On Llama they were 0. On Qwen, two
  runs with the memo on differed from each other by up to 4.06 in a logit, and on one
  question the 9 greedy tokens differed between runs. Runs with the memo on differ
  from each other as much as from the run with it off. Its size here is larger than the
  0.14 seen in the diagnostic runs. The amendment read this as the GPU not repeating
  itself at full speed, true of every arm. Checks after the run show that reading was
  wrong (corrected 2026-12-24; see "Run-to-run variation" below): the fp16 arm repeats
  itself, so the variation belongs to the shipped path, and its cause is not established.
  Logs:
  [`results/mc1_qwen2.5-7b-instruct.log`](results/mc1_qwen2.5-7b-instruct.log),
  [`results/mc1_llama3.1-8b-instruct.log`](results/mc1_llama3.1-8b-instruct.log).
- **MC2 passes.** The `recipe` arm on Qwen2.5-7B scored 43.40 against 42.35 in the July
  run of the same harness. The paired difference is 1.04 with SE 0.69 (1.51 SE), within
  the registered 2 SE. Twelve of 200 predictions changed. The July predictions are in
  [`results/reference_july_recipe/`](results/reference_july_recipe/).
- **MC3 passes.** Every arm scored all 200 questions on both models.
- **MC4 passes.** All 200 questions were long enough to spill on both models, and all
  200 spilled.

## Resolution

A true loss `L` is caught by B1 with probability about `Phi(L/SE - 2)`, which is 80% at
`L = 2.8 SE`. With the SEs measured here (0.91 on Qwen, 1.05 on Llama), a loss of 2.5 F1
points on Qwen or 2.9 on Llama would have been caught four times in five. Smaller
losses would usually pass. The Qwen point estimate of -1.39 is such a value, and E1 on
Qwen reads *not determined*.

## What this does not cover

- One task (qasper), two models, greedy decoding with 128 new tokens.
- Generated tokens stayed in fp16 in every arm, because 128 new tokens never fill the
  512-token hot window. Quantizing generated tokens, which the shipped cache does on
  longer generations, was not measured.
- Run-to-run variation is part of the shipped arm's scores, not of every arm's
  (corrected 2026-12-24; see below). The `recipe` arm was not run again. MC2's 1.04
  points between its July and December runs may include changes in the software between
  the two runs as well as run-to-run variation.
- Nothing was tuned on these outputs.

## Run-to-run variation (checked after the run, 2026-12-24)

None of this is part of the graded result, and none of it changes a bar, a check or an
arm. It corrects the reading of MC1 above and in the amendment.

- **fp16 repeats itself.** Run again on the same GPU, the fp16 arm gave the same
  prediction on 199 of 200 questions on Qwen and on 200 of 200 on Llama, with the same
  F1 (43.82 and 45.49).
- **The shipped arm does not.** Run again exactly as graded (commit `bad8238`, the same
  settings and GPU), the shipped arm on Qwen gave the same prediction on 167 of 200
  questions. Twenty-seven questions changed score, and F1 moved from 42.42 to 42.64
  (+0.22, SE 0.86). Against the graded fp16 arm the re-run reads -1.18 (SE 1.04, floor
  -2.08), where the graded run read -1.39 (SE 0.91, floor -1.82). B1 passes on both.
  One condition differed: the re-run shared the host's CPUs with another job and took
  13,295 s against the graded 5,562 s. Llama's shipped arm was not run again.
- **No overflow in attention.** On MC1's 3 questions (prefill and 8 greedy steps), with
  the memo on twice and off once, no attention logit came near the largest fp16 value
  (at most 4,891 against 65,504), no input or output was non-finite, and the memo's
  blocks equalled a fresh decode. In this check all three runs were bit-for-bit equal,
  including on the question where MC1's runs differed. The check copies every attention
  call's inputs and output to the host, which may itself serialize the GPU work, so it
  rules out overflow but did not reproduce the variation.

So the shipped arm's per-question scores carry a run-to-run variation that the fp16 arm's
do not, and its cause is not established. B1 compares the two arms with a paired
standard error, which includes that variation.

## What changes

As registered for this outcome, the README's KV paragraph and the `TurboQuantCache`
module docstring now give this measurement and its resolution in place of the
"not yet measured" note.

## Reproduce

The graded run was `~/tqp365-grade.sh` on Atlas at commit `bad8238`, on one Quadro
GV100 (32 GB). Its log is [`results/grade.log`](results/grade.log). To score again from
the stored outputs (needs LongBench's `metrics.py` on `LBROOT`):

```bash
python benchmarks/kv365/score.py benchmarks/kv365/results \
    benchmarks/kv365/results/reference_july_recipe/qasper.0.jsonl
```
