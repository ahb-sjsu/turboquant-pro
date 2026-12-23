# `tqp` — the turboquant-pro CLI

`tqp` surfaces the library's instruments behind one command. It ships with the
package (console script) and adds no dependencies — the interactive subcommands
are pure stdlib + numpy; `tqp trace` additionally needs `[torch]` + transformers.

> **Status:** Phases 1–4 of [`docs/turboquant_pro_next_level_roadmap.md`](turboquant_pro_next_level_roadmap.md).
> The full pipeline `trace → plan → compress → certify → replay → monitor` is
> live: `version`, `plugin list`/`conformance`, `trace`, `probe`, `plan`,
> `certify`, `verify`, `replay`, `monitor`, `index`, and (1.9.1) `query`,
> `anatomy`, `hubdiff`, and `geometry profile` / `fuzz retrieval` / `fuzz replay`
> ([`FUZZ.md`](FUZZ.md)). No stubs remain.
>
> **Coherence rule.** Every command's acceptance signal is **rank fidelity /
> the (A2) consumer metric / a distribution-free certificate** — never
> reconstruction cosine on its own. Cosine appears only as a *labelled secondary
> diagnostic*, and where it is the base signal (`monitor`) it is guarded by the
> (A2) tangential-fraction / radial-drift statistics, because cosine can read
> ~0.97 while the ranking the consumer actually uses collapses
> ([`docs/KV_KEYS_FINDING.md`](KV_KEYS_FINDING.md)).

## Install

> `tqp` ships in **1.8.0**; the current PyPI release is **1.9.1** — the 1.9 line
> adds larger-than-RAM sharded / memory-mapped search, index format v3, the
> SQL-ish `tqp query`, and the hub-anatomy / anti-hub instruments
> (`tqp anatomy` / `tqp hubdiff`; primer:
> [`HUBNESS_PRIMER.md`](HUBNESS_PRIMER.md)). `pip install turboquant-pro`
> gives you the console script. Add `[torch]` for `tqp trace`.

```bash
pip install turboquant-pro          # gives you `tqp` (1.8.0+)
pip install 'turboquant-pro[torch]' transformers   # additionally enables `tqp trace`
```

## Commands

### `tqp version`
Prints the installed version.

### `tqp plugin list [--target T] [-v]`
Lists registered quantizer plugins (in-tree **and** entry-point plugins), with
tier and targets. `--target` filters (`weight` / `kv_key` / `kv_value` /
`embedding`); `-v` shows descriptions.

```
NAME         TIER    TARGETS
per_channel  beta    kv_key
polar        stable  kv_value
```

### `tqp plugin conformance [names...] [--target T] [--heads H --seq S --dim D | --shape a,b,...]`
Runs the container-contract conformance kit (`run_conformance`) on the given
plugins (default: all registered), reporting `pass` / `skip` / `FAIL` per check.
The default sample is a canonical KV block `(1, H, S, D)` with a per-head DC
offset — matched to the in-tree KV plugins — and the quantizer is built with
`head_dim=D, n_heads=H` to match it. Use `--shape` for non-KV plugins. Exit code
is non-zero if any plugin fails.

```bash
tqp plugin conformance                 # all plugins, default KV block
tqp plugin conformance per_channel     # one plugin
tqp plugin conformance --shape 512,128 # custom sample shape
```

### `tqp trace <hf-model> [--target weight|kv_activation] [--prefer auto|structural|fx] [-v] [--trust-remote-code]`
Traces a Hugging Face model's operator regimes and maps each tensor to its (A2)
quantization discipline. The architecture is built on the **meta device** (real
module structure and names, zero materialized weights), so tracing even a 7B
model costs no download or RAM. Prints regime and discipline-family
distributions; `-v` adds the per-tensor table.

```bash
tqp trace meta-llama/Llama-3.2-1B --target kv_activation
```
```
# meta-llama/Llama-3.2-1B  (target=kv_activation, prefer=auto, fx-traced=..., tensors=...)
regime distribution:
  linear_residual  ...
  softmax_score    ...
(A2) discipline family distribution:
  per_channel      ...
  symmetric        ...
```

### `tqp probe [--npy PATH | --demo {isotropic,dc_offset}] [--consumer cosine|l2|attention_logits] [--bits N] [--queries PATH] [--seed N] [--json]`
The **(A2) consumer-metric probe** (`a2_probe.probe_quotient`): given a sample
batch of the vectors you intend to quantize, it applies the polar (per-vector
norm + direction) and per-channel (affine) family proxies at a matched bit
budget and reports which one preserves the *declared consumer's* ranking
(Spearman agreement of cosine / L2 / attention-logit scores). This is the check
that catches the v1.2.0 KV-keys class at calibration time, where reconstruction
cosine looks fine but attention-logit ranking collapses. Input is a `.npy`
array `(n, d)` (arrays with more axes are flattened to `(-1, d)` — rows are
last-axis vectors, the KV convention). `--demo` substitutes a **labeled
synthetic** batch for a quick look. Exit 0 on success; 2 on a usage/data error.

```bash
tqp probe --npy keys.npy --consumer attention_logits   # attention keys
tqp probe --demo dc_offset --consumer attention_logits --json
```
```
consumer=attention_logits  bits=4
  spearman(polar)        = 0.9911
  spearman(per_channel)  = 0.9924
=> recommend: per_channel
```
It selects a family at calibration time — validate the shipped path end-to-end,
and pair with `tqp monitor` for radial drift in production.

### `tqp monitor --original PATH --reconstructed PATH [--floor F] [--window N] [--tangential-floor T] [--format json|prometheus|text]`
Feeds original/reconstructed `.npy` pairs through
`monitor.QualityMonitor.record_batch` and emits `metrics_dict()` — mean/min/p95
cosine, drift flags, the (A2) tangential fraction — as JSON, Prometheus
text-exposition, or a human table. **Exit code is a gate on `is_healthy`:** 0
when healthy, 1 when not, 2 on a load/shape error. Health requires **both** the
cosine floor (`--floor`) *and* (A2) noncollapse — a self-calibrating guard on
downward tangential drift, plus the optional hard level gate `--tangential-floor`
— so a stream sliding into the norm-dominated regime (where angular quantization
damages ranking while cosine still reads fine) is reported unhealthy, never
healthy-on-cosine-alone.

```bash
tqp monitor --original o.npy --reconstructed r.npy --format prometheus
```
```
# TYPE turboquant_quality_mean_cosine gauge
turboquant_quality_mean_cosine 0.9999
# TYPE turboquant_quality_is_healthy gauge
turboquant_quality_is_healthy 1
```

### `tqp certify --original PATH --reconstructed PATH [--metric cosine|l2] [--anchors N] [--seed N] [--min-tau T] [--task STR] [--task-kind KIND] [--environment] [--limitation STR ...] [--observer CONTRACT] [--validity] [--html FILE] [--out FILE] [--format json|text]`
Emits a **rank certificate** (`rank_certificate`) as a machine-readable
`certificate.json`. Given original and reconstructed embedding `.npy` matrices
(same row order), it samples anchor pairs, measures the robust distortion
`kappa`, the corpus concentration `mu_hat` and the `tail_fraction` (the share
of pairs of distances that the percentile band of `kappa` leaves out), and
reports the floors `Kendall tau >= 1 − 2·mu_hat − 2·tail_fraction` and
`Spearman rho >= 1 − 3·mu_hat − 3·tail_fraction`. These hold on the measured
anchor pairs with **no distributional assumptions**; sampling error is not
included, and a rank floor does not certify top-k recall. The unpenalized
values `1 − 2·mu_hat` and `1 − 3·mu_hat` are reported as `tau_floor_central`
and `spearman_floor_central`, as diagnostics. At the default 5% trimming the
penalty is about 0.195 in tau. The JSON carries provenance (schema +
version, tool version, UTC timestamp, per-input shape/dtype/sha256, params) so a
certificate is reproducible and auditable.

Optional, additive envelope (does not bump `schema_version`; see
[CERTIFICATE_SPEC.md](CERTIFICATE_SPEC.md)): `--task "recall@10 >= 0.995"` declares
the downstream consumer (`--task-kind`, default `retrieval`, records its kind),
`--environment` stamps the run's software/hardware/git state, `--limitation "…"`
(repeatable) records scope caveats, and `--html report.html` writes a readable
human report alongside the JSON.

**Exit code is a gate:** 0 when the certificate certifies a positive floor (or
`tau_floor >= --min-tau` when given), 1 when it is vacuous / below the floor
(uncertified at this setting: validate or rerank), 2 on a load/shape error. The JSON is still
written even when the gate fails.

```bash
tqp certify --original emb.npy --reconstructed emb_q.npy --out certificate.json
tqp certify --original emb.npy --reconstructed emb_q.npy --min-tau 0.8   # CI gate
```
```
metric=cosine  anchors=200  pairs=19900
  kappa (robust distortion) = 1.0205
  mu_hat (concentration)    = 0.0619
  Kendall  tau  floor       >= 0.6789
  Spearman rho  floor       >= 0.5183
  tail fraction (excluded)  = 0.0987
  band-level tau (diagnostic) = 0.8762
=> certifies Kendall tau >= 0.6789, Spearman rho >= 0.5183 (on the measured pairs; no distributional assumption; sampling error not included)
```
(The numbers are the repository's golden corpus, 64 anchors.) A vacuous
certificate (`tau_floor <= 0`) has one of two causes, which the message names:
distances concentrate, or the tail penalty alone removes the floor. Either way
it means "uncertified at this setting: validate or rerank". The floor is loose,
so vacuity does not show that retrieval fails or that reranking is required.

### `tqp verify CERTIFICATE.json [--original PATH --reconstructed PATH] [--observer CONTRACT] [--data PATH [--queries PATH]] [--atol A] [--rtol R] [--out FILE] [--format text|json]`
Checks a `certificate.json` **that someone else emitted** — the trust primitive
`certify` was missing. Two layers, and a third: with `--data` (a sample of the
current serving distribution, `--queries` for a retrieval consumer) the
certificate's `validity` section is checked and the report carries
`applicable` beside `verified`: VALID, STALE with a reason (consumer read
geometry changed, data outside calibration coverage, observer contract
changed, certified inputs changed) and an action (REPLAN or RECERTIFY), or
UNCHECKED. A STALE certificate is not false; it is no longer applicable, and
the exit code is 1. Design: [`DESIGN_certificate_expiry.md`](DESIGN_certificate_expiry.md).

- **Schema / self-consistency (always):** the schema and version are recognized,
  the required fields are present, `passed` is a boolean, and the recorded rank
  statistics are inside their valid ranges (`tau_floor`, `spearman_floor` in
  `[-1, 1]`; `kappa >= 0`; `n_pairs` a positive int). Runs offline, no data
  needed — catches a truncated or hand-edited certificate.
- **Independent recompute (when `--original`/`--reconstructed` are given):**
  re-hashes the two `.npy` inputs and compares to the recorded `sha256`, then
  **re-runs the certification with the certificate's own params** (metric,
  anchors, seed) and confirms the recomputed `kappa`/`mu_hat`/`tau_floor`/
  `spearman_floor` match the recorded values within `--atol`/`--rtol`. This is
  the reproduction check: same inputs + same params must reproduce the claim.

**Exit code is a gate:** 0 when verified, 1 when the schema is malformed *or* a
recompute mismatches (bad hash or drifted floor), 2 on a read error. `certify`
writes certificates; `verify` is how a third party trusts one.

```bash
tqp verify certificate.json                                   # schema/self-consistency only
tqp verify certificate.json --original emb.npy --reconstructed emb_q.npy   # full reproduction
```

### `tqp plan embeddings --embeddings PATH [--target STR] [--max-bytes-per-vector N] [--sample N] [--seed N] [--out FILE] [--format json|text]`
Task-aware embedding-compression planner. Runs `auto_compress` to sweep the
PCA/bit/rotation recipe space, then — for the recommended recipe — computes a
**rank-certificate preview** (`certificate_from_embeddings`): the acceptance
signal is the distribution-free Kendall/Spearman floor, *not* reconstruction
cosine (which is reported only as a labelled diagnostic). Emits `plan.json` with
the recommended recipe, the Pareto `alternatives` (each with bytes/vector), the
certificate preview, `risk_flags`, and a `tqp certify` reproduction command.
`--max-bytes-per-vector` constrains the recommendation to a byte budget.

> Scope: `auto_compress` ranks the frontier on the target metric — a **measured
> `recall@k`** when the target is a recall target (the default is
> `recall@10 >= 0.90`), else cosine/ratio for reconstruction-only checks. The
> plan's overall *acceptance* signal is the rank certificate; cosine is only a
> labelled diagnostic. A vacuous preview → exit 1 + "exact reranking required"
> (single-stage rank fidelity can't be certified on this corpus).

```bash
tqp plan embeddings --embeddings emb.npy --target 'recall@10 >= 0.90' --out plan.json
```

### `tqp plan kv --model NAME [--target quality|balanced|compression|extreme] [--context N] [--out FILE] [--format json|text]`
KV-cache policy planner over `AutoConfig`. Resolves the model from the built-in
registry (no network) or a HuggingFace path (needs `transformers`), applies the
target preset, and emits `kv_plan.json`: key/value bit policy, RoPE-awareness,
head/layer geometry, estimated cache size + compression ratio, and `risk_flags`
(e.g. keys below the 4-bit default surface the KV-keys risk).

```bash
tqp plan kv --model qwen2.5-7b --target balanced --context 32768 --out kv_plan.json
```

### `tqp plan run --artifact PATH [--observer CONTRACT | --target embedding|kv_key|kv_value|weight --consumer NAME --consumer-config JSON] [--queries PATH] [--candidates a,b,c] [--floor F] [--confidence C] [--max-bytes-per-vector N] [--max-bits B] [--objective max_quality|min_cost] [--seed N] [--n-boot N] [--out FILE] [--format json|text]`
The quantization control plane (`turboquant_pro.planner`). Enumerates codecs
from the **plugin registry** — in-tree and out-of-tree alike — measures each one
on the **consumer's own metric** over a calibration split, keeps a frontier
under uncertainty rather than collapsing it to a mean, verifies the winner once
on a held-out split, and emits the plan record
(`turboquant-pro/compression-plan`, schema in
`turboquant_pro/schemas/compression_plan.schema.json`).

The record carries every candidate and the stage it left at, the machine-readable
selection rule, evidence tagged by kind (`statistical`, `certificate`,
`measured_cost`, `diagnostic`, `comparison`), the runtime fallback from
`TQPRuntimePolicy`, and the environment. Reconstruction cosine is measured on the
consumer's own items and reported as a **false-clear** rate — how often the cheap
metric would have cleared something the consumer rejects — never as an acceptance
signal.

> Exit 1 means **ABSTAIN**: an unregistered consumer, a consumer defined for a
> different target, or nothing that clears the floor within budget. The plane
> prefers abstention to a recommendation in a regime it has not measured.

```bash
tqp plan run --artifact corpus.npy --consumer topk_inner_product \
  --consumer-config '{"k": 10}' --floor 0.90 --max-bits 4 --out plan.json

tqp plan run --artifact keys.npy --target kv_key --consumer attention_softmax \
  --queries queries.npy --floor 0.95 --out kv_plan.json
```

### `tqp plan refine --artifact PATH --observer A.tqo --observer B.tqo [--queries PATH] [--sample N] [--tax-threshold T] [--seed N] [--out FILE] [--format text|json]`
Successive refinement across two observers (`turboquant_pro.refinement`,
issue #174 phase 1): can a base code for the smaller budget be refined into
one for the larger without paying twice? Builds each contract's read
operator (a `read_operator` consumer asks its provider; a top-k consumer
reads along the queries, `E[q qᵀ]`, or every direction equally without
them), then predicts from the Lloyd-Max distortion table the bytes of each
observer alone, of the base plus a refinement layer, of one flat code meeting
both, and of two separate codes. Reports the refinement tax (layered over
flat, minus one), the operator overlap, and a verdict: progressive
representation, or separate representations. Nothing is built; the layered
container is the next phase. Design:
[`DESIGN_progressive_codes.md`](DESIGN_progressive_codes.md).

### `tqp plan compat --artifact PATH --observer A.tqo --observer B.tqo [...] [--queries PATH] [--budget-bytes N] [--safe-ratio R] [--sample N] [--seed N] [--out FILE] [--format text|json]`
Cross-observer compatibility (issue #179): is a code built for one reader safe
for the others? There is no observer-independent distortion, so a
representation cannot be called good on its own. For each observer this
allocates the code that observer would choose at the budget, in its own
eigenbasis, then reads that code with every observer's operator. The matrix
rows are the observer the code was built for and the columns the reader;
cells are the reader's distortion as a fraction of what it reads at all, and
the ratio against its own code at the same bytes. A pair is unsafe when the
ratio exceeds `--safe-ratio` (default 1.25). Exits 1 when any pair is unsafe.
Same model and same caveat as `tqp plan refine`: a prediction from the
Lloyd-Max table, not a measured recall. Design:
[`DESIGN_progressive_codes.md`](DESIGN_progressive_codes.md).

### `tqp plan leakage --artifact PATH --holder PATH (--distortion D | --relative-distortion F) [--observer C.tqo] [--queries PATH] [--alphas N] [--pca K] [--sample N] [--seed N] [--out FILE] [--format text|json]`
Rate against leakage to a **holder** (`turboquant_pro.leakage`): a party that
never decodes the code but already observes something correlated with the
data, given row for row in `--holder` (a public-model embedding of the same
items, metadata, a projection). The holder is fitted as `S = H T + U` by least
squares; the weight is the contract's read operator (identity without one).
Reports the frontier from the rate-optimal design (`alpha = 1`, what a
consumer-only allocation targets) to the least-leaking one (`alpha = 0`), the
**excess leakage** of the first, the **rate premium** of the second, the angle
between their leading directions, and a verdict read against a noise floor: the same fit with the holder's rows shuffled, a holder that knows nothing. `TRADEOFF` needs both the excess and the premium above `--noise-factor` (default 10) times that floor; otherwise `WITHIN_NOISE`. `--pca K`
describes only the top `K` principal components: their designs' rate and
leakage are exact and achievable, not the full frontier. The numbers are the
Gaussian-model frontier from the sample's second moments (paper I of the
rate-leakage-distortion series, Theorem 7), achievable for those moments; a
quantizer's own leakage is measured, not certified, by
`leakage.linear_leakage`. Design:
[`DESIGN_holder_leakage.md`](DESIGN_holder_leakage.md).

### `tqp plan strata --artifact PATH --labels PATH (--distortion D | --relative-distortion F) [--observer C.tqo] [--queries PATH] [--holder PATH] [--out FILE] [--format text|json]`
What per-stratum codes that share **one water level** save over one code for
the pooled covariance, at the same distortion; never negative (paper III,
Corollary 6). Also reports each stratum's rate under the shared level, the
entropy of the labels (the most a decoder that must be told them pays), and
the between-means term a pooled code that does not subtract stratum means
would also face. With `--holder`, the same for leakage, with one holder model
for every stratum. Design: [`DESIGN_holder_leakage.md`](DESIGN_holder_leakage.md).

### `tqp plan sequence --artifact PATH [--nfft N] (--distortion D | --relative-distortion F) [--observer C.tqo] [--queries PATH] [--out FILE] [--format text|json]`
Rows in order are a stationary vector sequence (a KV cache along its tokens, a
sensor stream). Estimates the spectral density matrix (Welch, Hann, half
overlap) and compares the Gaussian rate of coding each vector alone with the
spectral rate of coding along the sequence, frequency by frequency under one
level (paper II, Theorem 4), at the same distortion; the saving is never
negative. Prints where the sequence bits sit in frequency. Rate only, and a
model figure: the target a sequence codec would aim at, not a codec. Design:
[`DESIGN_holder_leakage.md`](DESIGN_holder_leakage.md).

### `tqp plan explain RECORD`
Renders a plan record for a person: the candidate table with bits, stored bytes
per vector and the consumer bound, what was selected, the rule that selected it,
any false clears among the losers, the certificate status and the fallback.

### `tqp plan replay RECORD --artifact PATH [--queries PATH] [--out FILE]`
Re-runs the record's verification and reports agreement: whether the artifact is
the same bytes, whether the same codec is chosen, and the change in the consumer
metric. Exit 1 when it does not reproduce. A replay against different bytes
reports the mismatch rather than claiming reproduction.

### `tqp compose --certificate S1.json --certificate S2.json [...] --source PATH [--metric cosine|l2] [--min-tau T] [--unconditional] [--out FILE] [--format text|json]`
Certify a pipeline rather than a stage (`turboquant_pro.composition`, issue
#182). A consumer reads the end of a chain, not one codec. Two things are
composed and kept distinct. **The chain**: each stage's certificate records
the sha256 of the arrays it was issued over, so a chain is well formed only
when each stage's reconstructed hash is the next stage's original hash; a
chain that does not connect is refused with exit 2, which is what catches a
pipeline assembled from stages that were never connected. **The distortion**:
kappa is a ratio of distances, so bi-Lipschitz constants multiply, and the
chain's floor is the corpus's own inversion at the product, less twice the sum
of the stages' tail fractions, which is why a `--source` sample is required.
The report names the weakest stage. Every stage must have been certified over
the same anchor sample (`--anchors`, `--seed`); a stage written before the
tail penalty (no `tail_fraction`) is refused. `--unconditional` declares that
the stages recorded strict constants (`lo=0, hi=100`) and is refused when a
stage records a nonzero tail. Exits 1 when the
chain does not clear `--min-tau`.

### `tqp capabilities --artifact PATH [--certificate C.json ...] [--observer CONTRACT ...] [--data PATH] [--queries PATH] [--out FILE] [--format text|json]`
What is this artifact currently certified to be used for (`turboquant_pro.capabilities`,
issue #178)? Reads the certificates that are about *this* artifact, matched by
the input hash each one recorded, and states three lists: **certified** (the
certificate passes and, checked against a current `--data` sample, still
applies), **conditional** (it passes but is no longer applicable, with the
reason and action from `tqp verify`, or nothing checked applicability, because
an unchecked certificate is not a promise), and **not certified** (the
certificate fails, or an `--observer` contract has no certificate about this
artifact at all, which is what to certify next). Certificates about a
different artifact are listed separately and never counted, so a capability
list cannot be borrowed from another corpus. Exits 1 when nothing is
certified.

### `tqp feasibility --artifact PATH (--observer CONTRACT | --reference PROVIDER) [--queries PATH] [--max-distortion F] [--min-tau T] [--metric cosine|l2] [--sample N] [--seed N] [--out FILE] [--format text|json]`
Before the sweep (`turboquant_pro.feasibility`, issue #176 phase 1): is the
guarantee attainable, and is anything the consumer needs already missing?
Reads a corpus sample through a declared observer and reports the observable
signal and its rank, the source dimensions the consumer never reads (free to
drop), the sensitivity that lies where this corpus does not vary (the omission
floor, measured), the distortion floor of the widest width, and the fewest
bytes per vector that reach a declared distortion.

Verdicts: **INFEASIBLE** when the consumer's sensitivity is mostly supported
by directions this corpus does not vary along (compression repairs neither a
mis-declared consumer nor an encoder that dropped them), when no allocation of
the available widths reaches the target, or when the rank certificate's own
inversion says no compressed code certifies the tau floor; **ABSTAIN** when
the operator is an estimate and too much source variance lies outside the
subspace it could identify; **PASS** otherwise. Exit 1 on INFEASIBLE or
ABSTAIN. A recall target is not accepted: it is not convertible to a
distortion by any distribution-free relation. Design:
[`DESIGN_feasibility.md`](DESIGN_feasibility.md).

### `tqp observer <validate|show|hash|init|learn>`
Observer contracts (`turboquant_pro.observer`, profile `tqp-observer/1`): a
YAML or JSON file, by convention `.tqo`, that says who reads a representation
(registered consumer metrics with weights, a `read_operator` consumer naming a
registered provider), under what population (an area map, a calibration
hash), with what requirements (a floor with confidence, a worst-stratum
minimum), budget and fallback. It is content-addressed: `hash` prints the
sha256 of the canonical form, which key order, whitespace and the file format
do not change. `validate` checks the schema and then the consumer and
read-operator registries and exits 1 naming each problem; `show` prints it for
a person or `--format json`; retrieval contract to edit.

`learn TRACE --name N --out FILE [--min-count 20] [--summary S.json]` writes
the contract the traffic performed instead of the one someone remembers
(issue #180). The trace is JSON Lines, one request per line, and the reader is
liberal about spelling because traces are written by whatever was already
logging. Consumers are weighted by frequency, and a configuration is part of a
reader's identity, so `topk_cosine` at `k=10` and at `k=50` are two readers.
Three things keep it evidence rather than a guess: a reader seen fewer than
`--min-count` times is **abstained** on, listed with its count rather than
dropped; a metric the consumer registry does not know is reported by name and
**never mapped** onto a neighbour; and the contract's `source` block records
the request count, the timestamp span, and the share of parsed traffic the
retained readers carry, so a contract learned from one hour is not mistaken
for one learned from a month. The summary goes to stderr so the contract can
be piped. Exits 1 when nothing clears the threshold, rather than inventing a
contract.

The contract is what the other commands take as `--observer`: `tqp plan run`
reads its target, primary consumer (largest weight), floor and budget and
writes an `observer` section into the plan record; `tqp certify` writes the
same section into the certificate (additive, `schema_version` stays 1);
`tqp verify --observer` fails a certificate that names no observer or a
different hash. Design: [`DESIGN_observer_contracts.md`](DESIGN_observer_contracts.md).

### `tqp observer price (--metrics PATH | --factors PATH | --observer C.tqo --artifact PATH [--queries PATH]) --nu-plus V|LABEL=V [...] [--nu-minus V] [--delta P] [--exact-roots] [--fd-error E] [--output-dim K] [--linear] [--out FILE] [--format text|json]`
What a read operator learned from samples costs (`turboquant_pro.learning_price`).
Most weights in this package are averages: `attention_analytic` over its probed
keys, a retrieval consumer's `E[q qᵀ]` over a query sample, a blind recovery by
finite differences. Given the samples (an `(m, p, p)` stack, rank-one rows, or
`(m, k, p)` Jacobians), or a contract and the data it reads, and a constant
`nu_plus` with `P_i <= (1 + nu_plus) Q` **declared before the sample is seen**,
it reports Lemma 1's band `(1 - eps-) Q <= Q_hat <= (1 + eps+) Q` at
probability `1 - delta`, the learning price `(p/2) log2((1+eps+)/(1-eps-))` bits
per vector, the observed spread (a diagnostic, never substituted for the
constant), and, for read metrics at points, the moving-kernel geometry. What
the price bounds depends on the samples. For a linear consumer's weight terms
(`--linear`, and a contract's top-k consumers) it is the regret of the design
at `D (1 - eps-)`. For read metrics at points (`attention_analytic`, the raw
default) it is the learning part of Corollary 8's gap, and
`LearnedWeight.gap` adds the rest from the consumer's derivative bounds.
Verdicts:

- `CERTIFIED`;
- `REFUTED`, when some sample is impossible under the declared constant at
  level `delta` (a sample can refute a constant, never confirm one);
- `NO_CERTIFICATE`, when the weight is rank-deficient, the samples are too few
  for a lower bound, or a contract's provider estimates without exposing its
  samples.

With a contract, `delta` is split across the sampled consumers and their bands
combine. Exit 0 only when `CERTIFIED`. Design:
[`DESIGN_learning_price.md`](DESIGN_learning_price.md).

### `tqp observer probes --dim P --target-bits ETA --nu-plus V [--nu-minus V] [--delta P] [--finite-differences --lipschitz M1 --third-bound M3 --lam-min L] [--format text|json]`
How many samples a learning price of at most `ETA` bits needs: Corollary 3's
closed form and the least `m` at which Lemma 1's own band reaches it; with
`--finite-differences`, Corollary 3(ii)'s count, the largest difference step,
and the consumer queries.

### `tqp plan consumers [--target T]`
Lists the registered consumer metrics (with whether each is the consumer's own
computation or a proxy, and the strongest evidence kind it supports) and the
codecs registered for the target.

### `tqp replay <claim|all> [--claims claims.yaml] [--track T] [--full] [--list] [--dry-run] [--cwd DIR] [--out FILE] [--json]`
Executes claim reproductions from `claims.yaml`. Each claim with a `command`
runs through a shared harness that writes a normalized `results.json`, which is
checked against the claim's `expected` ranges (`*_min` / `*_max` bound the
like-named metric); claims without a command are `manual` reference entries
(surfaced by `--list`). Emits a report with a per-claim `verdict`
(`reproduced` / `regressed` / `error` / `manual` / `dry_run`) and a drift-class
hint on failure. **Exit code gates:** 0 if nothing regressed/errored, 1
otherwise, 2 on a usage/parse error. Needs PyYAML (`pip install
'turboquant-pro[yaml]'`).

> `command`/`full_command` run through the shell — `claims.yaml` is a trusted
> in-repo artifact; review before replaying an untrusted copy.

```bash
tqp replay --list                       # the claim ledger
tqp replay track1_recall_smoke          # CPU, seconds: recall@10 >= 0.80 @ >10x
tqp replay all --track embedding --json
```

### `tqp index <create|add|delete|compact|migrate|search|certify|drift|info>`
The production vector-index lifecycle for Track 1 — a persisted, compressed ADC
search index (PCA-Matryoshka + TurboQuant) in the versioned, CRC-checked **TQIX**
container. Every section is CRC32-guarded, so a flipped byte is a clean
`IndexCorruptionError`, never silent bad data; writes are atomic.

```bash
tqp index create --embeddings emb.npy --out index.tqe --output-dim 64 --bits 3
tqp index add    index.tqe --embeddings new.npy          # append, same basis, no refit
tqp index delete index.tqe --ids 12,88,90                # tombstone by external id
tqp index compact index.tqe                              # drop tombstoned rows, reclaim bytes
tqp index migrate index.tqe --to-version 2               # v1 (positional ids) -> v2 (ids+tombstones)
tqp index search index.tqe --queries q.npy --k 10 --rerank 10   # exact-rerank two-stage
tqp index certify index.tqe --min-tau 0.5                # rank certificate over stored originals
tqp index drift  index.tqe --embeddings recent.npy       # is the PCA basis stale?
tqp index info   index.tqe                               # container + stats
```

**At scale** (indexes too large to load into RAM):

```bash
tqp index search index.tqe --queries q.npy --mmap --block 262144     # memory-mapped, bounded-RAM search
tqp index create --embeddings big.npy --out corpus.shards --shard-size 1000000   # sharded (shared basis)
tqp index search corpus.shards --queries q.npy --k 10 --rerank 10 --mmap          # fan-out over shards
```

`--mmap` memory-maps the big arrays and streams the codes in row-blocks (`--block`),
so peak memory is `O(n_queries × block)` regardless of index size (search-only —
mutations need an in-RAM open). `--shard-size` writes a **sharded** index: `--out` is
a directory of `shard_*.tqe` + `manifest.json` sharing one PCA basis, and a directory
or manifest path is searched as a shard set with the per-shard top-k merged globally.

- **Ids are external and stable.** `create`/`add` assign monotonic ids (or take
  `--ids`); they survive `compact` (rows are dropped, ids are not renumbered).
- **Exact rerank + certify need the originals.** `create` stores fp32 originals
  by default (`--no-originals` to skip); without them, rerank degrades to the
  compressed reconstruction and `certify` errors.
- **Acceptance is the rank certificate / recall**, never reconstruction cosine.
  `certify` emits a `turboquant-pro/index-certificate` doc; `--min-tau` gates the
  exit code on the Kendall-τ floor. `drift` exits 1 when the basis is stale.
- **Format versions.** v1 = positional ids (read-only-ish; no deletes); v2 adds
  explicit ids + a tombstone bitmap; **v3** bit-packs sub-byte codes at slot
  granularity (2 codes/byte at 3–4 bits, 4/byte at 2-bit) and elides
  arange-reconstructible ids + empty tombstones — a **lossless** re-encoding
  (rankings bit-identical to v2), ~1.7× smaller `--no-originals` indexes
  (24.1 B/row all-in vs 41 B/row in v2 at 2M rows / 4-bit). v1/v2 files keep
  opening; `migrate` (`TQEIndex.migrate(3)`) upgrades in place.

### `tqp query "<statement>" [--queries q.npy] [--out doc.json] [--format json|summary]`
A SQL-ish workload interface over TQE indexes — one statement per invocation
(added in 1.9.1):

```sql
ANALYZE INDEX 'x.tqe' [USING QUERIES 'q.npy']
EXPLAIN SELECT id, score FROM 'x.tqe' ORDER BY COSINE(:q) LIMIT 10 WITH (RECALL >= 0.95)
SELECT id, score FROM 'x.tqe' ORDER BY COSINE(:q) LIMIT 10 WITH (RECALL >= 0.95, CERTIFY)
SELECT id, score FROM 'x.tqe' WHERE id IN (3, 17, 42) ORDER BY COSINE(:q) LIMIT 10
```

`ANALYZE` builds a statistics catalog (index geometry — intrinsic dimension,
effective rank, hub skew — plus a **measured** recall/latency calibration
sweep); `EXPLAIN` shows the calibration-based plan for a declared target;
`SELECT ... WITH (RECALL >= r)` plans an operating point from the measured
sweep and executes it. The declared target is the acceptance signal — the
coherence rule as a query language. `:q` binds `--queries`.

`WHERE id IN (...)` restricts the search to those ids; it is the only `WHERE`,
because a TQE index stores ids and vectors and no other columns. The filter runs
inside the scan, so `LIMIT k` rows come back whenever `k` of the listed ids are
live. The calibration sweep is measured without a filter: a plan for a filtered
statement carries a warning that its predicted recall does not cover the filter.

### `tqp anatomy --npy x.npy [--queries q.npy] [--k 10] [--hub-quantile 0.99] [--limit N] [--out anatomy.json]`
The **hub anatomy vector** of a corpus (added in 1.9.1; primer:
[`HUBNESS_PRIMER.md`](HUBNESS_PRIMER.md)). Scalar hubness skew is
non-identifying — density-driven tails and centrality super-hubs can read the
same number with opposite ANN behaviour — so this reports what the hubs *are*:
the reverse-count tail (skew, max, top-10, hub mass share), rank correlations
of the count with centrality / local density (−d_k) / nearest-pair distance
(−d_1), and hub-vs-population medians. `--queries` switches from the
corpus→corpus battery to your real query workload (hubness is a property of
the *(corpus, queries, metric, k)* experiment, not the corpus alone).

### `tqp hubdiff (--original o.npy --reconstructed r.npy [--queries q.npy] | --exact e.npy --approx a.npy --n-base N) [--k 10] [--min-anti-recall R] [--out hubdiff.json]`
The **anti-hub differential oracle** (added in 1.9.1): compares an exact and a
compressed search — or, via `--exact/--approx` neighbour-id arrays, *any* two
systems (HNSW vs. exact, two build orders, two shardings) — beyond aggregate
recall. Reports recall@k, **p05 per-query recall**, **hub-rank correlation**
and **hub-set Jaccard** (do the two systems agree which rows are hubs?), and
**anti-hub recall** — recall restricted to queries whose true nearest
neighbour is a least-visited row, where over-compressed indexes fail first
while the mean stays green. Warns on a mean-vs-tail gap; `--min-anti-recall`
turns it into a CI gate (exit 1), the tail-side sibling of
`tqp certify --min-tau`.

```bash
tqp hubdiff --original corpus.npy --reconstructed corpus_recon.npy --k 10
tqp hubdiff --exact exact_ids.npy --approx hnsw_ids.npy --n-base 1000000 \
    --min-anti-recall 0.9
```

### `tqp geometry profile --embeddings x.npy [--metric l2|cosine|inner_product] [--k 10] [--sample N] [--shrinkage ledoit-wolf|A] [--eig-floor 1e-6] [--out geometry.json]`
The corpus's **geometry profile** (issue #162; long form in [`FUZZ.md`](FUZZ.md)).
* **Centrality:** Mahalanobis radius under a regularized covariance. Shrinkage
  toward the scaled identity is Ledoit-Wolf by default, and an eigenvalue floor
  sits under it. Both are recorded, so a singular covariance (n <= d) still
  gives finite radii, and the report says how.
* **Hubness:** reverse-kNN counts N_k in the declared consumer metric, exact or sampled.
* **Regions:** the central hubs, peripheral hubs and central anti-hubs.
* **Also reported:** corr(N_k, centrality), hub stability from k to 2k, and the
  spectrum.

### `tqp fuzz retrieval --embeddings x.npy --queries q.npy --out DIR [--budget N] [--seed S] [--mutators radial,shell] [--recall-floor 0.9] [--bits 4] [--metric cosine] [--scorer exact|fast]`
A **coverage-guided retrieval fuzzer**.
* **What it does:** mutates queries in the whitened space. `radial` changes the
  Mahalanobis centrality; `shell` turns the query at fixed centrality. Every
  candidate is compared between exact search and the real compressed path, an
  `ADCIndex` over TurboQuant codes.
* **What it keeps:** cases that reach a new coverage cell or are more severe.
  Each is written as a checksummed replay bundle.
* **Classes:** `certified_violation`, when the strict rank certificate's floor
  is broken, which means a bug; `consumer_regression`, when recall@k is below
  the floor; and `stress_discovery`.
* **Exit codes:** 1 if any certified violation, 2 on bad input, 0 otherwise.

### `tqp fuzz replay CASE_DIR [--embeddings x.npy]`
Re-evaluates one bundle against its recorded corpus and codec.
* **Exit 0:** reproduced. Ids and class must match exactly, and floats within
  1e-6.
* **Exit 1:** mismatch.
* **Exit 2:** the bundle can't be trusted. It fails closed on a missing or
  altered file, an unknown schema, or a corpus whose hash differs.

```bash
tqp geometry profile --embeddings corpus.npy --metric cosine --k 10 --out geometry.json
tqp fuzz retrieval --embeddings corpus.npy --queries queries.npy \
    --out fuzz-run --budget 2000 --mutators shell --bits 3
tqp fuzz replay fuzz-run/cases/case-000017
```

### `tqp console [--demo | --index PATH --queries Q.npy] [--nats URL [--redact]] [--machine] [--dht URL] [--style btop|vector] [--originals O.npy --rerank R] [--qps N] [--k K] [--observer X.tqo] [--certificate C.json] [--setup S.tqs] [--sample-rate F] [--web [--open] [--host H] [--port P]]`

A live instrument in the terminal (btop-style, works over SSH), laid out like the two
instruments operators already know. The console hosts its own workload: it replays the
query file against the index at `--qps` and traces every call (or a `--sample-rate` share),
so it is live with no other process. `--demo` builds a synthetic index in memory. With
`--index`, a TQE index or shard set is opened memory-mapped and each search is one trace
(`TQEIndex.search` or `ShardedIndex.search`). `--rerank R` reranks against the originals the
index stored at build; an index built with `--no-originals` reranks reconstructions, and the
console labels that mode as not exact. There `--originals` feeds the spectrum analyzer and the
certificate check. With `--certificate`, the console runs `tqp verify`'s validity checks once at
start against the observer and a seeded sample of up to 2,000 rows of `--originals`, and shows
VALID, STALE, INCONCLUSIVE (a check's own noise could reach its bar, so no verdict) or UNCHECKED
(nothing could be checked, never a pass), with the reason and the rows it read.
The terminal must be at least 80x24.

The screen shows only what the attached sources provide. Each source gives a page: the
**index** grid (with `--index` or `--demo`), the **machine** page (with `--machine`), and
the **NATS** page (with `--nats`: a scope over the fabric's signals above the fabric
instrument; with an index, panel 9 of the grid summarises it too); with more than one page,
the header lists them and `<` and `>` move between them, each page keeping its focus.

The index page is one grid of numbered panels, as in btop: **1 system** (KPIs),
**2 throughput / latency**, **3 pipeline**, **4 readscope**, **5 index**, **6 query stream**,
**9 NATS fabric** (only with `--nats`; without it readscope and index share the row), and
the two instruments, **7 scope** and **8 spectrum**, drawn as panels
when the terminal is tall enough (about 40 rows) and as one readout line each below that.
Tab and Shift-Tab move the focus through the panels, and `1`-`9` choose one. The focused
instrument takes its own keys in the grid, as btop's focused box does: on the scope (7),
`1`-`4` turn channels on and off (checkboxes), Shift+`1`-`4` (`!` `@` `#` `$`)
select one without toggling it, `c` changes the selected channel's signal, Up/Down its scale, Left/Right the
time base, `a` autosets; on the spectrum (8), `1`-`4` choose a trace, `m` its mode and `c`
its source. `z` maximises the focused panel (7, 8 or 9) with its side panel and softkeys,
and `z` or Esc returns to the grid. `i` shows or hides the notes that say what each
graph plots. The header carries the UTC time of the data on screen; `P` writes the screen as
it is to `tqp-console-<UTC stamp>.txt`.

Every graph is calibrated. The scope has a y axis for each enabled channel, in the
channel's colour, with its unit above it and its channel (`CH1`...) below it; the selected
channel's axis sits next to the graticule, and on a narrow panel as many axes are shown as
leave 20 columns of graticule. Its x axis is seconds before now. The top edge of the
scope's graticule carries a checkbox per channel, `[x] 1 latency 20 ms/div` or `[ ] 2 scan`,
so which of 1-4 are shown is always visible (shortened to `[x]1` when space is short). The
spectrum's y axis is dB and its x axis the eigendirection index; its legend names every
trace with its unit. The throughput sparklines state their unit, their scale (0 at the baseline to the
stated max) and the span they cover (one sample per second, as many as fit).

**9 NATS fabric** (with `--nats URL`; read-only, from the server's monitoring port, as
`tqp fabric` reads it) gives one row per metric, each with its current value, unit and kind
(`meas` measured, `deri` derived between polls, `samp` sampled) and a sparkline with its
max: messages and bytes in and out per second, leaf-link round-trip time, leaf-link messages
and bytes per second, new connections per minute, the largest pending bytes of any client,
and JetStream messages, under a line with leaf links, clients, subscriptions, slow
consumers and streams. `z` opens the full fabric instrument (server, leaf links, clients,
events).

**The NATS page** has the scope (**7**) over the fabric's own signals, one sample per poll
of the monitoring port (every second): messages and bytes in and out per second, the
slowest leaf round trip, leaf messages per second, new connections per minute, the largest
pending bytes of any client. It is the index page's scope in every respect (channels,
scales, trigger, peak detect, persistence, masks, and `F` for the spectrum of a channel,
which shows periodic traffic such as heartbeats and pollers, up to 0.5 Hz at one poll a
second) with its own state: keys on one scope never move the other. Below it, **9** is the
fabric instrument; `z` on either opens it full screen. The spectrum analyzer is not on this
page: it measures an index's read operator, and the fabric has none.

**The machine page** (with `--machine`; read-only, from `/proc` and `/sys`, and NVML for
NVIDIA GPUs when it is installed; nothing to install, nothing sent) has six panels:
**1 CPU** (busy and iowait for the machine and each package, and one cell per logical CPU),
**2 thermal** (each package, its hottest core, other sensors and the GPUs against their own
limits, amber within 5 °C of a limit and red at it, with the sensor closest to its limit on
top), **3 memory**, **4 disks** (bytes and IOPS each way, mean wait per I/O, share of time
busy, queue), **5 network** (physical NICs and tunnels one row each, bridges, veth pairs
and VM taps summed) and **6 GPU**. Counters are measured, rates derived from two polls 2 s
apart, temperatures and GPU readings sampled; a device that keeps no statistics
(`queue/iostats` 0) shows `-` and `n/a`, never 0, and a limit a sensor reports outside 0 to
150 °C is not shown. `--machine` is drawn by the terminal console only, not `--web` or
`--style vector`.

**The DHT page** (with `--dht URL`; read-only, from the snapshot the
`plugins/tqp-dht` daemon serves on 127.0.0.1, `tqp-dht serve --data DIR`) watches a
BitTorrent DHT node, a Kademlia routed nearest-neighbour search over 160-bit ids,
seeding official open-source images. **1 DHT node** (nodes known, messages, bytes and
queries per second), **2 routing table** (nodes and replacements per bucket),
**3 lookups** (each lookup our node made, rebuilt from its own packets: queries,
responses, the best shared prefix with the target), **4 convergence** (per lookup, the
best shared prefix after each response, and the median over finished lookups with the
rough network size it implies) and **5 swarms** (per image: state, peers, rates, ratio,
and whether its SHA-256 matched the one its project published). The daemon opens nothing
on the router (UPnP, NAT-PMP and local discovery off), caps upload at 2 MB/s and seeds only
the pinned images; see `plugins/tqp-dht/README.md`. The figures were cross-checked on Atlas against vmstat, free, iostat and
nvidia-smi (`docs/DESIGN_console_sources.md`).

In a terminal the console is two processes, the local agent and UI client of the design:

- **the engine** (Python, `turboquant_pro.console.engine`) runs the session: the index
  workload, the traces, the spectrum sweeps, the NATS polling and the scope and analyzer
  state. It holds no terminal and runs in a session of its own at lower priority, and it
  serves the client the view model (`turboquant_pro.console.viewmodel`: numbers already
  reduced to the client's geometry, every unit and label already formatted) as JSON lines
  on a Unix socket in a private directory (mode 0700, socket 0600). Its lifeline is its
  standard input: it exits whenever the client exits, however the client exits.
- **the terminal client** (Go, `go/tqp-console`, standard library only) owns the
  terminal, lays out the panels, draws, and reads keys. The Linux x86_64 and aarch64
  wheels include it, so `pip install turboquant-pro` is enough there. From a source
  checkout, or on another Linux system, build it once with Go 1.22+:
  `cd go/tqp-console && go build -o tqp-console .` (or set `TQP_CONSOLE_CLIENT`). It
  runs on Linux only; on other systems use `--web`. Release wheels with the client are
  built by `TQP_WHEEL_GOARCH=amd64 python -m build --wheel` (or `arm64`; see
  `hatch_build.py`).

Measured on Atlas with `--demo --nats`: the client about 1.3% of one core, the engine
about 37% (almost all of it the 20 q/s demo workload; `--qps` sets it). If something
outside pauses the engine (a thermal guard, say) the screen stays live, keeps the last
data and says in the header that the engine is stopped; nothing touches the terminal.
The console's kernels (one query, one sweep) run fastest on one BLAS thread, measured,
so the engine uses `--threads` (default 1).

The client handles the terminal as btop does. It sets only three modes (alternate
screen, hidden cursor, no autowrap) and never mouse reporting, an extended keyboard
protocol, bracketed paste or focus events. `q` or Ctrl-C quits (Ctrl-C with status 130).
Ctrl-Z restores the terminal and stops; `fg` redraws in full. Continued in the background
(after `bg`, or stopped and continued from outside), it gives the terminal back in full
and waits, drawing and reading nothing, until `fg`. SIGTERM, SIGHUP and every error
restore the terminal before exiting. `tests/console_jobctl.py` checks each of these paths
under an interactive bash: the terminal is left normal (from the bytes written), the
shell reads input again, and no client or engine process is left.

Sources are each optional: `--nats URL` alone shows only the fabric, and a panel whose
source is not attached says so. The web page needs `--index` or `--demo`.

`--style vector` draws the same grid in a matplotlib window instead of character cells, in
the manner of an air-traffic-control screen: a dark field, thin vector traces, and each trace
named by a data block on a leader line to the point it labels (`i` hides them). The graphs
(2, 3, 7, 8) are drawn as lines from the instruments' data; the text panels (1, 4, 5, 6), the
zoomed fabric and the overlays are the character display's own panels set in type, so the two
styles show the same numbers. The keys are the same; the instruments' own controls (trigger,
markers, spectrum modes) are on the character display. It needs matplotlib and a display.

**Oscilloscope** (the query stream in time). Channels 1-4 are per-query signals (latency,
stage times, candidates, rerank agreement, rank movement, score error) with 1-2-5 scales;
the time base is seconds/div. The trigger fires on an edge, a pulse width or a logic
condition, with holdoff and a pre-trigger position, in auto, normal or **single** mode:
`s` arms a one-shot capture that stops on the first trigger. **Peak detect** keeps a
one-query spike visible at any time base; a decaying or infinite **phosphor** shows how
often values occur. Measurements carry statistics across acquisitions; every triggered
record is kept (`h` steps through them, Enter inspects the query that fired); masks count
limit violations and can stop on the first. `F` shows the selected channel's spectrum
(Lomb-Scargle, since arrivals are irregular), with the peak's period in seconds. The `tau`
channel is each query's Kendall tau between its approximate and exact ranking; with
`--certificate`, the certificate's tau floor is drawn on it as a reference line. It is
labelled as a reference and never judged: the certificate bounds pairs of anchor pairs,
a different population from a query's own near neighbours, so a query below it does not
contradict the certificate.

**Spectrum analyzer** (ReadScope: what the observer reads). x is the eigendirection of the
read operator E[qq'] of recent traffic, y is dB. Traces: weighted power lambda*sigma^2, the
realised noise of the actual codec per direction, and the distortion an optimal
allocation of the same bits would leave; the water level is the limit line (the optimal
distortion per direction is min(w, theta), so a direction over it is one where the codec
does worse than the optimum would). Max/min hold, power averaging, peak / next-peak /
delta markers, a waterfall that shows drift, and the gap between realised and predicted
distortion in dB. `R` stores the last sweep as a reference: later sweeps are measured in
its directions (Rayleigh quotients, so every trace still sums exactly to tr(P) and
tr(P Sigma)), a trace in `delta` mode shows now minus reference on its own 0 dB axis, and
the status line gives the drift ||P - P_ref|| / ||P_ref||. That is how two observers, or
one observer at two times, are compared direction by direction.

**The other panels**: KPIs, pipeline stages, ReadScope (observer, certificate, provenance), index,
and the query stream with the inspector (approximate vs exact, rank movement, `r` replays
the query and reports what was pinned and whether the result was identical).

`S` saves the whole instrument setup to a `.tqs` file; `--setup FILE` recalls it (validated
completely before anything is applied, and it warns when the setup was made under a
different observer; a setup's `view` field says which panel opens maximised). `e` exports
the session as JSON. `?` lists every key of the current screen.

![tqp console --demo (web view)](images/tqp-console.png)

`--web` serves the overview as a local page instead (prints a URL carrying a per-session
token; bound to 127.0.0.1, the Host header checked, read-only). For a remote machine use
the terminal UI over SSH, or an SSH tunnel for the page.

### `tqp fabric [--url URL] [--interval S] [--timeout S] [--redact] [--once | --format json | --out FILE | --record FILE --duration S]`

The NATS fabric, read from a NATS server's HTTP monitoring port
(`http_port`, default `http://127.0.0.1:8222`). It is read-only by construction: it polls
`/varz`, `/leafz`, `/connz` and `/jsz` and opens no NATS connection, so it cannot change what
flows over the fabric, and it sees sizes and counts, never message content.

Watched live, it is the NATS page of `tqp console --nats URL` (panel 9 on the index grid
when an index is attached too), and `z` on it opens four
panels: **server** (connections and new connections per minute, messages in and out
with sparklines, bytes, subscriptions, slow consumers, JetStream), **leaf links** (each
leaf-node link, for example the one an NRP namespace dials in on: round-trip time, messages
and bytes per second each way, totals, compression and the subjects it subscribes to; "no
leaf node connected" in red when there is none), **clients** (each connection's round-trip
time, idle time, rates, pending bytes and subjects, busiest first) and **events** (a leaf link
appearing or going, a server restart or becoming unreachable, new slow consumers, a counter
reset).

Every number says what it is. Counters are the server's own totals (measured); rates are the
change between two polls over the time between them (derived), `-` on the first poll, after a
counter goes backwards and for a link that is new; round-trip times are the server's last
PING (sampled), and a leaf link's round-trip time that has not changed for more than two
minutes (the server's default PING interval) is marked "unchanged" with for how long, since it
may be old. The status line names the interval the rates were derived over. Byte figures are
payload bytes: on a compressed leaf link the server counts them before compression (measured,
`benchmarks/RESULTS_fabric_leaf.md`), so they are not the bytes on the wire.

`tqp fabric` itself is headless. It prints one `turboquant-pro/fabric-snapshot`
(`fabric_snapshot.schema.json`) taken from two polls `--interval` seconds apart, so its rates
are defined (`--out` writes it; `--once` is the default, kept for scripts); exit 1 when the
port is unreachable. `--redact` replaces IP addresses with a
short hash, for sharing a snapshot. `--record FILE --duration S` runs headless and writes one
snapshot per poll as JSON lines (the first carries the invocation), for comparing against a
known workload afterwards (`benchmarks/fabric/`, `benchmarks/RESULTS_fabric_leaf.md`).

```bash
tqp console --nats http://127.0.0.1:8222     # live, on the NATS host (scope + fabric)
tqp fabric --interval 5 --redact --out fabric.json
```

## Design notes
- **Every JSON document records its invocation.** Each document a command emits carries an
  `invocation` block: `argv`, `cwd`, `tool_version`, `git_commit` and `git_dirty` of the
  turboquant_pro source that ran (both `null` for an installed package, where the version
  identifies the code), `python` and `created_utc` (`invocation.schema.json`). It records
  paths, never vector data or environment variables. Every document also names its kind in
  `schema`; `turboquant_pro.schemas.REGISTRY` lists every kind, what writes it and its JSON
  Schema where one ships, and `schemas.validate(doc)` answers `valid`, `invalid` (with
  paths), `no schema shipped` or `unrecognized`: only a shipped schema can make a document
  valid. `tqp monitor --format json` and `tqp probe --json` print bare JSON without these, and
  an observer contract (`tqp observer init`) carries no invocation because its hash covers its
  whole content.
- **One acceptance metric, everywhere.** Rank fidelity / (A2) consumer metric /
  distribution-free certificate — cosine is only ever a guarded, labelled
  diagnostic. This is the coherence rule the whole surface obeys.
- **No new runtime dep.** `tqp` is `argparse`; the core install stays numpy-only.
- **Honest surface.** Unbuilt subcommands are visible but exit 2 with a roadmap
  pointer — never a silent no-op or a fake success.
- **`turboquant-pro`** remains the existing AutoConfig entry point; `tqp` is the
  new unified surface.
