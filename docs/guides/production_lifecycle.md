# Production lifecycle guide — a mutable, compressed, drift-aware index

A benchmark index lives in RAM and is thrown away. A production RAG index must
persist, grow, forget, stay honest about storage, survive format upgrades, prove it
still ranks well, and notice when its basis goes stale. `TQEIndex` + the `tqp index`
command group cover that whole loop over the corruption-checkable **TQIX** container.

```
ingest → search → update → compact → migrate → certify → monitor
```

## The loop

```bash
# ingest: fit the PCA basis once, persist basis + codes
tqp index create --embeddings corpus.npy --out corpus.tqe --bits 3

# search: compressed, with exact rerank for high recall
tqp index search corpus.tqe --queries q.npy --k 10 --rerank 10

# update: append (same basis, no refit) and tombstone by id
tqp index add    corpus.tqe --embeddings new.npy
tqp index delete corpus.tqe --ids 12,88,90

# compact: physically drop tombstoned rows, reclaim bytes (ids are preserved)
tqp index compact corpus.tqe

# migrate: upgrade an older on-disk file to the current format (v3) under a real version bump
tqp index migrate corpus.tqe --to-version 3

# certify: a rank certificate over the live vectors (gates the exit code)
tqp index certify corpus.tqe --min-tau 0.5

# monitor: is the PCA basis still a good fit for recent data?
tqp index drift corpus.tqe --embeddings recent.npy
```

Same surface from Python via `TQEIndex.create/open/add/delete/compact/migrate/search/certify/drift`.

## What makes it trustworthy

- **Corruption is detected, never silent.** Every section of the TQIX container
  carries a CRC32; a flipped byte is a clean `IndexCorruptionError`, not
  wrong-but-plausible vectors. Writes are atomic (temp file + rename). A
  single-byte-flip fuzzer guards the invariant "detected, or byte-identical."
- **Ids are external and stable.** `create`/`add` assign monotonic ids; they survive
  `compact` (rows are dropped, ids are never renumbered), so external references stay
  valid across maintenance.
- **Exact rerank + certify need the originals.** `create` keeps fp32 originals by
  default (`--no-originals` to skip); they power exact rerank and let the index
  certify itself. Without them, rerank degrades to the reconstruction.

## Closing the loop — adaptive and drift-aware

Two signals turn this from a static store into an adaptive one:

```python
from turboquant_pro import TQEIndex, TQPRuntimePolicy
idx = TQEIndex.open("corpus.tqe")
policy = TQPRuntimePolicy()

# adaptive retrieval: single-pass where margins are wide, exact rerank where tied
ids, _ = idx.search(queries, k=10, policy=policy)

# scheduled maintenance: refit/migrate when the encoder distribution drifts
report = idx.drift(recent_embeddings)
if policy.evaluate_index_drift(report).conservative:
    #  action == "refit_or_migrate"  →  rebuild the basis on fresh data
    ...
```

`drift` measures recall@10 of the index's quantizer on a sample of the new data
and on the data the index was built from (its stored originals, or a probe stored
at build time when it keeps none). `stale` is True when recall falls by more than
`max_recall_drop` (0.05) beyond two standard errors, False when it clearly does not,
and `None` when the batch is too small to tell; `None` counts as stale for the
policy, and `tqp index drift` exits 1 on it. Pass about 1,000 recent vectors.
Retained variance and mean shift are reported as diagnostics only: with the default
full-dimension basis, retained variance is 1.0 whatever the data. See
[certification](certification.md) for the guarantee behind `certify`, and the
[operator-aware guide](operator_aware_quantization.md) for why acceptance is recall /
a rank certificate, never reconstruction cosine.

## Scaling out — memmap and sharding

A single index scales to as many vectors as one file conveniently holds. Beyond
that, two mechanisms keep RAM bounded and let you go to billion-scale:

**Memory-mapped search.** Open an index with `mmap=True` and the big arrays (codes,
norms, originals) are memory-mapped, not read into RAM — the OS pages in only what a
query touches, and search streams the codes in row-blocks so peak memory is
`O(n_queries × block)`, independent of how many vectors the index holds:

```python
idx = TQEIndex.open("index.tqe", mmap=True)      # bounded RAM, read/search only
ids, _ = idx.search(queries, k=10, rerank=10, block=262_144)
```

A memmap-opened index is read/search only (mutations raise — reopen in RAM to
modify). CRC is checked on the small sections at open; verify the full file with
`index_file.read_container` when you need an integrity pass.

**Sharding.** `ShardedIndex` splits a corpus into `shard_size`-row shards that
**share one PCA basis** (so their scores are directly comparable) plus a small JSON
manifest. Search fans out over the shards — each opened memory-mapped — and merges
the per-shard top-k into a global top-k. The shards are independent, so the fan-out
parallelizes across cores or machines:

```python
from turboquant_pro import ShardedIndex
ShardedIndex.create(embeddings, "corpus.shards", shard_size=1_000_000, bits=3)
sh = ShardedIndex.open("corpus.shards/manifest.json")   # memmap by default
ids, scores = sh.search(queries, k=10, rerank=10)
```

Same from the CLI: `tqp index create --embeddings e.npy --out corpus.shards
--shard-size 1000000`, then `tqp index search corpus.shards --queries q.npy
--k 10 --rerank 10 --mmap` (a directory or `manifest.json` path is searched as a
shard set).

At 10M vectors, memory-mapped single-pass search peaks at ~2.4 GiB vs ~5.8 GiB for
a full RAM load (2.4×), while reranked recall@10 stays 1.0 — measured in
[`benchmarks/RESULTS_index_scale.md`](../../benchmarks/RESULTS_index_scale.md)
(`benchmarks/bench_index_scale.py`, which runs unchanged at larger scale). A 1B-vector
index (157 GiB, 200 shards) builds streaming in a 12 GiB pod at peak RSS 8.9 GiB, and
searches with the fan-out RSS bounded far below the index size — the point of memmap.

**Compact on disk — format v3 bit-packing (1.9.0).** The dominant section of a
`--no-originals` index is the ADC codes, and through v2 a sub-byte code (1–4 bit) still
spent a whole byte per dimension on disk. Format v3 bit-packs codes at *slot*
granularity — 2 codes/byte at 3–4 bit, 4/byte at 2-bit, 8/byte at 1-bit — with every row
kept byte-aligned, so a memmap row-gather still reads whole bytes and unpacks with two
shift/mask passes (random row access, the point of the memmap/IVF path, stays cheap). It
also elides the ids + tombstone sections when they are a plain `arange` with nothing
deleted. Net for a `--no-originals` index: **~1.7× smaller** — 24.1 B/row all-in vs
41 B/row in v2 (2M rows, 4-bit), measured in
[`benchmarks/RESULTS_ivf.md`](../../benchmarks/RESULTS_ivf.md). Indexes that keep fp32
originals gain less, since the originals dominate their bytes.

Crucially the packing is a **lossless re-encoding** of the quantizer's level indices:
every ranking is bit-identical to v2 (asserted by exact-equality tests), so it buys
storage and moves no acceptance signal — recall, the rank certificate, and the drift
report are unchanged by construction. v3 is the format `create` writes now; v1 and v2
files keep opening unchanged, and you upgrade an existing index in place:

```bash
tqp index migrate corpus.tqe --to-version 3   # re-encode v1/v2 codes packed; rankings identical
```

```python
idx = TQEIndex.open("corpus.tqe")   # migrate mutates, so open in RAM (not mmap)
idx.migrate(3)                      # bit-pack in place; a no-op if already v3
idx.save("corpus.tqe")
```

**Sublinear search — IVF coarse layer (experimental).** A billion-shard fan-out still
*scans every row* (`O(N)`). `sh.build_ivf(nlist=...)` adds a coarse layer on top of an
existing sharded index: one global k-means quantizer over the quantized directions
(fit once, like the PCA basis) plus per-shard inverted lists as sidecars. Then
`sh.search(queries, k=10, nprobe=32)` selects the best cells once (weighted-A\* order,
`radius_scale`) and scores only those cells' rows across shards — the path from `O(N)`
toward the few-percent scans a trillion-vector index needs (recall/scan tradeoff in
[`benchmarks/RESULTS_ivf.md`](../../benchmarks/RESULTS_ivf.md)).
