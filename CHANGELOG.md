# Changelog

## Unreleased

### 2026-12-23: a speed and memory benchmark against peer libraries, registered (#378)
- **`docs/PREREG_speed_memory.md` and `benchmarks/speed378/`.** Queries per second at fixed recall@10 and
  bytes in RAM per vector, for turboquant-pro against FAISS (including its own TurboQuant), RaBitQ, ScaNN,
  SVS and usearch, on four arms and one machine. The arms, the grid, the verdict bars and the validity
  checks are registered before any method has run on an arm. No result yet: nothing in the README changes.

### 2026-12-23: exports for a target that quantizes on its side (#381, in part)
- **`export_compressed(..., vector="original", compressed=False)`.** The exporters sent each target the
  lossy reconstruction as float32 plus a base64 copy of the compressed bytes, so the target stored more than
  the raw vectors. `vector="original"` sends the rows as given and `compressed=False` leaves the copy out.
  The defaults are unchanged.
- **`export.native_quantization(target, method, bits)`** returns the setting each target documents for
  storing vectors quantized: Qdrant `turbo` and `scalar`, Milvus `hnsw_sq` and `ivf_rabitq`, Weaviate `rq`
  and `sq`, with the page each was read from. Read from the documentation on 2026-12-23; not run against a
  live server. Nothing is recorded for Pinecone.
- Not changed: the Postgres `tqvector` type still has no index access method.

### 2026-12-23: the shipped KV cache measured against fp16 (#365)
- **`TurboQuantCache` with its defaults, LongBench qasper, 200 questions, two models.** The plan, the bars
  and the checks were registered before the run (`benchmarks/kv365/REGISTRATION.md`); the result is in
  `benchmarks/kv365/RESULTS.md`, with the per-question outputs beside it. Qwen2.5-7B-Instruct: 42.42
  against 43.82 for fp16 (difference -1.39, SE 0.91). Llama-3.1-8B-Instruct: 46.29 against 45.49 (+0.80,
  SE 1.05). Both registered bars pass on both models: the shipped cache is not detectably worse than fp16
  or than the published LongBench configuration. The cache stored about 37% of the fp16 bytes.
- **What the run cannot show.** A loss under about 2.5 to 3 F1 points would usually have passed, so the
  Qwen result is not evidence of equality with fp16. One task, two models; the 128 generated tokens stayed
  in fp16, so quantizing generated tokens is still unmeasured.
- The README's KV paragraph and the `TurboQuantCache` docstring give these numbers in place of the "not
  yet measured" note. No code path changed.

### 2026-12-22: filtered search; deleted rows are skipped inside the scan (#380, in part)
- **`TQEIndex.search(..., filter=...)`** restricts a search to a set of rows. `filter` is the external ids
  that may be returned (any iterable of ints; unknown ids are ignored) or a boolean array over the stored
  rows. The scan leaves the other rows out before it keeps its top candidates, on every path: compiled
  kernel, numpy reference, bounded-memory blocks and memory-mapped. A filtered search therefore returns
  `k` rows whenever `k` live rows pass the filter; where fewer qualify, the remaining slots are `-1` / `NaN`.
- **Deletes no longer widen the search.** `TQEIndex.search` used to ask the scan for `k + (rows deleted)`
  candidates and drop the deleted ones afterwards, so its cost grew with every delete until `compact()`.
  The scan now skips deleted rows itself and is asked for `k` (or `k * rerank`).
- **`ADCIndex.search(..., skip=...)`** and `ADCIndex.search_chunks(..., skip=...)` take the mask directly:
  one boolean or uint8 per row, true where the row must not be returned. The pruned scan (`prune=`) is not
  used together with a mask.
- **Kernel version 5.** `adc_scan.search_chunks` takes `skip`. A kernel built from an earlier source is
  refused with a message that says to rebuild it (`python -m turboquant_pro._adc`); until then searches run
  on the numpy reference and warn.
- **`IVFIndex.search(..., filter=...)` and `IVFIndex.delete(rows)`.** The IVF search takes the same filter
  (row numbers or a boolean array) and skips filtered-out and deleted rows in the scan. The adaptive stop
  (`nprobe=None`) compares each cell's bound with the k-th best allowed row, so under a narrow filter it
  probes further and still returns `k` rows; a fixed `nprobe` can return fewer, padded with `-1` / `NaN`.
  `delete` marks rows so no later search returns them; the codes stay in place. `stats()` reports `n_live`.
- **`tqp query` takes `WHERE id IN (...)`.** It restricts the search to the listed ids, and is the only
  `WHERE` (an index stores no other columns). A plan for a filtered statement warns that the calibration
  sweep was measured without a filter, so its predicted recall does not cover the filter.
- **`ShardedIndex.search(..., filter=ids)`.** Every shard leaves the rows outside `ids` out of its own scan,
  in the flat fan-out and in the IVF fan-out (also with `workers > 1`). A boolean mask is refused: a sharded
  index has no single row order to lay one over.
- **`IVFIndex.add(rows)`** adds rows to a built index and returns their row numbers. Each row goes to its
  nearest existing cell and is coded as the build codes it; the projection and the cells are not refitted.
  An index built on part of a corpus and then given the rest equals, bit for bit when the batches match, the
  index built on all of it with the same projection and training rows (the test checks exactly that).
  Rows from a different distribution fill few cells and widen their bounds, and a rebuild is then the fix.
- **`IVFIndex.save(path)` and `IVFIndex.open(path)`.** One `.npz` file holds the projection, the cells, the
  codes, the deletions and, unless `originals=False`, the original rows a rerank needs. It is written
  atomically, holds numeric arrays only and is read without pickle. `open` checks every array against the
  others (shapes, cell boundaries, row numbers each exactly once, code range, finite norms) and refuses a
  file that does not fit with a `ValueError`. The layout is experimental, like the class: it is not the
  `.tqe` container and a later version may not read it.
- **`ShardedIndex.add(rows)`** appends rows as one new shard, coded with the basis and quantizer of the
  existing shards, and returns their ids. With an IVF layer (flat or two-level) the rows are assigned to the
  existing cells, the per-cell radius grows where needed and the routing table gains the shard. Files are
  written before the manifest names them and the manifest is replaced atomically. One writer at a time: a
  handle whose manifest changed on disk is refused, and so is a partition sub-manifest. A test checks that
  the result equals the index built over the same blocks (ids, scores, radius, routing table).
- No timing of filtered or post-delete search has been taken.

### 2026-12-21: red-team fixes, first batch (tracking issue #384)
- **One search contract** (#345, #351, #353). Every index refuses `k < 1`, a non-integer `k`, a negative
  `rerank`, queries of the wrong width or with NaN/inf, and `rerank > 0` without `originals`. Results are
  `(nq, k)`; missing slots are `-1` / `NaN`. `ADCIndex.search` with rerank takes `return_scores`; leaving it
  unset keeps the old ids-only return and warns (`FutureWarning`): a later release returns `(ids, scores)`.
  IVF rerank returns exact scores instead of `NaN`. Rerank reads only the candidate rows of `originals`.
- **Index files** (#350, part of #367). Sections must not overlap, start inside the directory or run past the
  end; a declared shape must fill its section. `TQEIndex.open(path, mmap=True, verify=True)` and the new
  `tqp index verify PATH` check every section CRC.
- **Shards** (#349). Each shard records its quantizer's fingerprint; finalizing or opening a manifest whose
  shards differ is refused. Streaming shards keep the codebook. Shard paths must stay inside the directory.
- **`TQEIndex.add`** (#352) refuses negative, fractional and repeated ids and non-finite rows; repeated small
  adds no longer grow one chunk per call.
- **Learned codebooks** (#347) carry a content name (`learned:<hash>`); a TQE1 record cannot store one and
  `format.pack` says so.
- **Compact bytea rows** (#348) carry no parameters. Decoding checks dim, bits, seed, rotation, codebook and
  code length, so a compact row must be read with the writing quantizer's parameters:
  `CompressedEmbedding.from_pgbytea(data, dim, bits, seed=..., rotation=..., codebook=...)`.
  `to_pgbytea(self_describing=True)` writes a TQE1 record instead.
- **Crash-safe writes** (#369). Manifests, sidecars, HNSW and PCA files are written to a temporary file and
  renamed into place.
- **HNSW** (#346). `sync()`/`append()` also rewrite saved nodes whose neighbour lists changed, so nodes added
  after a reopen stay reachable after the next reopen. Files are `TQHNSW02`, which names the rotation and codebook;
  `load` checks them and each node's code length (`TQHNSW01` still loads). Ids must be unique non-negative int32;
  `M` must be at least 2.
- **KV caches.** `TurboQuantKVCache.append` keeps every token of a multi-token block (#361). The Hugging Face
  cache reorders, selects and crops without re-quantizing (#358). The vLLM connector offers the scheduler no
  tokens and skips paged-layout saves until it can read vLLM's paged cache (#360). The KV identity profile is
  `tqp-kv-identity/2`: it adds `model_dtype` and `weight_quant`, a `None` inside `rope` or `quant` counts as
  unknown, a LoRA-enabled config leaves the adapter unknown, `prefix_block_hashes` takes `request_keys` (adapter,
  cache salt, multimodal hashes), and the connector builds its profile from the vLLM config plus the facts stated
  under `kv_connector_extra_config["identity"]`.
- **README** (#373): the first command is `tqp replay embedding_glove_recall`, and CI runs it verbatim.
- **Hostile files** (#367). Readers refuse a TQE1 record with `dim = 0` or a code block too short for its `dim`
  before deriving a rotation (now a FORMAT_SPEC conformance rule). `contrib/tqe1_reader.py` caches dense rotations
  and, like `tqread decode`, refuses a batch whose distinct rotations cost more than four 4096-dimension QRs
  (`max_rotation_cost`, `TQREAD_MAX_ROTATION_COST`). A CRC-valid `meta` that is not an object, nests too deep, lacks
  keys or misstates `n_rows` is an `IndexCorruptionError`; truncated HNSW files raise `ValueError`. The Rust reader
  gains the section-layout check, checked size arithmetic and a JSON nesting limit. A malformed-file corpus
  (`tests/malformed/make_corpus.py`) runs against the Python readers in CI and the Rust reader in the rust-reader
  workflow.
- `turboquant-pro model` takes `--trust-remote-code`, as `tqp trace` does; it is off by default.
- `tq_bulk_compress` (pgext) reads table and column names as SQL reads them, so quoted and schema-qualified
  names work, inserts the vectors it compressed, and stops on the first error. New SQL tests run in the
  extension's CI.

### 2026-12-21: red-team fixes, second batch (tracking issue #384)

- **`tqp index drift` decides on recall** (#354). `stale` was a retained-variance drop, which is identically
  zero on the default full-dimension index. Drift now measures recall@10 of the index's quantizer on a sample
  of the new batch against the same probe on the build data (stored originals, or a 300-row probe that new
  indexes store in `meta.drift_probe`). `stale` is True or False only when the drop clears the 0.05 allowance
  by two standard errors, else `None` with a reason; `None` exits 1 and counts as stale for
  `TQPRuntimePolicy`. New option `--max-recall-drop`; `--threshold` (variance) is now a diagnostic.
- **`auto_compress` at 1536 and 3072 dimensions** (#355). PCA was fitted on 1,000 rows whatever the
  dimension, which raised for any candidate above 1,000 components. Quality is now measured on
  `sample_size` rows (default 1,000, was 100) held out of the fit; PCA is fitted once per dimension on
  `max(1000, 2 * pca_dim)` of the other rows, and a dimension the corpus cannot fit is listed in `skipped`.
  Recall uses a fifth of the sample as queries. `autotune`'s PostgreSQL sweep also fits on rows it does not
  evaluate. The sweep is batched.
- **The planner selects on the declared target** (#356). `auto_compress` defaults to `recall@10 >= 0.90`;
  a ratio target is traded against recall@10; a cosine target still works, with a warning.
  `AutoCompressResult` gains `met_target`, `target`, `skipped`, `fit_overlaps_eval`. `tqp plan embeddings`
  chooses under a byte budget by the target's metric (it chose by cosine), reports `met_target`, fails
  (exit 1) when the recipe misses the target, and fails closed when the certificate preview raises.
- **SQL names and sizes** (#370). Table names and the id type reach SQL text in `TurboQuantPGVector` and
  the DuckDB helpers only if they read as plain identifiers and a column type. `tq_compress` refuses
  0 or more than 65,535 dimensions (they were truncated to u16). FORMATS.md documents the extension's
  `tqvector` storage, which is not TQE1.
- **Wire bounds** (#371). `distributed.serve` refuses requests whose `k`, `rerank`, `nprobe`, `workers` or
  `radius_scale` are out of bounds, and query arrays whose `.npy` header declares more than is allowed or
  present, before allocating; vLLM KV blobs are size-checked from each member's header before anything is
  decompressed. `run_autotune` raises instead of calling `sys.exit` and checks its table and column names.
  `tqp replay --help` says it runs the claims file's commands.

### 2026-12-21: red-team fixes, third batch (tracking issue #384)
- **The readers agree** (#368). FORMAT_SPEC now defines trailers (`id u8, payload_len u32, payload, 8-byte
  digest`, filling the code block after the codes): the Python, reference and Rust readers decode a record
  with whole trailers as if they were absent and reject stray bytes (the Python readers used to raise on any
  trailer). `format.pack` takes `trailers=`, and `format.read_trailers` returns them. All three readers reject
  a NaN or infinite norm, which `pack` refuses to write, and `pack` refuses codes of the wrong length. TQIX
  `meta` may not repeat a key (Python kept the last value, Rust the first), and array dtypes are the
  little-endian whitelist the Rust reader already used; writers convert to little-endian. The RFC says
  `tqp format migrate` is not implemented yet. Four more malformed files join the corpus.
- **GPU paths past their limits** (#357). `gpu_batch_rotate_quantize` launched one grid row per vector, so
  65,536 rows or more failed with `CUDA_ERROR_INVALID_VALUE`; it and `gpu_batch_quantize` now launch in
  chunks. The ADC, L2 and Hamming search kernels index the corpus with 64-bit offsets. `gpu_adc_search`
  refuses a quantizer that is not 3-bit and records written with other parameters (bits, dim, seed,
  rotation, codebook, code length), where it used to read garbage; its scores are documented as inner
  products with the unit query (a cosine only for unit-length stored vectors), and `GPUADCCorpus` keeps a
  corpus on the GPU for repeated queries instead of uploading it on every call.
- **Fused decode takes the model's attention** (#364). `TurboQuantKVCache.fused_decode` accepts `scale`
  (Gemma's `query_pre_attn_scalar ** -0.5`; `1/sqrt(head_dim)` stays the default), `softcap` (Gemma 2's
  logit soft-cap; the cold term is then reconstructed, still exact), and grouped-query attention: a query
  with a multiple of the cache's KV heads attends in Hugging Face's `repeat_kv` order. `fused_decode`,
  `fused_decode_pck` and `fused_decode_cuda` take `scale` too. Each is checked against decompress-then-attend.

### 2026-12-21: red-team fixes, fourth batch (tracking issue #384)
- **One reading of the model's attention geometry** (#362, #359). The new `turboquant_pro.rope_geometry`
  module reads it from the config. That covers the RoPE pair layout (`half` for Hugging Face/vLLM
  Llama, Qwen, Mistral, Gemma and Phi; `interleaved` for GPT-J), partial rotary (`partial_rotary_factor`,
  `rotary_dim`, `rotary_pct`), theta from `rope_theta` or transformers 5's `rope_parameters`, and
  `linear` and `llama3` RoPE scaling. Other scaling types are logged as not modelled. `rope.py`'s bit
  allocation used GPT-J pairs while `PerChannelKV`'s DC-channel mask used rotate-half, so the
  RoPE-aware presets boosted the wrong channels on Hugging Face models. Both now use the shared module,
  as do the `"bias"` zero-point and `rope_aware_k`. `rope_aware_k` used to protect Phi-2's unrotated
  channels. The rotation is tested against transformers' own Llama (plain and Llama 3.1-scaled) and
  GPT-J code.
- `AutoConfig.from_dict` reads multimodal configs from their `text_config` and logs the fields it has to
  default. It refuses multi-head latent attention and key/value head sizes that differ. It records
  sliding-window, hybrid and chunked layers in `layer_problems`. `TurboQuantCache(config=...)` and
  `enable_turboquant_cache` refuse such models by name, and the cache refuses keys and values of
  different shapes; DeepSeek-shaped K/V used to crash in `torch.cat`. The registry adds Llama 3.1 8B,
  Qwen3 8B and Phi-2, and gives Gemma 2 and Mistral 7B v0.1 their 4096-token sliding windows. All of
  these values come from the published `config.json` files. `quantize_weight_rows` refuses `bits=1`,
  which divided by zero.
- **Key outliers now narrow the range** (#363). `PerChannelKV` fitted each channel's scale, mean and
  range on the whole block, outliers included, and only overwrote the outliers at decode. The other 98%
  got the codes they would have had without outlier handling, at about one extra bit per element. The dense
  range and mean now come from the inliers, as in KVQuant, for every codebook (asym-NF4, NF4, uniform,
  quantile). The flat outlier index widens to int64 past 2^31 elements per block. `estimate_memory` (and so
  `AutoConfig.summary` and `kv_plan.json`) costs what `build_cache` stores: per-channel key metadata per
  block, outliers at 6 bytes each, and the hot window in the model's dtype, following the cache's flush
  cycle. A test holds the estimate to within 10% of `memory_stats()`.
- **A stale or missing ADC kernel is no longer silent** (#374, in part). The compiled kernel is built in the
  package directory, outside pip's record, so it can outlive an upgrade. `_adc.load()` now refuses a kernel
  whose `VERSION` is not this release's and says why. A search that asked for the kernel and ran on the
  numpy reference warns once per process and reason (`KernelFallbackWarning`). The README no longer says
  `[fast]` installs the kernel: it installs pybind11, and `python -m turboquant_pro._adc` builds the kernel
  (Linux g++). Shipping the kernel in wheels is still open.
- **What the KV benchmarks measured is now stated next to what ships** (#365, docs). The README and
  `TurboQuantCache` say the LongBench key numbers came from a different configuration (32-token groups,
  4 fp16 sink tokens, a 128-token hot window, uniform 4-bit values, prefill quantized once) than
  `robust()` ships, and that the shipped one has not been measured end to end against fp16.
  `RESULTS_lb_keys_4bit.md` notes that its harness's 1-token decode blocks were stored as fp16 in the
  per-channel arm.
- **The weight pipeline says what it covers** (#366). `encode_model` and `apply_packed` refuse a model
  whose decoder has linear weights outside the Llama-style projections (fused `qkv_proj` or
  `gate_up_proj`, mixture-of-experts experts, latent attention, GPT-2's `Conv1D`), instead of leaving
  them in full precision silently. A Phi-3 model, with its fused projections, is refused, for example.
  `allow_partial=True` opts in, and `weight_codec.coverage(model)` reports the fraction and the modules.
  Decoder layers are also found inside multimodal wrappers (`model.language_model.layers` and two other
  paths), and a model without any is refused by name instead of an `AttributeError`. TQPW files record a
  `base_fingerprint` of the planned matrices (SHA-256 over their bfloat16 bytes, specified in
  `PACKED_WEIGHTS_SPEC.md`), and `tqp plan decode-weights` refuses a checkpoint that does not match it,
  such as a fine-tune of the same shape. Older files decode with a warning. `ModelCompressor`'s per-head
  analysis now splits `k_proj` and `v_proj` by `head_dim`, so GQA heads are not miscounted, and no
  longer splits `o_proj`, whose output mixes every head.
- **Byte counts, memory and stale claims** (#377). The README says what the 100 B/vec example holds:
  100 B counted, 136 B in RAM (3-bit codes in 4-bit slots, two norms), and a default `TQEIndex` file
  larger than the input `.npy` because it keeps the float32 originals for rerank (3,248 against 3,072
  B/vec at 768-d; 176 with `keep_originals=False`). `PCAMatryoshka.fit` on more than 2^26 elements
  accumulates its float64 mean and covariance over row blocks instead of copying the whole input to
  float64 (16 GB for 1M x 1024). Smaller inputs are fitted as before. Two docs that still said "beats
  RaBitQ" now point to the preregistered verdict (MIXED). `examples/basic_usage.py` uses per-channel
  keys and checks the attention softmax (KL, top-k) instead of reconstruction cosine. `tqp query`
  calibrates recall against the index's own metric, and `ORDER BY DOT` matches an inner-product index.
  New extras: `[hf]` (torch, transformers, accelerate), `[console]` (psutil, matplotlib) and `[redis]`.
  `[all]` skips CuPy on macOS and adds duckdb, pyarrow, transformers, accelerate, psutil, matplotlib
  and redis. Optional-dependency errors name the extra to install.
- **CI on Windows and macOS, and the gaps it was hiding** (#376). A new lane runs the numpy-only
  suite on Windows and macOS, and the main matrix adds Python 3.13. Two sharded-index tests were
  xfailed on Windows. Behind them was a real bug: `build_ivf` kept the memory-mapped routing table
  of the previous build. Windows refuses to replace a mapped file, and on every OS an index rebuilt
  in place went on routing by the old table: an `IndexError`, or probes sent to the wrong shards.
  `build_ivf` and `close()` now release it, and the xfails are gone. Plugin, consumer and
  read-operator discovery called `entry_points(group=...)`, which Python 3.9 lacks. The
  `TypeError` was swallowed, so 3.9 found no plugins. Discovery now uses the 3.9 form there.
  `recommend_kv_key_quantizer` ran the probe on attention logits whatever `consumer` it was
  given, while its verdict named that consumer. It now runs on the declared one. The autotune
  Pareto front was walked from the least compressed config. It kept configs that another
  config beat on both compression and recall. `list_tools()` takes its defaults from the
  function signatures: the advertised `sample_size` default was 200 against the real 1000, and
  the shipped manifest offered a `.npy` path the function cannot take. The manifest is
  regenerated. New tests cover the agent tools, autotune and the `turboquant-pro` console
  script, and add Hypothesis properties for the bit-stream, row and block layouts and the exact
  search contract (`hypothesis` joins `[dev]`). The `plan embeddings` test now requires the
  exit code to match the plan's verdict.
- **Import cost and API surface** (#375, in part). `TurboQuantCache`, `TurboQuantFAISS` and the GPU
  search functions now load on first use. Importing `hf_cache` brought in torch and transformers,
  5.2 of the 6.0 s `import turboquant_pro` took where they are installed (measured with
  `-X importtime`). Every `tqp` command paid it. With torch, transformers and CuPy installed, the
  import now takes 1.05 s instead of 5.2 s. An integration that cannot import raises an
  `AttributeError` chained from the `ImportError` when its name is used, instead of the name being
  silently absent, and they leave `__all__`. `TQEIndex.search(exact=True)` warns
  `DeprecationWarning` (use `mode="exact"`), the first entry in a new deprecations table.
  `api-stability.md` gives the current PyPI release and lists the vLLM V1 connector, read operators,
  observer contracts, the control plane, feasibility, STRATA, `tqp query`, console and telemetry as
  Experimental. The package ships `py.typed`. Later the same day CuPy went the same way: `core`,
  `cuda_kernels`, `hardware`, `pgvector` and `volta_kernels` take it from `turboquant_pro._cupy`,
  which imports it the first time a GPU path reads one of its attributes. Measured on Atlas with
  torch 2.11, transformers 5.5 and CuPy 13.6 installed: `import turboquant_pro` took 1.08-1.13 s
  before that change and 0.22-0.32 s after (three runs each, `-X importtime`), and CuPy is no
  longer loaded. Still open: there is no `experimental` namespace, and the console still ships in
  the core wheel.
- **Which version pip installs** (#372, docs). The README, the user guide and `api-stability.md` now say
  that `pip install turboquant-pro` gives 1.9.1, that the 2.0 pre-releases need `--pre`, and that the
  docs follow master. Before, they named 1.8.0, 1.9.0 and 2.0.0a3 as current. Cutting a release from
  master is the owner's step and is still open.
- **Sharded IVF search returned deleted rows** (#380, in part). `_ivf_scan_shards` scored the posting
  lists without reading the shards' tombstones. A row deleted from a shard kept coming back from
  `search(nprobe=...)`, while the flat path skipped it. It now skips deleted rows. Filtered search, IVF
  add/delete/save and delete cost that does not grow with tombstones remain open.

### 2026-11-28: `tqp plan leakage` reads its verdict against a noise floor
- The holder is estimated from a sample, and an estimated holder always shows a little information. The first
  version applied the exact-model threshold (1e-6 bits) anyway, and called a holder whose rows had been shuffled
  (one that knows nothing) a `TRADEOFF`. The command now fits that shuffled holder to the same rows as a control
  (`leakage.noise_floor`; only the least-leaking design is solved again) and reports it. `TRADEOFF` needs both the
  excess leakage and the rate premium above `--noise-factor` (default 10) times the floor; otherwise the verdict
  is the new `WITHIN_NOISE`. `tradeoff_report` without a floor keeps the exact-model rule.
- Found on real data (exploratory, not preregistered): source text-embedding-3-large and holder ada-002 on 60,000
  id-paired DBpedia entities, top-10 cosine retrieval weight, `--pca 512`. The consumer-only design leaks 1.7 to
  4.3 bits per vector more than the least-leaking one; the shuffled control shows 0.003 to 0.009 bits. On the
  way: the two DBpedia files on Atlas are not row-paired. They hold the same entities in different orders, so
  they were paired by `_id`.
- Tests: an informative holder gives `TRADEOFF`, an independent one `WITHIN_NOISE`, and an I0 check that the
  exact-model rule calls the independent one a trade-off.

### 2026-11-28: the rate-leakage-distortion series, in the planner
Five planning tools from geometric-observation's rate-leakage-distortion papers and the T1 notes. Every number is a
model quantity with its statement cited; none is a codec measurement, and each says so in its report.
- **`turboquant_pro/learning_price.py`, `tqp observer price`, `tqp observer probes`** (T1 note, v4.1). A read
  operator averaged over samples (`attention_analytic`'s probed keys, a retrieval consumer's queries, a blind
  recovery) gets Lemma 1's confidence band and its learning price, `(p/2) log2((1+eps+)/(1-eps-))` bits per vector.
  The verdict is `CERTIFIED`, `REFUTED` or `NO_CERTIFICATE`. `REFUTED` is a level-`delta` test: some sample is
  impossible under the declared `nu+` on the band's event. A declared constant is never replaced by the observed
  spread. A rank-deficient weight gets no certificate: the note's lower-rank remark needs the sandwich (A1), which
  a sample cannot supply. Samples declare their kind. For a linear consumer's weight terms (queries) the price is
  a regret bound (Proposition 12). For read metrics at points it is the learning part of Corollary 8's gap, and
  `LearnedWeight.gap` computes the whole gap. Also: Corollary 3's probe counts, Proposition 2's finite-difference
  error, Proposition 4's calibration message, a `delta` split across a contract's consumers, and the moving-kernel
  addendum's diagnostic (`kernel_geometry`: `q = rank Q` against per-sample ranks and a lower bound on the
  `(q - k)/2` coefficient). At head dimension 128 the default 32 probed keys leave a learning part of 281 bits per
  vector, even at `nu+ = 1` (`docs/DESIGN_learning_price.md`, section 4). An independent review of the code
  against the papers found an overreach in the first draft's lower-rank pricing, which has been removed, and
  narrowed several statements of scope.
- **`AttentionAnalyticReadOperator.point_factors`** and `read_operators.point_factors`: a provider whose operator
  averages sampled points can expose the samples. The attention operator is unchanged bit for bit (tested).
- **`turboquant_pro/leakage.py`, `tqp plan leakage`** (paper I). Rate against leakage to a holder that already
  observes something correlated (`S = H T + U`, fitted from row-paired samples): tilted water-filling (Theorem 7)
  by Proposition 11's monotone iteration, over blocks that share one water level. Reports the frontier, the
  consumer-only design's excess leakage, the least-leaking design's rate premium, their turning, and
  `TRADEOFF` or `NO_TRADEOFF`. `--pca K` gives exact, achievable restricted designs. `linear_leakage` is a
  labelled proxy for a real code.
- **`tqp plan strata`** (paper III, Corollary 6 and Proposition 23): what per-stratum codes under one water level
  save over a pooled code, which is never negative, with each stratum's rate and the label entropy.
  **`tqp plan sequence`** (paper II, Theorem 4): what coding a vector sequence (a KV cache along its tokens)
  frequency by frequency saves over coding each vector alone. This is the target for issue #22.
- Tests: `tests/test_learning_price.py` (38) and `tests/test_leakage.py` (40). They check the papers' printed
  numbers, with I0 self-tests for the coverage check and the optimality check. Run on Atlas under Python 3.12 with
  numpy 2.5.5 and under Python 3.9 with numpy 1.21.6.

### 2026-11-26: `tqp monitor --observer` and `--certificate` (issue #173, phase 2)
- `tqp monitor` takes `--observer CONTRACT` and `--certificate CERT`. The contract is validated first (exit 2, nothing
  reported, if it does not validate or cannot be read). The json and text reports gain an `observer` section with the
  contract's name, hash, declared floor and declared `worst_stratum_minimum`, and **`floor_enforced: false` with a
  note**: the monitor measures cosine between original and reconstructed vectors, the contract's floor is on the
  consumer's own metric (for example recall@10), so the floor is reported, not enforced.
- With `--certificate` (one with a `validity` section) the monitor checks it against the contract and the coverage of
  the current window and reports `certificate` (status, reason, action); a STALE certificate exits 1, as an unhealthy
  window already did. Without either flag the output is unchanged.
- Tests: `tests/test_monitor_observer.py`.

### 2026-11-26: a TQE1 record refuses a seed it cannot store
- `format.pack` used to store `seed & 0xFFFFFFFF`, so a quantizer built with a seed of 2^32 or more wrote records
  whose stored seed differed from the one its rotation was drawn with, and they decoded to different vectors
  without an error. It now raises `ValueError` for a seed outside `0 … 2^32 − 1` (also for an explicit `seed=`
  override and in `pack_batch`). Quantizers in memory still accept any non-negative seed.

### 2026-11-26: rotations come from a frozen generator; the TQE1 spec says how (issue #343)
- **`turboquant_pro/frozen_rng.py`** reproduces, bit for bit, the `np.random.default_rng(seed)` draws that TQE1
  rotations are built from (SeedSequence, PCG64, NumPy's ziggurat normal with NumPy's tables, the sign choice and
  the permutation), and `TurboQuantPGVector` now draws from it. **Every stored record decodes exactly as before**,
  but decoding no longer depends on NumPy keeping its `Generator` streams, which NumPy's policy (NEP 19) does not
  promise. The streams are measured identical in NumPy 1.21.6, 1.26.4, 2.0.2, 2.2.6, 2.4.6 and 2.5.5.
- `contrib/tqe1_reader.py` holds a verbatim copy of the generator (checked by `tests/test_frozen_rng.py`), so the
  single-file reader no longer depends on `numpy.random` either.
- **Spec (`docs/FORMAT_SPEC.md`):** a normative "Rotation derivation" section; `codelen` corrected to whole packing
  groups (`ceil(dim / 8) * 3` at 3 bits, not `ceil(dim * bits / 8)`); "Conformance" now states that dense `qr`
  decodes to within `4 · 2^-23 · norm` per coordinate (its Q depends on the BLAS), and the other rotations bit for
  bit.
- **TQIX (`index_file.read_directory`, `docs/FORMATS.md`):** a directory that repeats a section name, or holds a
  name that is not UTF-8, is now `IndexCorruptionError` on read (the last duplicate used to win silently); the
  policy for `reserved`, `flags` and the version is written down.
- `tests/golden/tqe1/generate.py` no longer calls a writer byte difference a format break outright: on another
  BLAS the norm and the dense `qr` codes can round differently.
- Cost, measured on Atlas: a 4096-dimension dense rotation builds in 5.61 s instead of 5.24 s (+7%); its
  4096 x 4096 normals take 0.69 s against NumPy's 0.27 s, and the rest is the QR. Long raw 64-bit streams come
  from NumPy's PCG64 bit generator set to the frozen generator's state, used only after its outputs are checked
  against the frozen PCG64; without it that step is about ten times slower and gives the same bits.

### 2026-11-26: a standalone Rust reader for TQE1 and TQIX (issue #166)
- **`rust/tqformat`**, a read-only, dependency-free Rust reader: TQE1 records v1 to v3 (parse, unpack, decode with
  the rotation regenerated from the seed) and TQIX containers (every section CRC-checked) with the index layer on
  top (`meta`, typed arrays, unpacked v3 codes, ids, tombstones). Unknown versions and corrupt input are typed
  errors. A `tqread` command inspects and decodes files.
- **Decoding matches the Python decoder bit for bit for the `hadamard` rotation and for `qr` above 4096
  dimensions** (0 differing values over 92,480), and to rounding for dense `qr` (at most 0.4 x float32 epsilon x
  norm against NumPy 2.5.5 with OpenBLAS), whose Q comes from LAPACK and cannot be reproduced exactly by any
  implementation.
- **Findings about the specs, no stored byte changes** (`rust/tqformat/FINDINGS.md`): the spec does not say how a
  rotation is derived from its seed (NumPy's `default_rng` streams, which the reader ports); dense `qr` decodes
  identically across machines only to rounding, while the spec asks for bit-identical reconstruction; NumPy allows
  itself to change those streams in feature releases (unchanged from 1.26.4 to 2.5.5 as measured); the `codelen`
  formula is wrong at 3 bits; the TQIX reader accepts duplicate section names.
- **CI:** `.github/workflows/rust-reader.yml` runs the reader's tests, the golden corpus, and a cross-language check
  in which Python writes a corpus (12 record cases, 4 indexes) and Rust reads it, on changes and weekly.

### 2026-10-07: large-dimension rotations spread energy; GPU path needs a device
- **`TurboQuantKV` with `head_dim > 4096` now uses a randomized Hadamard
  rotation** (`_TwoWindowHadamard`, any dimension, O(d log d)). The previous
  sign flip plus permutation leaves every coordinate's magnitude unchanged, so it
  spread no energy, although the docstring called it a "structured Hadamard". On
  inputs whose energy sits in a few coordinates (8 outlier channels, d = 8192,
  3 bits) relative squared error was 0.89 with the old path against 0.054 with a
  spreading rotation. Gaussian inputs were unaffected, which is why the
  Gaussian-only `test_large_head_dim` passed. KV caches are not persisted across
  versions, and real attention heads are at most a few hundred wide, so no stored
  data changes.
- **`TurboQuantPGVector(rotation="qr")` above 4096 dimensions is unchanged**, so
  stored TQE records and indexes decode exactly. It now logs a warning that this
  legacy branch spreads no energy and recommends `rotation="hadamard"` for new
  data. The docstring and module comment no longer call it Haar-random.
- **Docs only, no code change:** the `dim <= 4096` rotation is the Q factor of a
  Gaussian matrix's QR decomposition without a sign correction, so it is not
  exactly Haar-distributed. Measured relative squared error was the same either
  way (0.0444 against 0.0453 +/- 0.0034 over 20 seeds at d = 128), so the
  construction is kept for compatibility and only the comments are corrected.
- **`use_gpu=True` falls back to NumPy when no CUDA device is visible.** The
  check was `use_gpu and _HAS_CUPY`, so a machine with CuPy installed but no
  visible device (or `CUDA_VISIBLE_DEVICES=""`) failed with `cudaErrorNoDevice`.
  The new `cuda_kernels.cuda_device_available()` checks the device count. CI did
  not see this because its runners do not install CuPy.
- Tests: `tests/test_rotation_energy.py`, `tests/test_gpu_fallback.py`.

### 2026-10-03: the Part III-c results hold for the stored weights
- A check stated before measuring (`docs/CHECK_packed_weights_kl.md`, PASS)
  re-measured all six GPTQ arms on Qwen2.5-3B, Gemma-2-2B and Llama-3.1-8B, with
  the weights decoded from their `.tqpw` files. Storing moved mean KL by at most
  0.07%. All 24 registered comparisons and the four verdicts were unchanged. On
  Llama-3.1-8B, on its registered GPU class, the product encoder
  (`weight_codec.encode_model`) reproduced every registered arm bit for bit.
  Data: `benchmarks/weight_observer/results/codec/<model>/packed/`, score:
  `results/codec/packed_check.json`.

### 2026-10-02: TQPW, the packed storage format for weight plans
- **`tqp plan encode-weights` now writes `weights.tqpw`**
  (`tqp.packed_weights/1`, `docs/PACKED_WEIGHTS_SPEC.md`), the planned matrices
  in stored form. Each matrix's codes are packed at its own width (1 to 8 bits),
  and each group of 128 input columns gets a float16 `(lo, step)` grid. The
  payload is exactly the plan's `stored_bits`, and a plan whose count disagrees
  with the model is refused. The container is TQIX's, under the magic `TQPW`,
  with a CRC32 per section. A weight decodes as the float32 `r * step + lo`.
  That is one rounding of an exact value, so every reader gets the same bits.
- **`tqp plan decode-weights`** rebuilds a runnable HF model from the base
  checkpoint and a `.tqpw`. `encode-weights --save-model` does the same in one
  step. Saving the dequantized model is no longer the default.
- The codec returns its codes and float32 grid (`gptq_stack(..., codes=True)`,
  `rtn(..., codes=True)`) without changing its output, and the stored codes are
  exactly those. The float16 grid moves each decoded weight by a small fraction
  of its step. The manifest records how far (`grid_rounding`). The Part III-c
  KL results were measured on the codec's output, not on the decoded weights.
- Conformance: a golden file covering widths 2, 3, 4, 5, 6 and 8, and a
  dependency-free reader written from the spec (`contrib/tqpw_reader.py`).
  `index_file` container functions take a `magic`.

### 2026-10-01: weight plans encode with GPTQ
- **`tqp plan weights --codec {gptq,rtn}`** (default `gptq`) records the
  encoder in the plan (`codec`, an optional field of `tqp.weight_plan/1`; older
  plans still validate). Planning is unchanged. Part III-c found that one
  diagonal-Fisher cost table serves GPTQ as well as a GPTQ-specific one (C3
  failed), so per-codec tables are not shipped.
- **`tqp plan encode-weights`** writes a plan into a Hugging Face causal LM with
  `turboquant_pro.weight_codec`. That module is the registered harness GPTQ
  ported line for line, and a test checks it against the harness bit for bit.
  The output is dequantized weights plus a `weight_encoding.json` manifest;
  packing is not included.
- At matched stored bytes, the Fisher-planned GPTQ path beat uniform-width AWQ
  by 31% to 71% in KL on Qwen2.5-3B, Gemma-2-2B and Llama-3.1-8B on WikiText-2
  (C1b; `benchmarks/RESULTS_weights_codec_allocation.md`, `docs/WEIGHT_PLANS.md`).

### 2026-10-01 — the codebook is named, and a Lloyd-Max one exists
- **Correction: the 3- and 4-bit tables were not Lloyd-Max.** The comments and
  FORMAT_SPEC called the scalar tables the Lloyd-Max quantizer for N(0, 1). At 3
  and 4 bits they are not: N(0, 1) mean-square error 0.045556 vs 0.034548 at 3
  bits (32% higher) and 0.010803 vs 0.009501 at 4 bits (14% higher), the same on
  rotated unit vectors at d=128. The 2-bit table agrees to the three decimals it
  carries. The tables are format-defining, so they are **not** changed: they are
  now the `legacy` codebook, frozen by test, and the spec lists them by value.
  Existing TQE records, indexes, and pgvector data decode exactly as before.
- **`codebook="lloyd-max"`** on `TurboQuantPGVector`, `TurboQuantKV`,
  `PCAMatryoshka.with_quantizer`, `TQEIndex.create`, `ShardedIndex.create*`, and
  `tqp index create --codebook`: the exact Lloyd-Max table
  (`turboquant_pro/codebooks.py`), about 24% / 12% less reconstruction MSE at 3 /
  4 bits at the same size. Opt-in; `legacy` stays the default.
- **Declared wherever codes are stored.** TQE1 **version 3** (22-byte header,
  a `codebook` byte after `rotation`) is written only for a non-legacy codebook;
  persisted indexes with one are TQIX **version 4** with `quant.codebook` in the
  metadata. Readers that predate them refuse such files instead of decoding
  against the wrong table. Decoding a record with a quantizer of another
  codebook raises, as a rotation mismatch already did. The single-file reader
  `contrib/tqe1_reader.py` reads v3, and the golden corpus gains three v3 files;
  its generator now verifies existing files byte-for-byte instead of rewriting
  them.
- The Postgres extension (`pgext/`) keeps its own frozen tables, whose 4-bit
  table differs from the Python one; its comments now say so. Codebook selection
  there is a separate change.

### 2026-09-29 — policies and capabilities name their scorer
- **An adaptive rerank policy is bound to its first-stage scorer** (#175).
  `calibrate(..., mode=)` records the scorer the band was calibrated on, and
  `search` refuses a policy whose scorer differs from the one it would run.
  Before this the index fingerprint dropped the kernel flag, so a band
  calibrated on SIMD scores was accepted on an install that scans with the
  float reference, and the reverse; the conformal guarantee does not transfer
  between them. Policy schema version 2; a version 1 policy is refused with the
  instruction to recalibrate.
- **`tqp capabilities` states the scorer its certificates cover** (#178,
  `scorer_scope`): certified on the float reference; covered are
  `mode="exact"` and `mode="fast"` with an exact rerank; not covered is the SIMD
  kernel's single-stage ranking. A scorer change is scope, not expiry, so #177
  does not mark a certificate STALE for it (`DESIGN_certificate_expiry.md`).

### 2026-09-29 — the scorer is named, not inferred (review of the fast ADC)
- **`mode="exact" | "fast"` on every search that can use the kernel**
  (`TQEIndex`, `ADCIndex`, `IVFIndex`, `ShardedIndex`). `"exact"` is the float
  reference, bit for bit the same in RAM, memory-mapped and blocked; `"fast"`
  (the default, today's behaviour) is the compiled kernel where it can run.
  Storage and deployment no longer choose the scorer silently: when `"fast"`
  falls back to the reference, the search says why. `exact=True` stays, as the
  older spelling of `mode="exact"`; `exact=True` with `mode="fast"` raises.
- **Every search records its scorer provenance** in `last_scorer` and in its
  trace (`scorer`): the mode asked for, the first-stage scorer that ran
  (`exact-float`, `kernel-uint8-lut` or `kernel-float-lut`) with its semantics
  (reference or approximate) and the kernel's version, ISA and table
  parameters, the rerank width and basis, and any fallback reason.
  `TQEIndex.scorer(mode)` answers before searching. New module
  `turboquant_pro.scorer`.
- **`tqp certify --environment` stamps `scorers`**: the reference, what
  `mode="fast"` runs on this installation, and the kernel's parameters.
- **Kernel v4** reports whether the AVX2 path was compiled in (`SIMD`). No scan
  changed.
- **One contract across the docs.** `docs/DESIGN_fast_adc.md` opens with the
  three scorers (exact ADC, SIMD ADC, SIMD + exact rerank) and what each
  promises; its old "identical recall" criterion, its recall-vs-reference = 1.0
  validation step and "the kernel preserves recall exactly" are restated
  against what the tests pin. The M3-final headline is stated as the tested
  operating point (100k LaBSE: about 32x storage, 0.9995 recall@10 after exact
  rerank, about 3.8k QPS) with what it does not show beside it (linear scan,
  the strongest recall is reranked, codes-only bytes, one size and machine),
  not as "the trilemma is broken". README, claims ledger and
  `COMPREHENSIVE_ANALYSIS.md` follow.

### 2026-09-24 — embedding codecs for the planner (#172, step 1)
- **The planner can plan a retrieval workload.** The plugin registry held no
  codec for the `embedding` target, so a retrieval plan could only abstain.
  `turboquant_pro.embedding_codecs` registers `tq_embedding` (PCA + TurboQuant
  scalar codes), `faiss_pq`, `faiss_opq` and `faiss_rabitq` (flat, `qb = 0`),
  each with the RaBitQ public campaign's configuration and stored-byte
  accounting. faiss stays optional: without it those three are recorded as
  `unsupported`, with the reason.
- **Shared structures are not charged per vector.** `container_bytes` reports
  anything under a container's `shared` attribute as `shared_bytes`, outside
  `total_bytes`, the campaign's rule for PCA bases, codebooks and rotations.
- **A codec can declare its design space and a byte prior.**
  `capabilities()["configs"]` lists configurations beyond a bit width, and
  `capabilities()["bytes_per_vector"]` lets the planner prune a configuration
  against a byte budget before compressing anything. `WorkloadSpec
  (candidate_configs=...)` pins the space when a caller must search an exact
  grid.
- **A codec's own search.** When a codec has `search(container, queries, n)`,
  the retrieval consumer ranks candidates with it; RaBitQ's estimator is not
  the inner product with its decoded vectors. `topk_*` consumers gain
  `rerank=r`, exact rescoring of the top `k·r` (the campaign's rr5 is
  `rerank=5`).
- The PQ / OPQ adapters turn off faiss's polysemous training, which
  `index_factory` enables for `PQ{m}x8`: it permutes code ids only (ADC scores
  are identical, tested) and costs seconds per sub-quantizer at any sample size.

### 2026-09-22 — inner-product scoring for the ADC scan
- **`ADCIndex(pipeline, metric="inner_product")`** scores `q . recon`, with the
  query as given and the reconstruction in the input space. Cosine discards
  the query's and the row's magnitudes, which is wrong for a
  maximum-inner-product consumer and for queries and rows that pass through
  different linear maps (the two-map consumer basis of
  `docs/PREREG_consumer_basis.md`, whose maps do not preserve norms). No new
  stored bytes: the three metrics are three functions of `q . recon` and
  `||recon||`, all in `score_block`. The compiled kernel scans inner product
  as the cosine scan with a unit denominator, so there is no second kernel and
  the pruned scan's bound stays valid. `TQEIndex`, `ShardedIndex` and
  `tqp index create --metric inner_product` accept it.
- **`turboquant_pro.metrics`** defines the three metrics once (`METRICS`,
  `check_metric`, `exact_scores`). The consumer registry, and every exact
  rerank, now import that one definition instead of each writing its own.
- **Exact rerank orders by the index's metric everywhere.** `ADCIndex.search`
  and `IVFIndex.search` reranked by raw dot product whatever the metric, which
  reorders a cosine or l2 index whose rows are not unit norm; they now match
  `TQEIndex` and the cold-tier rerank. Unit-norm corpora are unaffected.
- **`IVFIndex.search(nprobe=None)` refuses a non-cosine index.** The adaptive
  stop compares a bound on the cosine with the incumbent score, which is
  meaningful only when the score is a cosine. IVF's builders create cosine
  indexes only, so no existing caller changes; a fixed `nprobe` still works.
- Tests (`tests/test_adc_inner_product.py`): the scan equals
  `q @ decompress(compress(x)).T` to 1e-5 of the score scale (measured 3.4e-7)
  across whiten and rotation; linearity in the query; inner-product
  neighbours recovered where cosine cannot (recall 0.90 vs 0.19 on data built
  so the orders disagree); metric-exact rerank on every rerank path; and a
  kernel error bound derived from the kernel's own table rounding,
  `|kernel - exact| <= cnorm * d * scale / 2`, in place of the cosine
  contract's 5%-of-spread rule, which does not transfer because under inner
  product the error scales with each row's norm.

### 2026-09-18 — workload-learned observers (issue #180)
- **`turboquant_pro.workload`** and **`tqp observer learn`** — write the
  contract the traffic performed rather than the one someone remembers. Reads
  a JSON Lines request trace, weights consumers by frequency (a configuration
  is part of a reader's identity, so one metric at two values of `k` is two
  readers), and writes a contract that goes through the same validation as a
  hand-written one. It abstains on a reader seen fewer than `--min-count`
  times, listing it with its count rather than dropping it; reports a metric
  the registry does not know by name and never maps it onto a neighbour; and
  records the request count, timestamp span and retained share of traffic in
  the contract's source block, so a contract learned from an hour is not
  mistaken for one learned from a month. Exits 1 when nothing clears the
  threshold rather than inventing a contract.

### 2026-09-18 — pipeline certificate composition (issue #182)
- **`turboquant_pro.composition`** and **`tqp compose`** — certify the chain,
  not the stage. The chain check is exact: each stage's certificate records
  the hashes of the arrays it was issued over, so a chain is well formed only
  when each stage's output hash is the next stage's input hash, and one that
  does not connect is refused rather than composed over. The distortion
  composes because kappa is a ratio of distances and bi-Lipschitz constants
  multiply; the chain's floor is the corpus's own inversion at the product, so
  a source sample is required. A composition of the default trimmed kappas is
  reported as conditional and never called unconditional; the strict
  constants, which do compose without assumption, are declared with a flag.

### 2026-09-18 — certified capability discovery (issue #178)
- **`turboquant_pro.capabilities`** and **`tqp capabilities`** — what a
  representation is currently certified to be used for, in three lists:
  certified, conditional, not certified. It reads the certificates that are
  about this artifact (matched by the input hash each recorded, so a
  capability list cannot be borrowed from another corpus), checks each one's
  validity against a current sample (#177), and reports an observer contract
  with no certificate as not certified with the command that would add it.
  Without a sample every passing certificate is conditional rather than
  certified, because an unchecked certificate is not a promise.

### 2026-09-18 — the cross-observer compatibility matrix (issue #179)
- **`turboquant_pro.refinement.compatibility_matrix`** and **`tqp plan compat`**
  — is a code built for one reader safe for the others? For each observer it
  allocates the code that observer would choose at a common byte budget, then
  reads that code with every observer's operator and reports the reader's
  distortion and the ratio against its own code. A pair is safe under a stated
  1.25, and the command exits 1 when any pair is not, so it gates. Readers on
  disjoint subspaces are unsafe both ways; a code allocated against a reader
  that reads everything serves a narrower reader safely while the reverse does
  not, which is the asymmetry a single-number quality of a code cannot show.

### 2026-09-18 — `tqp feasibility`: should this be compressed at all (issue #176, phase 1)
- **`turboquant_pro.feasibility`** and **`tqp feasibility`** — the questions
  that come before *which codec*, from one pass over a sample. Through a
  declared observer's read operator: the observable signal and its rank, the
  source dimensions the consumer never reads, the sensitivity lying where the
  corpus does not vary (Observation Theory's omission floor, measured), the
  distortion floor of the widest width, and the fewest bytes per vector
  reaching a declared distortion. INFEASIBLE when the consumer's sensitivity
  is mostly supported by directions this corpus does not vary along, when no
  allocation of the widths reaches the target, or when the rank certificate's
  own inversion says no compressed code certifies the tau floor; ABSTAIN when
  an estimated operator cannot identify enough of the source; PASS otherwise.
  A recall target is refused rather than converted: no distribution-free
  relation turns one into a distortion. `docs/DESIGN_feasibility.md`.

### 2026-09-18 — certificates expire (issue #177, phase 1)
- **`turboquant_pro.validity`** and the certificate's additive **`validity`**
  section (`tqp certify --validity`, implied by `--observer` and
  `--reference`): what the certificate depends on, recorded at issue. The
  observer and reference it was issued for, a sketch of the reference
  operator (its top eigenvectors and the trace they carry), the certified
  sample's per-channel moments, and the thresholds. **`tqp verify --data
  SAMPLE [--queries Q]`** rebuilds the observer's operator on the sample and
  measures its overlap with the certified read subspace, and the sample's
  divergence from the recorded moments; the report gains `applicable` beside
  `verified` and a status: VALID, STALE with a reason and an action (REPLAN
  when the observer changed, RECERTIFY when the data or inputs did), or
  UNCHECKED. A flat operator's sketch carries little of its trace and the
  overlap check says so instead of testing arbitrary directions. Strata
  coverage and the monitor are phase 2 (`docs/DESIGN_certificate_expiry.md`).

### 2026-09-18 — the successive-refinement report (issue #174, phase 1)
- **`turboquant_pro.refinement`** and **`tqp plan refine`** — can two observers
  share a progressive code? From a corpus sample and two contracts, each
  observer's read operator (a `read_operator` consumer's provider, or `E[q qᵀ]`
  over the queries for a retrieval consumer) and byte budget, the report
  predicts from the Lloyd-Max distortion table the bytes of each observer
  alone, of the base plus a refinement layer in the base's basis, of one flat
  code meeting both, and of two separate codes; the refinement tax, the
  operator overlap, and a verdict (progressive representation, or separate
  representations, each with its reason). Identical readers layer at no tax,
  readers on disjoint coordinate blocks layer at no tax, a reader on a rotated
  subspace is told to keep its own code. A prediction, not a measurement: the
  layered container and its measurement are the next phases in
  `docs/DESIGN_progressive_codes.md`.

### 2026-09-18 — observer contracts (issue #173, the first of the Observation Theory family #183)
- **`turboquant_pro.observer`** — the observer as an artifact. An
  `ObserverContract` (`tqp-observer/1`, schema
  `turboquant_pro/schemas/observer_contract.schema.json`) declares who reads a
  representation: registered consumer metrics with weights, a `read_operator`
  consumer naming a registered provider, the population (area map,
  calibration hash), requirements (a floor with confidence, a worst-stratum
  minimum), budget and fallback. Content-addressed by the sha256 of its
  canonical JSON form, the area map's convention: key order, whitespace and
  YAML-versus-JSON do not change it, any declared value does. Validation runs
  the shipped schema when `jsonschema` is installed and the same rules in
  plain Python otherwise, then the registries; a contract naming an unknown
  consumer is refused, as the planner abstains on one.
- **`tqp observer validate|show|hash|init`**, and `--observer CONTRACT` on
  `tqp plan run` (its target, primary consumer, floor and budget replace the
  flags; the plan record gains an `observer` section), `tqp certify` (the
  certificate gains the same additive section, `schema_version` stays 1) and
  `tqp verify` (fails when the certificate names no observer or a different
  hash). Both artifact schemas list the optional section.
- **Phase 1 scope.** The planner scores the primary consumer (largest weight)
  and the record says so; the weighted mixture, the monitor, refinement
  layers and expiry are #174 to #183. `docs/DESIGN_observer_contracts.md`.

### 2026-09-19 — a numpy-1 test bug that looked like a GPU bug, and the lane that would have caught it (issue #123)
- **Diagnosed.** Two tests were reported failing on a GPU node without cupy,
  and the suspicion was a GPU branch taken when CUDA is visible but cupy is
  not importable. Neither failing test touches GPU code. The real cause is
  numpy: `tests/test_cuda_search.py` read a packed word with
  `np.uint64_scalar >> python_int`, which under numpy 1.x value-based
  promotion has no safe common type and raises `TypeError: ufunc
  'right_shift' not supported`. NumPy 2's NEP 50 treats the Python int as
  weak and the same line works, so it passed or failed by numpy version and
  the GPU was a coincidence. `pack_binary` itself is fine: it shifts an array,
  which does not hit that rule.
- **Reproduced and fixed.** On numpy 1.21.6 / Python 3.10 master fails and the
  fix passes; the library is unchanged. A companion test asserts the
  documented way to read a packed word works under both promotion regimes.
- **`tests/test_kvquant_kivi.py`** loads its benchmark harness at module scope
  and the harness imports transformers, so a container with torch but without
  transformers failed to *collect* the module rather than skipping it, taking
  the run down with it. Guarded with an `importorskip`.
- **The real gap: no lane ever ran numpy 1.** `pyproject` asks for
  numpy>=1.21 and every lane installed whatever pip resolved, which is always
  the newest. A `numpy-range` job now pins the declared floor (1.21.6, on
  Python 3.10 because numpy 1.21 has no 3.12 wheel), the last 1.x (1.26.4)
  and the first 2.x (2.0.2), which brackets the promotion change. Sized from
  a measured matrix over eight versions from 1.26.0 to 2.5.3, all green at
  2023 passed and 0 failed.
### 2026-09-19 — the ADC kernel's accuracy contract, written down and tested (issue #171)
- **Diagnosed.** Four tests in the index and IVF suites failed on any machine
  that had built the kernel, and had for a long time. The cause is not tie
  ordering, as suspected: `TQEIndex.search` sends memory-mapped and blocked
  searches to the numpy exact-float scorer and in-RAM unblocked searches to
  the compiled kernel's uint8 lookup table, and the tests compared the two.
  With the kernel suppressed they agree bit for bit; with it present 33 of
  200 ids differ and none of the disagreeing scores are equal.
- **`TQEIndex.search(..., exact=True)`** forces the reference scorer. Use it
  when a run must be comparable to another whose storage layout you do not
  control: certificate anchors, claim replay, a recorded plan re-run.
  Previously that was available only as a side effect of passing `block`.
- **`tests/test_kernel_contract.py`** states the promise and tests it: exact
  searches are reproducible across RAM, memory-map and block size; with no
  kernel every path agrees bit for bit; and with a kernel its scores stay
  within 5% of the top-k score spread and it only reorders neighbours whose
  exact scores lie inside its own deviation. Measured worst case across six
  shapes was 2.3%.
- **The CI gap is closed.** The `adc-kernel` job ran only the kernel's own
  arithmetic replay, so nothing that consumes the kernel was ever tested in
  the configuration where it exists. It now runs the index, IVF and contract
  suites too. Full contract: `docs/DESIGN_fast_adc.md`.

## 2.0.0a3 (2026-09-18)

Third 2.0 pre-release, published from the `v2.0.0a3` tag. Everything from
here down to the 2.0.0a2 header is in this wheel, dated as it landed.
`tests/test_version_consistency.py` keeps this header, the README, and
`__version__` in agreement.

Known at release: with the compiled AVX2 kernel (`[fast]`), three tests in
`tests/test_index.py` fail on the order of tied neighbours between the kernel's
8-bit lookup table and the exact numpy path (same top-10 sets, adjacent pairs
swapped). They fail identically on 2.0.0a2's `master`; CI runs the numpy path.
Left as found, to be fixed by comparing sets where the scores tie.

### 2026-09-18 — the RaBitQ claim, scored on public data and rewritten to where it holds
- **`benchmarks/RESULTS_rabitq_public.md`** — the preregistered six-arm comparison
  (`docs/PREREG_rabitq_public.md`, registered `856c4cb`) scored by rule on 519 of
  540 cells: C1 *beats RaBitQ* **MIXED** (15 wins, 47 ties, 10 losses of 72 matched
  pairs at 5× rerank), C2 *ties OPQ* **MIXED** (6, 12, 4 of 22). Supplementary,
  reported beside and never substituted: the fixed kernel (`tqfix`, Amendment 2)
  ties every full-dimension loss and reaches C2 HOLDS; tq-pro's own residual IVF
  (`tq_ivf`, Amendment 3) reaches C1 MIXED 23/64/7 and C2 HOLDS. Generated from the
  scorer's verbatim reports (`benchmarks/rabitq_public/scoring/2026-09-18T1115/`)
  by `benchmarks/rabitq_public/write_results.py`.
- **Amendment 4** — 21 registered cells the sizing guard never admitted are recorded
  as not run; nothing rerun, resized or imputed. Nine baseline configurations are
  therefore absent from scoring; a missing baseline cannot manufacture a win.
- **The claim is rewritten**, by the preregistration's own section 5 rule for MIXED:
  ledger row `embedding_beats_rabitq_ties_opq` is now `reproducible` and reads
  "wins at the low-byte end on low-dimensional data, ties once the rerank saturates,
  and loses only where its own kernel wrapped or at one 132-byte Wikipedia point".
  The unscoped "beats RaBitQ" leaves the README, `CLAIMS.md`, `docs/claims.md`, the
  replay guide and the canonical notebook. The private-LaBSE headline row keeps its
  own measured text and its `reported` status.

### 2026-09-15 — the quantization control plane (P0 of issue #169)
- **`turboquant_pro.planner`** — a `CompressionPlanner` (alias
  `QuantizationControlPlane`) that answers *which codec, for this consumer, under
  this budget, and on what evidence*. A `WorkloadSpec` declares the artifact,
  consumer, budget and quality floor; `preflight` measures the data preconditions
  that change what is legal; candidates come from the **plugin registry** so a
  third-party codec competes on the same terms as an in-tree one; survivors are
  measured on the consumer's metric over a calibration split with successive
  halving; the frontier is kept under uncertainty; the winner is verified once on
  a held-out split. The output is a schema-validated record
  (`turboquant-pro/compression-plan`) carrying every candidate and the stage it
  left at, the machine-readable selection rule, evidence tagged by kind, and the
  runtime fallback.
- **`turboquant_pro.consumers`** — the third extension point, completing the pair
  of `plugins` (the codec) and `read_operators` (the operator it is judged
  against): the per-item measurement that stands in for the consumer. Ships
  retrieval top-k (`recall@k` against exact search), attention softmax (logit
  Spearman, softmax KL, top-k attended set), read-operator distortion
  (`delta^T P_C delta` per item, mean `tr(P_C Sigma_delta)`), and `declared`.
  Its own entry-point group, `turboquant_pro.consumers`.
- **The false clear is now attached to every candidate evaluation**, not only the
  winner's, and is scored on the *consumer's own items* — a cosine over corpus
  rows compared against a recall over queries is two populations, and the planner
  reports the diagnostic as unavailable rather than computing a misaligned one.
- **Abstention is a first-class outcome.** An unregistered consumer, a consumer
  defined for a different target, or a floor nothing reaches produces a plan whose
  `selected_codec` is `ABSTAIN` with the reason and the fallback intact. `tqp plan
  run` exits 1.
- **Quality is accepted on the bound, never the mean**: a percentile bootstrap
  over per-item scores, and the conservative end of the one-sided interval has to
  clear the declared floor.
- **`plugins.capabilities(q)`** — a new optional capability probe, in the same
  idiom as `affine_params` / `native_dtype`, letting a codec declare its bit
  widths so the planner does not have to guess a grid.
- **CLI:** `tqp plan run`, `tqp plan explain`, `tqp plan replay`, `tqp plan
  consumers`. The existing `tqp plan embeddings|kv` are unchanged.
- **Three bugs the detailed tests found, each a wrong answer waiting to happen.**
  Successive halving was cutting candidates that still cleared the floor, so
  under `min_cost` the cheapest acceptable codec was eliminated during the search
  before cost had been consulted; the floor is the bar and quality above it is a
  tiebreak, so a floor-clearing candidate is never cut early now. A consumer
  config key called `name` collided with the registry's own parameter (`declared`
  has one, for the metric's label), so the lookup name is **positional-only** in
  both `create_consumer` and `plugins.create` — a positional caller is
  unaffected. And preflight's spectrum was computed over non-finite rows,
  returning NaN and a numpy warning on exactly the data that most needs a
  preflight; those rows are now excluded from the spectrum and still counted in
  the report.
- **Not yet:** measured latency/throughput evidence (only stored bytes are
  measured), transforms and search operators as candidate stages, faiss and
  rabitqlib adapters, the runtime loop, and the preregistered regret exit test
  against the RaBitQ campaign grid. Until that last one runs this is a working
  control plane, not a validated one — see `docs/DESIGN_planner.md` §2.9.

### 2026-09-17 — scan kernel v3: codes packed once, scanned in chunks; bits that follow the spectrum
- **`ADCIndex` keeps its codes in the kernel's own blocked layout**
  (`packed_codes.BlockedCodes`: 32-row blocks, two 4-bit codes per byte), packed
  once at `add()` and never repacked at search. v2 held one byte per code and
  rebuilt the blocked copy inside every `search()` call. Each `add()` batch is a
  **chunk**, scanned in place by one kernel entry point, `search_chunks`, that
  takes the chunks each query probes and a per-(query, chunk) constant, so an
  IVF cell is the same object with a centroid (Phase 4 of
  `docs/PLAN_scan_v3.md`). `_codes` stays readable as an `(N, d)` uint8 array
  (row gather, slices, `np.asarray`, `astype`), so `TQEIndex`, `ShardedIndex`
  and `IVFIndex` are unchanged. Measured on Atlas, wiki1024 rows 0 to 1M at
  d512 / 3 bits, 1,000 queries, 8 threads: index bytes per row 520 -> 264,
  build 34.0 -> 28.1 s, search 18.9 -> 16.0 ms per query, top-10 identical on
  every query. The v1/v2 `search(codes, ...)` entry point remains for callers
  who hold plain codes; `search_pruned` takes a blocked chunk.
- **A symbol table per dim, and dims grouped into weighted segments.** The
  kernel's lookup table was always per dim; the centroid table it was built
  from was not. `search_chunks` takes `(d, 16)` tables with a per-dim symbol
  count, dim offsets of contiguous segments, and per-row segment weights, so
  dims quantized at different widths scan in one pass. With one segment the
  arithmetic is the v2 arithmetic to the bit; `tests/test_adc_kernel.py`
  replays it in integers for both.
- **`turboquant_pro.spectrum`: integer bit allocation over the PCA spectrum.**
  `allocate_bits(eigenvalues, budget)` spends bits one at a time where they
  buy the largest drop in `sum_j lambda_j D(b_j)`, `D` the Lloyd-Max distortion
  at each width (0 bits drops the dim). On a sorted spectrum the widths are
  monotone, so the answer is a short list of contiguous segments;
  `plan_for_bytes` turns a byte budget into `(output_dim, schedule)`.
  `PCAMatryoshka._auto_bit_schedule` now uses it (widths 2 to 4, as before)
  instead of fixed variance cut points, and `with_spectrum_quantizer` builds
  an `EigenweightedPipeline` from a byte budget. **`ADCIndex` accepts an
  `EigenweightedPipeline`**: each segment has its own rotation and table, and
  the segment's energy fraction is stored per row as one byte and applied as
  the kernel's segment weight. `ADCIndex.stored_bytes_per_row` reports the
  accounting (packed codes + 4-byte norm + 1 byte per segment). A 1-bit
  Lloyd-Max codebook (+-0.7979) joins the embedding quantizer's tables. Whether
  the allocation beats uniform widths at matched bytes on real data is the
  preregistered question of `docs/PREREG_spectrum_bits.md`; an exploration on
  synthetic anisotropic data before registration is recorded there.

### 2026-09-15 — the ADC fast-scan kernel wrapped its sums past 257 dims (fixed, `3d96506`)
- **Defect.** The optional AVX2 kernel (`turboquant_pro/_adc/adc_scan.cpp`,
  1.1.0 onward) accumulated the per-dim uint8 lookups of a query's table in
  uint16 across all `d'` dims. For `d' > 257` the sum can pass 65535 and wrap,
  and it wraps for exactly the highest-scoring vectors, which is the worst
  place. Measured on 100k real text-embedding-3-large rows at 1536 dims, 2 bits:
  single-pass recall@10 0.848 on the kernel against 0.905 on the exact numpy
  path. Indexes with `d' <= 257`, the scalar path, and every rerank result are
  unaffected. The registered arm of the public RaBitQ comparison
  (`docs/PREREG_rabitq_public.md`, Amendment 2) ran the defective kernel and is
  reported as such.
- **Fix.** uint16 lanes fold into uint32 every 256 dims, so no sum can wrap
  at any `d'`. The same commit nibble-packs two codes per byte in the blocked
  layout (half the memory traffic), keeps a size-`k` heap per query instead of
  two `N`-entry arrays sorted per query, releases the GIL, and rejects codes
  above 4 bits, which `ADCIndex` routes to the numpy path (the 16-entry
  `pshufb` table never supported them).
- **Pinned.** `tests/test_adc_kernel.py` replays the kernel's uint8
  arithmetic exactly in integers and compares top-k scores (d' 16 to 1024,
  2 to 4 bits, `N` not a multiple of 32); a constructed worst case whose every
  lookup is 255 fails on the old kernel at `d' >= 1024` and passes now. A CI job
  compiles the kernel and runs these tests, since the main matrix never built
  it.
- **Not yet in any wheel.** The last published pre-release (2.0.0a2) carries
  the defect. Build the kernel from this tree (`python -m turboquant_pro._adc`)
  or wait for 2.0.0a3.

### 2026-09-03 — Python 3.9 actually tested; CLI and bit-packing debt paid down
- **Python 3.9 is now tested, not just advertised.** A throwaway CI probe showed the
  library passes on 3.9 except for one `zip(..., strict=False)` call in the KV hot
  window (`core.py`), which is a `TypeError` there; removed (it was the default
  behaviour anyway). New `test-py39` CI lane runs the suite on 3.9 with the library
  and pytest only, because the pinned lint tooling (black 26.x, ty) needs 3.10+.
- **`tqp` CLI split.** The certificate verify/report logic (`_verify_schema`,
  `_verify_recompute`, `_certify_reference`, `_certify_html` and their private
  helpers) moves out of `cli.py` into `turboquant_pro/certify_report.py`; the
  585-line `build_parser()` becomes thirteen `_add_<command>_parser()` functions,
  each beside its handler, called in the original order. `cli.py` 2395 → 2152 lines.
  Zero behaviour change: `--help` output of all 27 parsers is byte-identical before
  and after, and every moved block reappears verbatim.
- **One bit-packer instead of five.** `packed_codes.pack_bits` / `unpack_bits` is the
  canonical LSB-first, 8-value-group packer (bits 1–8); `core.py`, `pgvector.py`
  (previously verbatim clones of each other) and `packed_codes.pack_rows` /
  `unpack_rows` delegate to it, and `volta_kernels._unpack_ref` delegates to
  `per_channel_kv._unpack_indices`. `per_channel_kv` keeps its own MSB-first-byte
  layout (bit-reversed bytes, `ceil(n·b/8)` padding) because stored
  `CompressedPerChannelKV` bytes and the CUDA kernels depend on it; the difference is
  now documented at both sites. New `tests/test_bitpack_identity.py` pins every
  layout against pure-Python oracles and golden hex before and after, so on-disk
  bytes are provably unchanged. Only visible change: `pack_rows` with a `slot_bits`
  outside {1,2,4,8} raises instead of silently mis-packing (nothing produced such
  values).

### 2026-09-03 — HF cache mask-size contract fix, CPU torch lane, KV paper review applied
- **`turboquant_pro.hf_cache` fix.** `TurboQuantLayer.get_mask_sizes` was declared as
  taking an `int` query length, but transformers' `CacheLayerMixin` (since 4.56.0)
  passes the 1-D `cache_position` tensor; `int + Tensor` made `kv_length` a 0-d
  tensor and `generate()` died inside `masking_utils.sdpa_mask` with
  `arange() received an invalid combination of arguments`. Latent since the module's
  first commit; caught only on a laptop with transformers 5.3. Now follows the mixin
  contract (`cache_position.shape[0]`), returns Python ints, and the import guard
  names the real minimum (`transformers >= 4.56`).
- **CI `torch-cpu` lane.** Installs CPU torch + `transformers==5.3.0` (exact pin) and
  runs the torch-gated test files for real, so they no longer only ever skip on the
  numpy-only matrix.
- **KV paper (`paper/kv_tmlr/overleaf/`)**: the 2026-08-24 review's author actions are
  applied — official `tmlr.sty`/`tmlr.bst`; both WikiText-2 perplexity protocols stated
  (2048-token full recipe vs 512-token keys-only) so the 7.46/9.06 fp16 figures are
  explained; the breadth table rebuilt on corrected arms with provenance in the caption
  (five recorded n=200 short-generation cells + two n=40 re-validated 512-token cells;
  mean gap 0.8, the retracted 37.3 aggregate withdrawn in the text); metadata overhead
  recomputed at the harness's actual group 32 / fp16 metadata (11%, not the 5.6% the
  review estimated at group 128 / fp32); Llama-2-13B asym-NF4 qasper resolved to
  `results_matrix.json` (17.34). Builds to 10 pages with zero undefined references.
  Still open: a clean end-to-end 7-task breadth re-run under the config-sidecar guard.

### 2026-09-02 — one claims ledger, and CI runs the whole suite
- **Claims ledger reconciled.** `claims.yaml` is now the single ledger (17 rows, up
  from 7) and `CLAIMS.md` carries a **Ledger id** column with the same status word
  per row; `tests/test_claims_ledger.py` fails CI if the two disagree. Status
  vocabulary is fixed and documented (`executable` / `reproducible` /
  `needs-local-run` / `partial` / `experimental` / **`reported`** / **`retracted`**).
  Two new statuses say what was previously implied: *reported* = measured once on
  data not in the repo; *retracted* = withdrawn on evidence.
- **README headline re-labeled honestly.** The 32× / recall@10 ≈ 0.999 figure is a
  *reported* row (`embedding_labse_32x_headline`): a single run on a private 199k
  LaBSE sample, corroborated at 1M on Gutenberg, not replayable from the repo. The
  README now says so next to the number, states that the build-cost advantage is
  over OPQ only (RaBitQ builds ~100× faster than tq-pro), quotes the source table's
  0.9993 rather than the ADCIndex harness's 0.9992, and names the one CI-gated
  retrieval number (GloVe, ~9.6×). The `claim_replay` guide no longer claims every
  headline is executable — two rows are; the rest are references.
- **Long-generation erratum gets a ledger row** (`kv_longgen_nf4a_degradation`,
  status `retracted`) instead of a footnote under an *Experimental* row.
- **CI runs `tests/` in full** (was a hand-picked 24 of 73 files; PCA, sharded
  index, HNSW, strata, ANS codec, learned codebook and the query parser never ran on
  the merge path) with `pytest-cov` reporting line coverage (not yet gated).
  `tests/test_kvquant_kivi.py` now `importorskip`s torch instead of failing
  collection on the numpy-only CI env.
- **Fleet driver:** `benchmarks/fleet/driver100b.sh` wave poll interval is
  `TQP_POLL`-tunable (default 120 s, unchanged).

### 2026-08-30 — false-clear rate: the empirical companion to the rank certificate
- **`turboquant_pro.false_clear`** measures the rate at which a cheap nominal
  accept-metric (cosine, reconstruction MSE) clears a compression the downstream
  consumer (recall, perplexity) rejects — quantifying the KV-keys finding
  (0.995 cosine, ~1e4 perplexity) the package previously named without measuring.
  New public API: `false_clear(nominal_accept, consumer_ok)`,
  `false_clear_from_scores(...)`, and `FalseClearReport` (directional: a
  false-clear is the harmful direction, a conservative miss the harmless one;
  tri-state `ok`/`warn`/`fail` verdict on `P(consumer fails | nominal cleared)`,
  thresholds declared as conventions). Backward-compatible addition; 16 tests.
  Motivated by an independent confirmation of the consumer-relative principle in
  a sibling domain (network control planes: a preregistered structural law and
  its out-of-sample identity).

### 2026-08-16 — analysis stack, zero-copy ingestion, artifact hashing, multimodal tests
- **`pip install turboquant-pro[analysis]`** pulls `readscope` + `tqp-readscope` in one
  command; the three-package split stays in the source tree, not in the user's way.
- **tqp-readscope zero-copy ingestion (DLPack):** CPU tensors enter zero-copy with dtype
  preserved (write-through verified by test); CUDA tensors enter zero-copy into CuPy when
  installed — readscope's core is now backend-generic, with directions drawn in numpy so
  readings are seed-identical across backends — else exactly **one** warned device-to-host
  copy. GPU→numpy zero-copy does not exist and the adapter says so instead of hiding
  per-call copies.
- **Artifact hashing (second errata guard):** shard sidecars carry `artifact_sha256` over
  the effective config + codebook level tables + quantizer source; `tq_enh_agg.py` refuses
  single-arm reporting on hash disagreement.
- **Multimodal ingestion pinned by test:** ViT patch grids and audio frame stacks flatten
  into operating points identically to token sequences; a vision attention consumer
  round-trips blind recovery with subspace confinement at the finite-difference floor.


### Added (2.0.0a2 → 2.0.0a3, before the dated entries above)
- **STRATA Phase 1** (`strata.py`, RFC §2): stratified hubness instruments.
  `tqp-area-map/1` content-addressed area maps (incomplete profile matches
  nothing including itself; tampered artifacts refuse to load), per-area
  anatomy (`S_k`, `max_Nk`, transit fraction τ, per-area correlations,
  §1.4 classes incl. NSHA) and per-stratum hubdiff gates as
  **min-over-strata**; thin strata **ABSTAIN** (registered cause
  `stratum_insufficient_n`; ABSTAIN is not a pass) with exit codes 0/1/3
  and `--abstain-fails`. CLI: `tqp anatomy --strata kmeans:N | map.json |
  --by KEY --labels F` (+ `--save-map`), `tqp hubdiff --labels F
  [--strata map.json] --min-anti-recall X --min-stratum-q N`. Closed cause
  registry (unregistered ⇒ `KeyError`); `tqp-strata-report/1` schema
  frozen by golden fixtures in CI.
- **STRATA relational surface** (`duckdb_ext`): `attach_strata` registers
  `knn_edges`/`strata` relations that CARRY their `area_map_digest`;
  `hub_census` (N_k as in-degree), `transit_by_area` (τ as a join),
  `strata_gate` (the gate as a query — rows returned ⇒ fail). Joins across
  mismatched area-map digests are refused by the relation, not the docs.
- **First STRATA measured run committed**
  (`docs/RESULTS_multilingual_strata.md` + report artifacts): 350k-row
  seed-7 sample of the 2.39M-row 40-language Ethics corpus (BGE-M3),
  scored against the frozen pre-registration. P1 heterogeneity NOT
  confirmed (Robin Hood ratio 1.30 < 1.5 — BGE-M3 homogenizes per-language
  hubness; the registered embarrassment, reported with equal prominence);
  P3 damage concentration directionally present but below the registered
  0.10 threshold at the deployed 27.7× operating point (bottom-3 anti-hub
  strata = the three lowest-resource languages); P4 ABSTAIN-on-real-data
  confirmed (7 of 14 strata). Phase-1 gates complete.
- **P2 scored on the paired Gutenberg rung** (150,067 passages × 2
  encoders on identical texts, predicate enforced): NOT CONFIRMED —
  inverted. LaBSE (trained) diffuses cross-lingual transit (τ̄ 0.389,
  lower concentration, transit rows LESS central, 7/13 languages =
  first measured backbone-class areas); BGE-M3 (emergent) concentrates
  its smaller transit centrally (leg (i) p < 10⁻⁴) with zero backbone
  areas. Two of two registered mechanism predictions falsified by the
  instruments that were built to test them.
- **Adversarial hubness integrated** (primer + STRATA §3 threat clause):
  Black-Hole Attack (arXiv:2604.05480) and Adversarial Hubness Detector
  (arXiv:2602.22427) cited; per-area centering's adversarial dual recorded
  as a normative Phase-2 clause; a per-area mechanism shift from density
  to centrality documented as a poisoning signature (mechanism attribution
  as intrusion detection).

## Errata

### 2026-08-15 — long-generation `nf4a` degradation curve does not reproduce
- The recorded long-generation negative — asym-NF4 (`nf4a`) 4-bit KV quant degrading
  LongBench gov_report (Qwen2.5-7B-Instruct) ROUGE-L by **13.7** at 512 generated tokens,
  gap growing 0.25 → 4.19 → 9.60 → 13.7 across max_gen 64/128/256/512
  (`benchmarks/kvquant_matrix/results_longgen.json`, KV_QUANT_GUIDE §5, paper §5.5, and the
  v1.4.0 "Honest limitation" bullet below) — **is irreproducible under `nf4a` as labeled**.
  Re-validation (2026-08-08, same harness, LongBench's own metrics, n=40) measures a gap of
  **−0.31**; the multi_news and Llama-2 512-gen rows fail identically. The 2wikimqa short-gen
  row (recorded 1.9) does reproduce (3.75).
- A **real, larger** long-generation collapse exists under the **symmetric** `nf4` codebook:
  gap **26.64** on the same gov_report cell. The Qwen symmetric-NF4 collapse findings
  (`results_matrix.json`) are unaffected.
- Root cause: cannot be pinned definitively (raw run outputs lived under `/root` on the
  original box and were never committed). Git history **rules out implementation drift**
  (`_quant_nf4a_group` with the mean offset is byte-identical since its first commit
  `289bdfc`, 2026-06-27, before the results commit `4f7baab`, 2026-06-28) and **no committed
  driver hits the harness's default-codebook fallthrough** (all export `CODEBOOK=nf4a`). The
  most probable cause is arm-labeling contamination between the back-to-back `nf4`/`nf4a`
  sweep arms during off-repo aggregation/transcription: the recorded pattern (short tasks
  near-fp16, 512-gen midway between the two codebooks' true scores) is inconsistent with any
  single-codebook run of the committed code, the sweep tags differ by one character
  (`qwen_x_nf4` vs `qwen_x_nf4a`), numbers were hand-backfilled from off-repo logs
  (`386d55c`), and the record already tolerated partial aggregation (`"_n_nf4a": 71`).
- Recorded claims are left visible with corrections pointing at them (CLAIMS.md, README,
  KV_QUANT_GUIDE §5, `results_longgen.json` `_errata`, paper draft §5.5). Re-validation
  matrix: `benchmarks/kvquant_matrix/REVAL-2026-08-08.md`; full analysis:
  `benchmarks/RESULTS_longgen_revalidation.md`; raw outputs: `/archive/c12/reval/` on Atlas.
- Guard added so future runs are labeled truthfully: `tq_paper_lb_shard.py` now rejects
  unknown `CODEBOOK` values (no more silent fallthrough to uniform), prints the codebook in
  the shard banner, and writes a `config.<shard>.json` sidecar; `tq_enh_agg.py` checks the
  sidecars agree and emits a `CONFIG` line naming the arm it actually scored — a
  mixed-config output directory is flagged as such instead of passing as a single arm.

## 2.0.0a2 (2026-07-23)

> Second 2.0 pre-release: the **beta slice** — the connector grows production
> semantics (metrics, async saves, durable persistence), Postgres Track A
> lands, and the anatomy instruments learn to meter themselves. Hardened
> through three external review rounds; every finding dispositioned with a
> test. Pre-release: APIs under `connectors/` may still move before 2.0.0.

### Added
- **Connector metrics (`connectors.metrics`).** Closed-registry counters with
  Prometheus text exposition (`_total` suffixes, HELP/TYPE); miss causes are
  registered labels (`empty` / `corrupt` / `incompatible` / `timeout` /
  `declined`) — an unregistered cause is a `KeyError`, not a new time series.
  Save/load latency reported over an explicit last-1024-ops window.
- **Async saves with bounded backpressure.** Background writer with
  **copy-on-enqueue** (enqueued tensors are snapshotted so later in-place
  reuse cannot corrupt certified bytes — regression-tested by mutating the
  source after enqueue), a bounded queue with declared block/drop policy, and
  a worker-death fallback: if the writer dies, `flush()` drains inline and
  counts `worker_fallbacks` rather than silently losing saves.
- **Durable, pickle-free persistence.** `save_to_dir`/`load_from_dir` with
  atomic write + fsync discipline (COMMIT marker written last; file and — on
  POSIX — directory fsynced), blobs in the self-versioned `tqp-kv-npz/1`
  interim codec (declared legacy-with-migrate ahead of TQE1), zip hardening
  (size caps, dtype whitelist, `[0-9a-f]{24}\.rec` manifest regex vs path
  traversal), per-record sha256, `allow_pickle=False` throughout. Any decode
  failure ⇒ cache miss, never an exception in the serving path.
- **Postgres Track A (`pgvector` additions).** `insert_compressed_copy`
  (COPY-based bulk ingestion, chunked commits), a calibration catalog keyed
  by the full recall contract (index fingerprint, query population, metric,
  ground truth, operator family, software version), and
  `plan_operating_point`/`search_compressed_planned` — plans from measured
  `recall_ci_low`, refuse with the best achievable point named when the
  target is infeasible, `LookupError` on an uncalibrated fingerprint.
- **Anatomy self-metering.** `tqp anatomy`/`tqp hubdiff` reports now carry
  provenance (estimator, Spearman declared, dataset fingerprint — which
  declares its own sampling stride: `s1` = exact hash, `sN` = probabilistic,
  and is layout-normalized so views and copies hash identically),
  size-stable cross-n companions (Robin Hood index, `frac_above_2k`), the
  auditable `recall_by_count_decile` curve, and a `mechanism` →
  `prescription` classification (centrality ⇒ centering, density ⇒
  CSLS/mutual proximity). `--exact/--approx` id arrays are blessed as the
  primary hubdiff mode; the decompressed-vector mode warns that it is a
  proxy. Report field names are API (closed registry).
- **Mechanism classifier confusion matrix** (`tests/test_anatomy.py`): four
  planted fixtures, one per prescription cell (centrality / density / mixed
  / unclear-abstain). Building it killed two classifier designs and forced
  the shipped one: corpus-wide `corr(count, -d_k)` is mechanically
  rank-coupled to the count in any corpus (>0.8 on an isotropic Gaussian)
  and cannot discriminate; the projection-based centrality statistic
  misread non-normalized corpora (now negative distance-to-mean). The
  classifier now types each hub by population percentile, hierarchically
  (centrality first — a point close to everything is mechanically dense),
  reports its inputs (`hub_frac_central`, `hub_frac_dense_noncentral`), and
  abstains entirely when there is no material hub tail (`count_max <
  2.5k`). Earlier reports could prescribe CSLS to corpora whose hubs were
  pipeline-central; treat pre-a2 `mechanism` fields as suspect.
- **STRATA RFC draft** (`docs/STRATA_RFC.md`): stratified anatomy and
  area-scoped guarantees — min-over-strata verdicts, ABSTAIN semantics,
  per-area remedies, bounded certificate blast radius. Plus the first
  measured-run pre-registration (`docs/PREREG_multilingual_strata.md`):
  multilingual per-language hubness, transit backbone, and
  compression-damage concentration, predictions frozen before measurement.
- **TQE1 freeze policy ratified** (RFC §9a): the registry freezes before
  the profiles. Trailer `0x10` (`hubness-scalar/1`, the CSLS scalar) and
  the `tqp-area-map/1` record-metadata fields are allocated with syntax
  frozen and semantics provisional; the `kv_block` profile ships
  labeled-experimental under the 1.1-draft spec revision and freezes only
  after a full persistence soak cycle.

### Changed
- vLLM conformance lane hardened: era-matched pins
  (vllm 0.9.2 + transformers 4.52.4), concurrency cancellation, CPU-runner
  fallback to HF config extraction (full engine execution remains the GPU
  beta gate).

### Fixed
- `tqp replay` error-propagation test was Windows-hostile (single-quoted
  shell command); replay itself was correct on both platforms.

## 2.0.0a1 (2026-07-23)

> First 2.0 pre-release: **every 2.0.0-alpha roadmap item**
> ([`docs/ROADMAP_2.0.md`](docs/ROADMAP_2.0.md), v2 — the externally-reviewed
> sequencing). The theme is contracts: identity, failure semantics, format
> conformance, pinned compatibility. Pre-release: APIs under `connectors/`
> may still move before 2.0.0.

### Added
- **KV identity profile (`connectors.identity`, `tqp-kv-identity/1`).**
  Canonical content-addressed configuration identity for KV reuse; the
  governing rule is structural — any unknown field ⇒ incomplete ⇒ compatible
  with nothing, including itself; prefix keys cannot be minted under
  uncertainty. `prefix_block_hashes` chains token-ID block hashes seeded by
  the profile digest.
- **vLLM V1 connector scaffold (`connectors.vllm_v1`)** with the
  engine-agnostic `TurboQuantBlockStore` ((A2)-correct disciplines through
  the public plugin registry), profile-gated `export_state`/`import_state`
  (mismatch ⇒ total refusal; per-record sha256, corrupt ⇒ skip), and
  load-path failure semantics (any decode error ⇒ miss, never an exception
  in the serving path). In-process scope only, by declared design.
- **Pinned vLLM conformance lane** (`vllm-lane.yml`: vllm 0.9.2 +
  transformers 4.52.4, weekly + on connector changes) — real-base
  subclassing, abstract-surface completeness, factory registration, identity
  extraction. Engine execution on GPU is the beta gate.
- **TQE1 RFC draft** (`docs/TQE1_RFC.md`): four-dimension versioning
  (container/spec-revision/profile/codec), canonical encoding,
  integrity-vs-identity separation, extension rules, parser limits, the
  affordable compatibility promise, interop requirements.
- **TQE1 golden corpus + dependency-free single-file reader**
  (`tests/golden/tqe1/`, `contrib/tqe1_reader.py`) enforced in CI — a writer
  change that alters golden bytes fails as a format break.
- **DuckDB surface** (`duckdb_ext`, `[duckdb]` extra): compressed-domain
  search as a joinable relation; streaming Arrow scans reconstructed
  block-at-a-time.
- **Compatibility matrix** (`docs/COMPATIBILITY_2.0.md`): supported = in CI.
- 2.0 roadmap v2 with both external reviews committed
  (`ROADMAP_2.0-eval.txt`, `ROADMAP_2.0-review2.txt`) and the honest-claims
  positioning page (`docs/POSITIONING_2.0.md`).

## 1.9.1 (2026-07-23)

> Patch release on the 1.9 line: the index becomes **queryable and
> self-describing** (`tqp query`), the toolkit becomes **agent-consumable**
> (`agent_tools` + LangChain/DSPy/MCP/GPT wrappers), and acceptance grows a
> **tail**: the hub anatomy vector and the anti-hub differential oracle
> (`tqp anatomy` / `tqp hubdiff`) extend the "never a blind aggregate"
> coherence rule from reconstruction cosine to mean recall itself. Plus
> resumable IVF builds and cell→shard source routing from the 100-billion-row
> fleet campaign. All additions are additive; no format or API changes.

### Added
- **`tqp query` — a SQL-ish workload interface over TQE indexes.**
  `ANALYZE INDEX 'x.tqe'` builds a statistics catalog (geometry + a measured
  recall/latency calibration sweep); `EXPLAIN SELECT ... WITH (RECALL >= 0.95)`
  shows the calibration-based plan; `SELECT id, score FROM 'x.tqe' ORDER BY
  COSINE(:q) LIMIT k WITH (RECALL >= 0.95[, CERTIFY])` executes it, planning
  operating points from the measured sweep — the declared target is the
  acceptance signal, per the coherence rule.
- **Hub anatomy + the anti-hub differential oracle
  (`turboquant_pro.anatomy`, `tqp anatomy`, `tqp hubdiff`).** Scalar hubness
  is non-identifying: two corpora can share a skewness reading produced by
  opposite mechanisms (density-driven tails vs. centrality super-hubs) with
  opposite ANN behaviour. `tqp anatomy` reports the identifying vector —
  count tail, correlations with centrality / local density / nearest-pair
  distance, hub-vs-population medians. `tqp hubdiff` compares an exact and a
  compressed (or any two) searches beyond aggregate recall: hub-rank
  correlation, hub-set Jaccard, 5th-percentile per-query recall, and
  **anti-hub recall** — the queries whose true neighbours are the
  least-visited rows, where compressed indexes fail first while mean recall
  stays green. Gate in CI with `--min-anti-recall` (exit 1). System-agnostic
  mode (`--exact/--approx` neighbour-id arrays) accepts output from any ANN
  system. See [`docs/HUBNESS_PRIMER.md`](docs/HUBNESS_PRIMER.md) for the
  newcomer's primer.
- **Resumable at-scale IVF builds.** `build_ivf` writes each shard as a
  self-contained, restartable block and `fleet_build` resumes at shard
  granularity, so 100-billion-row builds converge under preemption; IVF
  **source routing** persists cell→shard occupancy and scans only live shards.
  L2 support in the ADC scan unblocks the standard billion-scale benchmarks.
- **Agent tool surface (`turboquant_pro.agent_tools`).** JSON-in/JSON-out
  wrappers written for tool-calling models — `best_compression_at_recall`
  ("best ratio at a target recall"), `certify_ranking` (the distribution-free
  rank certificate), `recommend_kv_key_quantizer` (the (A2) key probe), and
  `list_tools` (a JSON-Schema manifest). All exported from the package root and
  delegating to the existing Beta certificate / (A2) / auto-compress paths. Each
  takes the **goal as a runtime argument** (target recall / consumer metric) and
  accepts against that goal — never reconstruction cosine. Ready-to-run
  LangChain, DSPy, MCP, and custom-GPT wrappers in `examples/agentic/`.
  Experimental (names/return schemas may change while the contract settles).

## 1.9.0 (2026-07-19)

> Minor release: **at-scale search + a smaller on-disk format**. Indexes now
> exceed RAM via memory-mapped, sharded, block-streamed search; format v3
> bit-packs codes for ~1.7× smaller `--no-originals` indexes; the (A2) probe
> gains an optional ZCA-whitened quantizer family; and `tqp certify` grows a
> richer (schema-compatible) certificate envelope. All additions are additive —
> v1/v2 indexes keep opening and the two-family (A2) verdict is byte-for-byte
> unchanged.

### Added
- **(A2) probe: optional ZCA-whitened quantizer family.** `probe_quotient(...,
  include_whitened=True)` and `recommend_key_quantizer(..., include_whitened=True)`
  add a third candidate — a per-vector polar code applied in a symmetric (ZCA)
  whitened basis — that removes the cross-channel correlation the per-channel
  (diagonal) code leaves. In the correlated direction-concentration regime
  (post-RoPE keys; anisotropic sentence embeddings) it can beat both polar and
  per-channel; the new `A2ProbeResult.spearman_whitened` field carries its rank
  agreement (`None` when not requested), and
  `TQPRuntimePolicy.evaluate_kv_keys(..., include_whitened=True)` surfaces the
  winner as the `WHITENED_KEYS` action. Off by default: the two-family verdict
  and its determinism are byte-for-byte unchanged (the whitened proxy uses a
  dedicated RNG). `tests/test_a2_probe.py` is now gated in CI.
- **Index format v3 — bit-packed codes; ~1.7× smaller `--no-originals` indexes.**
  The stored codes section packs sub-byte quantizer levels at slot granularity
  (2 codes/byte at 3–4 bits, 4/byte at 2-bit) instead of one byte per code, and
  arange-reconstructible ids + empty tombstones are elided from the file
  entirely (`ids_arange_start` in meta). IVF member sidecars shrink to
  `uint32`. A RAM open unpacks once (the AVX2 kernel and every mutation path
  see the same uint8/dim codes as before); a memmap open serves rows through a
  `PackedCodes` view that unpacks only the rows a probe gathers — so the
  packing also halves code I/O on the storage-bound search path. Packing is a
  lossless re-encoding: rankings are bit-identical to v2 (asserted by tests,
  not sampled). Measured with `bench_ivf_sharded.py` at 2M rows / 4-bit /
  `--no-originals`: **24.1 B/row all-in** (codes 12 + norms 8 + members 4) vs
  41 B/row for the same layout in v2. v1/v2 files keep opening; writers can
  pin `format_version=2` for old readers; `migrate(3)` upgrades in place.
- **Memory-mapped + sharded search — indexes larger than RAM (Phase 6 memmap).**
  `TQEIndex.open(path, mmap=True)` memory-maps the large arrays (codes, norms,
  originals, ids, tombstones) instead of loading them, and `search` gained a
  **blocked** path that streams the codes in row-blocks, so peak memory is
  `O(n_queries × block)` regardless of how many vectors the index holds — bounded
  RAM at any scale. A memmap-opened index is read/search only (mutations raise;
  reopen in RAM to modify). New `ShardedIndex` splits a corpus into `shard_size`-row
  shards that **share one PCA basis** (scores stay comparable) behind a JSON
  manifest; `search` fans out over the shards — each memory-mapped — and merges the
  per-shard top-k into a global top-k, so the fan-out parallelizes across cores or
  machines. CLI: `tqp index create --shard-size N` (writes a shard directory +
  manifest) and `tqp index search --mmap [--block B]` (a directory / `manifest.json`
  is searched as a shard set). Exported `ShardedIndex`; closes the last ◑ (memmap /
  shard) deliverable of the production-index phase.
- **Richer certificate envelope (optional, additive).** `tqp certify` gains an
  optional self-describing envelope that does **not** bump `schema_version` (it
  stays 1) and leaves base certificates unchanged: `--task "recall@10 >= 0.995"`
  records the declared downstream consumer, `--environment` stamps the run's
  provenance (tool / python / numpy / platform / git commit / hardware),
  `--limitation "…"` (repeatable) records scope caveats, and `--html report.html`
  writes a readable human report next to the machine-readable JSON. The shipped
  JSON Schema, `docs/CERTIFICATE_SPEC.md`, and the golden-fixture drift guard are
  extended to cover the new optional sections. Completes the Phase-2 certificate
  work.

## 1.8.1 (2026-07-17)

Patch release — **release metadata only, no API or behavior change** from 1.8.0.

### Fixed
- **PyPI long description.** The 1.8.0 sdist/wheel were built from the `v1.8.0`
  tag *before* the "released" documentation banners merged, so the PyPI project
  page rendered a stale description (still reading "Current package: 1.7.0" and
  "the `tqp` CLI … not yet on PyPI"). 1.8.1 rebuilds from the corrected README so
  the PyPI page, the repository README, and the release history all agree. First
  independent reproduction of `embedding_glove_recall` from the published wheel is
  recorded in `benchmarks/reproductions/`.

## 1.8.0 (2026-07-17)

> Released 2026-07-17 (git tag `v1.8.0` + GitHub Release + PyPI). This is the
> **certification-platform** release: the `tqp` CLI, the persisted-index and
> plugin certification lifecycle, and the portable Triton fused-decode kernels
> land here. `pip install turboquant-pro` now gives you `tqp`.

### Added
- **Certificate verification — `tqp verify`.** Re-check a `certificate.json`
  emitted by `tqp certify`: schema / self-consistency always (offline), plus an
  independent recompute when `--original`/`--reconstructed` are given (re-hash the
  inputs against the recorded `sha256`, re-run the certification with the
  certificate's own params, confirm the recorded floors reproduce within tolerance).
  Exit 0 verified / 1 malformed-or-mismatch / 2 read error. `certify` writes
  certificates; `verify` is how a third party trusts one.
- **Hardware & plugin widening (P0–P5).** Out-of-tree quantizer plugin protocol +
  entry-point registry + conformance kit; torch backend for reference paths;
  in-tree incubator plugins `tqp-bnb` (NF4 / LLM.int8 + QLoRA interop),
  `tqp-trtllm` (FP8 / NVFP4 KV), `tqp-gptq-awq`; `operator_trace` weight/KV
  recommendation. **P5 — a portable Triton port of the M2/M4 fused-decode
  kernels**: exact across Turing→Ampere→Ada→Hopper, its single-launch batched-page
  variant beats the CuPy RawKernel **1.3–9.4×** and stays exact to ~1e-7 through
  128k context (the CuPy RawKernel remains the CUDA reference/oracle). See
  `docs/DESIGN_hardware_and_plugins.md` and `benchmarks/RESULTS_p5_triton.md`.
- **Documentation hub + canonical guides (Phase 9).** [`docs/`](docs/) is now a
  front door: a rendered mermaid **architecture diagram** (artifact → trace → plan →
  compress → certify → replay → monitor, with the runtime-policy back-off loop), a
  curated map of every guide/spec/model-card, and the coherence rule stated up top.
  Six canonical guides under [`docs/guides/`](docs/guides/) (+ the existing
  `docs/PLUGINS.md`): user (15-minute quickstart), operator-aware quantization,
  certification (what a certificate means and does not), claim replay, and
  production lifecycle. The README links the hub and names the 15-minute reviewer
  path (README → docs hub → quickstart → certificate → replay). Closes Phase 9 —
  **all nine roadmap phases are now shipped.**
- **Runtime safe fallback (Phase 8).** `turboquant_pro.runtime_policy.TQPRuntimePolicy`
  turns the fragility measurements built across Phases 1–7 into one adaptive
  back-off decision layer: it reads a retrieval boundary gap, a rank certificate's
  vacuity, an unknown KV-key regime / the (A2) probe, a routing margin, an SSM
  slow-channel fraction, the (A2) tangential fraction, and index drift, and returns
  a `RuntimeDecision` (`conservative`, machine-readable `action`, `reason`,
  `measured`, `params`) — `rerank_more`, `require_exact_rerank`,
  `per_channel_or_fp16`, `keep_router_fp16`, `log_tau_or_fp16`,
  `recalibrate_or_disable_polar`, `refit_or_migrate`, or `proceed`. Each evaluator
  is a thin wrapper over the shipped instrument (`rank_certificate`, `a2_probe`,
  `operator_sensitivity`, `index.drift`); `evaluate_all(**inputs)` runs many at
  once. `TQEIndex.search(policy=...)` makes retrieval **adaptive** — single-pass by
  default, escalating to exact rerank only when the top-k boundary is tied (cheap
  where margins are wide, conservative where they are not). Exported:
  `TQPRuntimePolicy`, `RuntimeDecision`. Closes Phase 8 of the roadmap.
- **Real-model operator-sensitivity validation (Phase 7).** Three operator
  regimes are now validated on real model weights and promoted to
  `docs/model_cards/` + `claims.yaml` (track `operator`), each with committed
  reproduction scripts, raw data, and preserved negative cases:
  - **Attention keys** (`SOFTMAX_SCORE`) — real Llama-2-7B/13B, Mistral-7B,
    Qwen2.5-7B/1.5B perplexity + LongBench; PolarQuant collapse (Qwen2.5 ppl
    12.24 → 10643) and symmetric-NF4 GQA collapse (qasper 43.8 → 4.7) preserved
    (`docs/model_cards/attention_keys.md`).
  - **MoE routing** (`GATE_SELECTION`) — real **OLMoE-1B-7B** (64 experts,
    top-8): a controlled differential-logit perturbation at the margin scale
    flips low-margin tokens **~1740×** more than high-margin (top-8 set),
    **~1256×** at the argmax; naive 4-bit gate quant reshuffles 92% of top-8
    sets. `benchmarks/validate_olmoe_routing.py` + `results_olmoe_routing.json`,
    `docs/model_cards/moe_routing.md`.
  - **SSM decay** (`STATE_DECAY`) — real **Mamba-790m**: 3-bit linear
    quantization of the continuous decay collapses WikiText-2 ppl 11.65 →
    **1.01×10¹⁰**, while the native A_log (log-time-constant) basis keeps it at
    **14.44** (~7×10⁸ gap). `benchmarks/validate_mamba_decay.py` +
    `results_mamba_decay.json`, `docs/model_cards/ssm_decay.md`.

  Both runners feed real model data into the shipped
  `turboquant_pro.operator_sensitivity` primitives (`routing_sensitivity`,
  `state_decay_sensitivity`, `quantize_decay`). Acceptance is the consumer metric
  (perplexity / expert-set flip rate), never reconstruction cosine. Closes
  Phase 7 of the roadmap.
- **Production vector-index lifecycle (Phase 6).** `turboquant_pro.index.TQEIndex`
  and the `tqp index` command group make Track 1 production-grade: a persisted,
  compressed-domain ADC search index with `create / add / delete / compact /
  migrate / search / certify / drift / info`. It lives in the new **TQIX**
  container (`turboquant_pro.index_file`) — a versioned, section-based binary
  format where every section is **CRC32-checked** (a flipped byte is a clean
  `IndexCorruptionError`, never silent bad data) and writes are atomic
  (temp-file + `os.replace`). Highlights: append with no refit (ids stay stable
  and comparable); O(1) tombstone `delete` with byte-reclaiming `compact` that
  preserves external ids; format `migrate` (v1 positional ids → v2 explicit ids +
  tombstone bitmap); metric-correct exact **rerank**; a `certify` that emits a
  distribution-free rank certificate over stored originals (acceptance is the
  Kendall-τ floor, never reconstruction cosine); and PCA-basis **drift** detection
  (retained-variance drop + mean shift). Covered by an end-to-end lifecycle test
  (ingest→search→update→compact→migrate→certify→monitor), a container
  corruption-detection suite, and a single-byte-flip fuzzer whose invariant is
  "detected, or byte-identical behaviour — never silently corrupt." Exported:
  `TQEIndex`, `DriftReport`, `index_info`, `IndexCorruptionError`. Closes Phase 6
  of the roadmap.
- **Plugin ecosystem proven out-of-tree (Phase 5 exit criterion met).** The first
  genuine external plugin, [`tqp-reference-plugin`](https://github.com/ahb-sjsu/tqp-reference-plugin)
  (pure NumPy, its own repo), closes the open Phase-5 proof: installed into a fresh
  environment alongside turboquant-pro, it is discovered **only** through the
  `turboquant_pro.plugins` entry point (no import from this tree), passes
  `tqp plugin conformance` on every applicable check — roundtrip, packed, **affine**
  (the fused-decode gate), and serialization — and its reconstruction is certified by
  the same rank certificate `tqp certify` uses. The in-tree `plugins/tqp-bnb`,
  `tqp-gptq-awq`, `tqp-trtllm` remain incubators that dogfood the contract. With the
  gating condition met, the `plugins` / `plugin_conformance` API is now eligible to
  promote from Experimental to Beta at the next stability review (see
  `docs/api-stability.md` and Phase 5 of the roadmap).
- **Canonical GloVe recall claim is now executable and CI-gated.** The Track-1
  embedding result on real public data is reproduced by one command:
  `tqp replay embedding_glove_recall` runs `benchmarks/canonical_glove.py`
  (full-dimension PCA rotation + 3-bit TurboQuant → compressed-domain ADC search
  + exact rerank) and gates on **reranked recall@10** and compression — the
  metrics retrieval consumes, never reconstruction cosine. Measured on the full
  1.18M-vector glove-100-angular: **~9.6x compression at recall@10 ≈ 0.999**
  (single-pass ADC recall is only ~0.74 at the same ~0.98 cosine — rerank on the
  retained originals is what recovers retrieval). CI runs the hermetic `--small`
  path against a tiny **real** GloVe subset bundled at
  `benchmarks/fixtures/glove_tiny.npz` (numpy + core only, no network/GPU);
  `--full` is the Atlas/local 1.18M run. Regenerate the fixture with
  `benchmarks/make_glove_fixture.py`. The prior `embedding_27x_high_recall`
  claim is retained as the fuller notebook headline (where PCA truncation pays
  off on concentrated-spectrum encoders) and cross-referenced.
- **Hard schema under the rank certificate (Phase 2 hardening).** `tqp certify`'s
  JSON artifact is now drift-proof: a shipped, versioned JSON Schema
  (`turboquant_pro/schemas/rank_certificate.schema.json`, Draft 2020-12,
  importable via `importlib.resources`), a committed golden fixture regenerated
  and compared in CI, and a documented compatibility promise
  (`docs/CERTIFICATE_SPEC.md`). Every `tqp` JSON artifact is also now
  **spec-valid**: non-finite measurements (e.g. NaN κ on a degenerate corpus)
  serialize as JSON `null` instead of bare `NaN`, with `allow_nan=False` as a
  hard guard — so certificates never emit invalid JSON. `jsonschema` added to the
  `[dev]` extra.
- **Hopper fp8 compute measured (H100)** — boundary found: per-head
  _scaled_mm loops are launch-bound and lose to fp16 at every context
  (1.7–26 vs 41–122 TF/s); fp8 COMPUTE needs FA3-class fusion, while the
  fp8 STORAGE passthrough (half KV bytes, validated Ada+Hopper) remains
  the win at this layer. RESULTS_hopper_fp8_compute.md.
- **resolve_plugins** (P4 exit): model in, named recipe out —
  operator_trace disciplines resolved to registered plugin names per
  tensor and per target. On a Llama-shaped module: k_proj under
  kv_activation → per_channel (protect_dc), q_proj under weight →
  {gptq, awq, bnb_nf4}. Discipline from measurement, names from the
  registry, nothing guessed.
- **Native fp8 KV passthrough** (P3; tqp_trtllm.native.FP8NativeKV):
  keys/values stored as real torch.float8_e4m3fn tensors (half the
  bytes of fp16) with per-head fp32 scale, upcast on read — the
  hardware milestone of fp8_kv, honestly scoped to storage (fp8
  compute is Hopper/FA3 territory). The code-space plugin is the
  semantics oracle: torch RNE cast agrees with the 253-value grid to
  1e-6 on real-shaped keys. CUDA-gated device test for the Ada leg.
- **Keys comparison run — prediction refuted, boundary found**
  (P3; plugins/tqp-trtllm/examples/): on real Llama-3.2-3B keys, fp8
  (both scale modes, 8-bit float grid) is near-lossless — the
  pre-registered scale-granularity fragility does NOT apply to
  floating-point grids (every e4m3 value carries its own exponent); it
  is a fixed-point, matched-bit phenomenon. At matched 4 bits,
  per-channel asym-NF4 beats nvfp4 block-16 by ~2.2x attention KL.
  Reported as found; RESULTS_keys_comparison.md.
- **tqp-trtllm plugin incubator** (P3 milestone 1): fp8_kv (per-head
  e4m3, 253-entry grid — table verified against ml_dtypes bit-for-bit)
  and nvfp4_kv (block-16 e2m1, block-granular (H, S, D) weight) in CODE
  SPACE — correctness on any CPU, per design doc 4.3; both pass
  conformance with affine PASS, so both are fused-decode-eligible.
  fp8_kv declares native_dtype float8_e4m3fn for the Ada/Hopper
  passthrough milestone. Substrate for the pre-registered fp8-vs-nvfp4
  keys comparison.
- **QLoRA interop demo** (P2 exit criterion;
  `plugins/tqp-bnb/examples/qlora_interop.py`, run on NRP L40S): a
  bnb-4bit NF4 double-quant Llama-3.2-3B with real activations, per-layer
  post-RoPE KV captured into `TurboQuantKVCache` — attention on the
  compressed cache matches exact-KV attention at mean KL 2e-05
  (layers 0/13/27). Same job ran the tqp-bnb suite with bnb+CUDA present:
  10/10 incl. the `bnb.functional` cross-check. bnb weights + tqp cache
  compose; results in `examples/RESULTS_qlora_interop.md`.
- **`bnb_llm_int8` plugin** (P2): LLM.int8 mixed decomposition on the KV
  block convention — per-channel int8 absmax dense part + fp16 outlier
  *channels* (Dettmers-style emergent features) surfaced through the
  contract's `outlier_csr` as dense per-token columns. Conformance:
  affine **pass** and CSR **pass** — LLM.int8's decomposition is the
  dense-sparse overlay at column granularity, so the format is fully
  fused-decode-eligible with no kernel changes.
- **Block-granular affine contract** (P2 milestone 2, design doc §6):
  `grid_params` weight may now be token-block-granular `(H, S, D)` as
  well as per-channel `(H, D)`; conformance broadcasts both. `bnb_nf4`
  implements it — its conformance `affine` check now **passes** (block
  absmax expanded per element reproduces `decompress` exactly), so the
  bitsandbytes NF4 format is fused-decode-eligible; kernel-side compact
  block weights are follow-up work.
- **`tqp-bnb` plugin incubator** (P2 milestone 1, `plugins/tqp-bnb/`):
  the first external consumer of the P0 contract — bitsandbytes blockwise
  NF4 (QLoRA semantics: per-block absmax over the fixed NF4 table) as a
  separately-installable package registering via the
  `turboquant_pro.plugins` entry point. NumPy reference implementation;
  cross-check vs `bnb.functional` runs where bitsandbytes+CUDA exist.
  Passes conformance with `affine: skip` — blockwise scales vary along
  the token axis, so fused decode awaits the block-granular contract
  extension (milestone 2, design doc §6).
- **Torch backend, milestone 1** (P1 of `docs/DESIGN_hardware_and_plugins.md`):
  `turboquant_pro.backend` with `to_numpy` — the boundary adapter that lets
  every instrument (rank certificate, (A2) probe) accept torch tensors from
  **any device** (CUDA/ROCm/MPS/XPU) and CuPy arrays, with identical numbers
  to NumPy input — and `torch_decode`, a **torch attention reference after
  host-side reconstruction** (keys/values reconstructed on the host via the
  cache's public getters, then the attention math runs on-device in torch on
  any device; every key format supported; matches `fused_decode` to float
  tolerance). It is a correctness/portability reference, *not* a zero-copy or
  fused on-device dequant. Torch stays an optional, lazily-imported dependency
  (`pip install turboquant-pro[torch]`). Device-parametrized
  tests activate automatically on CUDA/MPS hosts. P1 slice 2: `backend.torch_xp` — a NumPy-signature shim (amax/keepdims
  naming, uint8-code promotion for torch's mask-indexing semantics) that
  runs the `kv_fused` / `kv_fused_pck` **reference einsum paths on any
  torch device** via the existing `xp=` seam, matching NumPy to 5e-5;
  suite-leg run green on NRP L40S (torch-CUDA legs all pass; issue #123
  filed for two pre-existing GPU-present/cupy-absent failures). Remaining
  for P1: MPS numbers (needs an Apple host); A100 leg deferred.
- **Quantizer plugin protocol + registry + conformance kit** (P0 of
  `docs/DESIGN_hardware_and_plugins.md`): `turboquant_pro.plugins` defines the
  minimal `Quantizer` protocol (compress/decompress — enough for every
  instrument), the optional **affine capability** (`grid_params`/`codes`/
  `outlier_csr` — a format that exposes it inherits the M4 fused decode from
  the existing kernel), `native_dtype` for hardware passthrough, and a
  `PluginSpec` registry discoverable via the `turboquant_pro.plugins`
  entry-point group so packages like `tqp-bnb`/`tqp-trtllm` register without
  touching this tree. `turboquant_pro.plugin_conformance` is the executable
  side of the contract (round-trip, packed equivalence, affine-reconstruction
  == decompress, CSR validity, serialization) reported as
  pass/skip/FAIL-with-detail. Dogfood: in-tree formats are registered through
  the same interface (`"per_channel"` with the full affine surface, `"polar"`
  as the non-affine degrade) and pass the same suite an external plugin would
  run. Author guide: `docs/PLUGINS.md`. Top-level exports:
  `available_plugins`, `create_quantizer`, `register_plugin`,
  `run_conformance`, `assert_conformance`.
- **`tqp` CLI** (Phases 1–4 of `docs/turboquant_pro_next_level_roadmap.md`): a
  single console entry point over the full `trace → plan → compress → certify →
  replay → monitor` pipeline — `version`; `plugin list` / `plugin conformance`
  (conformance kit over registered plugins on a canonical KV block or `--shape`
  sample); `trace <hf-model>` (operator-regime → (A2) discipline distributions,
  built on the **meta device** so a 7B model needs no download/RAM); `probe`
  (the (A2) consumer-metric quantizer-family probe on a `.npy` batch or a
  labeled `--demo` — the calibration-time check for the v1.2.0 KV-keys class);
  `plan embeddings` (auto_compress + Pareto frontier + a **rank-certificate
  preview**) and `plan kv` (`AutoConfig` key/value policy + risk flags);
  `certify` (a **distribution-free rank certificate** as a provenance-stamped
  `certificate.json`, gating on a positive or `--min-tau` floor); `replay`
  (executes claim reproductions from `claims.yaml` through a shared harness,
  checks `results.json` against `expected` ranges, gates the exit code); and
  `monitor` (`QualityMonitor` metrics as JSON / Prometheus / text). **Coherence
  rule:** every command's acceptance signal is rank fidelity / the (A2) consumer
  metric / a distribution-free certificate — never reconstruction cosine on its
  own; cosine appears only as a labelled secondary diagnostic, and where it is
  the base signal (`monitor`) it is guarded by the (A2) tangential-fraction /
  radial-drift statistics. Pure `argparse` — the core install stays numpy-only;
  `trace` needs `[torch]` + transformers and `replay` needs `[yaml]`, both
  imported lazily. Ships `claims.yaml` (the reproduction ledger) and
  `benchmarks/replay_smoke.py` (a CPU/seconds Track-1 recall@10 reproduction:
  ≥0.80 at >10× compression, the metric retrieval consumes — not cosine).
  Registered as the `tqp` script; `turboquant-pro` remains the AutoConfig entry
  point. Guide: `docs/CLI.md`. Covered by `tests/test_cli.py` (65 tests:
  dispatch, exit-code contracts, output content, arg parsing,
  plugin/probe/plan/certify/replay error paths, the probe's KV-keys
  recommendation, the plan's rank-over-cosine acceptance, certificate provenance
  + gating, replay verdicts, and meta-device `trace`).
- **M4 cache dispatch** — `TurboQuantKVCache.fused_decode` now routes
  per-channel key pages through the fused compute-on-codes path (previously
  decompress-then-attend). Each cold page gets a `PreparedPCKBlock`
  (`kv_fused_pck`) built **once per flush** — key codes unpacked, grid
  parameters and the token-major outlier CSR built, value codes/norms staged,
  device-resident on GPU — and reused every decode step; per call only the
  O(H·d) query projections remain. Exact vs decompress-then-attend across all
  zero-point modes, outlier fractions, and multi-page + hot-window merges
  (`tests/test_kv_fused_pck.py::TestCacheDispatch`). nuq grids, structured
  rotations, and off-envelope head dims fall back to reconstruction
  automatically. Measured on GV100 (H=8, d=128, NF4+2% outliers): steady-state
  decode **2.0× @2k / 5.6× @8k / 12.5× @32k** over decompress-then-attend,
  exact to ≤6e-8. See `docs/DESIGN_fused_kv_decode.md` §8.5.
- **`ModelCompressor.quantize_weights(rope_aware_k=True)`** — weight PTQ
  (uniform symmetric per-output-channel absmax over FFN + attention Linears)
  with the §2.3 mechanism of
  `docs/notes/projection_sensitivity_deconfounded.md` wired in as the
  default: the long-wavelength (DC) RoPE rows of `W^K` — read from the
  model's own `inv_freq` buffer (rope_scaling included), `rope_theta`
  fallback — are kept full-precision (`k_protect_bits=8` for mixed-precision
  instead). Measured basis: at 3-bit on Llama-3.2-3B, protecting the longest
  octile (12.5% of K rows, ~0.4% of attention weights) recovers 87% of the
  functional damage; the coupling replicates at 25× smaller amplitude on
  Mistral-7B. Helpers `rope_protected_rows` / `quantize_weight_rows`
  exported from `model_compress`; graceful degrade (warning, no protection)
  for non-rotary models. Incident → instrument, weight-space edition.
  **Validated end-to-end** through the shipped path
  (`experiments/validate_rope_aware_k.py`, run as an NRP batch Job on an
  L40S — cross-hardware vs the GV100 the mechanism was measured on):
  K-only 3-bit out_kl 0.0994 protected vs 0.7352 unprotected — **86.5%
  recovery against the pre-registered ~87%**, matching the probe to the
  third decimal. `k_protect_bits=8` is indistinguishable from
  full-precision protection (the fix costs ~0.16 bits/weight averaged over
  Q/K/V/O). Honest boundary: at whole-model 4-bit the option buys only
  ~2.5% (V/O dominate there, per the note's §2.2) — `rope_aware_k` earns
  its keep at ≤3-bit K.
  Results: `experiments/results_matched_bit/validate_rope_aware_k_Llama-3.2-3B.json`.
- **Hadamard rotation (opt-in).** `TurboQuantPGVector(..., rotation="hadamard")`
  and `PCAMatryoshka.with_quantizer(..., rotation="hadamard")` select a randomized
  Fast Walsh-Hadamard rotation — orthogonal, applied in `O(dim log dim)` instead of
  materializing and multiplying a `dim × dim` matrix. Requires a power-of-two `dim`
  (raises a clear `ValueError` otherwise). The default remains `rotation="qr"`, which
  is exactly the previous behavior. `ADCIndex` reproduces the exact reconstruct-cosine
  under the Hadamard rotation (verified to `< 2e-4`).
- **TQE format v2.** A self-describing `rotation` byte is recorded so a reader
  reconstructs the exact rotation with no out-of-band metadata. Writers emit v2 **only**
  for non-default rotations; the default `"qr"` still serializes as the byte-identical
  20-byte v1 record, so existing data and readers are unaffected. `decompress_embedding`
  now guards against a rotation mismatch instead of silently mis-decoding. Spec:
  [`docs/FORMAT_SPEC.md`](docs/FORMAT_SPEC.md).

### Changed
- **Release-surface docs de-drifted (v1.8.0 coherence-release prep).** The
  phased roadmap now carries **live status** — Phases 1 (the `tqp` CLI) and 4
  (the planner) are marked shipped-on-master, 2 (certificate schema) and 3 (claim
  replay) partial with the open hardening named, and Phase 5 explicitly *not*
  met because `tqp-bnb` is an **in-tree incubator**, not an external plugin — so
  the repo no longer reads as less finished than it is. `docs/api-stability.md`
  now lists all runtime extras (`gpu`/`faiss`/`pgvector`/`nats`/`vllm`/`fast`/
  `torch`/`yaml`) with tiers, and states the plugin API stays Experimental until
  a true out-of-tree plugin passes conformance.
- **Docs + `tqp plan embeddings` de-cosined for coherence.** A docs audit found
  the last acceptance-as-cosine framing outside the monitor: `tqp plan
  embeddings` defaulted `--target` to `cosine > 0.95` and its `plan.json` note
  called the cosine/ratio search "a library limitation" — both stale now that
  `auto_compress` measures real `recall@k`. The default is now
  `recall@10 >= 0.90`, the note explains the frontier ranks on the target metric
  (measured recall when it is a recall target), and `docs/CLI.md` was corrected
  (monitor exit code gates on `is_healthy` = cosine floor **and** (A2)
  noncollapse; plan example leads with recall). Also fixed a false
  cosine⇒ranking equivalence in the Atlas expansion plan. The remaining cosine
  mentions across the docs are legitimate diagnostics (benchmark columns, per-bit
  fidelity, the "cosine is not a recall proxy" warnings) and were left as-is.
- **Quality monitor health now incorporates the (A2) signal, not cosine alone.**
  `QualityMonitor.is_healthy` (and the alert, and the `tqp monitor` exit code) had
  gated purely on `mean_cosine >= quality_floor`, while the module *computed* the
  (A2) tangential-fraction stream it says catches "ranking damage cosine cannot
  see" — and never used it in the verdict. Health now also requires (A2)
  noncollapse: a self-calibrating guard trips on a significant *downward* drift of
  the tangential stream (norm-dominated regime), and an opt-in `tangential_floor`
  (constructor + `tqp monitor --tangential-floor`) adds a hard level gate. No-op
  when the statistic is disabled (`tangential_reservoir=0`) or too sparse. This
  closes the last acceptance path that gated on reconstruction cosine, so every
  `tqp` component now shares one coherent accept signal (rank fidelity / (A2) /
  distribution-free certificate).

### Fixed (Tier-0 soundness audit)
- **GPU fused rotate+quantize produced garbage codes.** The 2/3/4-bit fused
  kernels cached the wrong operand (each thread stored its own output column of
  `Pi_T` but read it as if indexed by the contraction variable), so every output
  column got the same bogus diagonal sum. Rewritten to tile the input row into
  shared memory and contract against `Pi_T[:, out_col]` correctly; GPU batch
  compression now matches the CPU path exactly (`test_cuda_compress.py` 25/25 on
  a GV100, was 18 failing). This was the default GPU compress path; the bug hid
  because the equality test needs CuPy + a GPU, absent from CI.
- **Acceptance metrics no longer alias reconstruction cosine.** `auto_compress`
  answered a `recall@k` target with mean cosine (`# approximate`) — the exact
  blind-metric failure the project warns about. Recall targets now measure *true*
  recall@k (exact vs. reconstructed rankings, via `compute_recall_at_k`), the
  Pareto frontier and unmet-target fallback rank on the target's own axis, and an
  unmeasured metric raises instead of silently substituting cosine.
- **TQE format seed decoupled from its record → silent wrong decode.** `pack`
  took `seed` as a free argument defaulting to 42, unrelated to the embedding it
  serialized, so `pack(ce)` could stamp a seed that rebuilds a *different*
  rotation/codebook on decode. `CompressedEmbedding` now carries `seed`, `pack`
  reads `ce.seed` by default, `unpack` returns it on the object, and both reject
  `bits ∉ {2,3,4}`.
- **`ADCIndex.add()` silently dropped earlier batches.** It assigned rather than
  appended, so `index.add(a).add(b)` kept only `b` despite the accumulating name
  and fluent return. Now concatenates; incremental indexing reproduces one-shot
  codes exactly.
- **`backend.to_numpy` crashed on bfloat16.** NumPy has no bf16 dtype, so
  `.numpy()` raised `TypeError`; now falls back to a lossless float32 upcast.
- **Activation-space weight compression crashed on non-square layers.** The basis
  spans a layer's *output* space, but the code computed `W @ V^T`, which requires
  `in == out` — i.e. it never worked on the FFN matrices it targets. Now projects
  output rows (`Vk^T (Vk W)`), skips mismatched bases, and its docstring/log no
  longer imply a size/latency reduction the dense writeback does not deliver. The
  rank-ratio denominator was also corrected from `max(shape)` to `min(shape)`
  (effective rank is bounded by the smaller dimension), which had over-recommended
  compression on non-square weights.
- **Plugin conformance tightened.** The affine check — an *algebraic* equality
  that gates fused-decode safety — used a flat `5e-3` absolute tolerance loose
  enough to pass a subtly-wrong grid mapping; it is now scale-relative
  (`max(1e-4, 1e-5·peak)`). The packed check no longer passes vacuously when a
  plugin silently ignores `packed=True` (it must produce a container that reports
  itself packed or serializes distinctly).
- **`rank_certificate` over-claim removed.** The docstrings said "no
  distributional assumptions whatsoever"; the default robust `measure_kappa`
  (2.5/97.5 trim) is *conditional* on trimming ~5% and holds for the central 95%,
  not unconditionally. Documented the strict-vs-robust regimes honestly.
- **`ADCIndex` silent mis-scoring under a whitened PCA.** When built from a
  `whiten=True` pipeline the database projection was whitened while the query terms and
  reconstruction norm were not, so scores were wrong. The scorer now restores the
  per-component `sqrt(eigenvalue)` factor and is exact for both `whiten` settings.
  `whiten=False` remains the recommended operating point for retrieval (whitening
  equalizes PCA modes and lowers recall).

### Changed (review-response hygiene)
- **Packaging:** added the missing `torch` optional extra
  (`pip install turboquant-pro[torch]`) that `operator_trace`'s error message and
  the backend docs already referenced; also included in `[all]`.
- **`torch_decode` documented precisely** as a *torch attention reference after
  host-side reconstruction* — the dequant is host NumPy and only the attention
  math runs on-device; it is not a zero-copy / fused on-device decode.
- **`operator_trace` routing wording** sharpened: `GATE_SELECTION` reads the
  relative order/margins of gate logits (common-mode shift is free; per-expert
  scale/offset error moves margins and flips selection), removing the apparent
  "margin vs magnitude" contradiction with the `operator_sensitivity` note.
- **Conformance contract** reconciled: `docs/DESIGN_hardware_and_plugins.md` now
  matches `plugin_conformance.py` — the core kit is the container contract only;
  instrument smoke (certificate/(A2) probe) is explicitly a separate
  corpus-shaped `instrument_conformance` concern.
- **Docs de-drifted:** `CODE_QUALITY.md` / `COMPREHENSIVE_ANALYSIS.md` stopped
  asserting a stale "397 tests" and checked off the now-shipped versioned format
  spec (`docs/FORMAT_SPEC.md`); the exact suite size is a `pytest --co` command,
  not a pinned number.
- **Release hygiene:** cut the **v1.7.0 GitHub Release** (marked *Latest*) from
  its existing tag — previously only tags v1.5.1/v1.6.0/v1.7.0 existed and the
  Releases UI still badged v1.4.3 as latest.

## 1.7.0 — 2026-07-15

Operator-dependent quantization for hybrid / state-space architectures: the
(A2) sensitivity analysis for the two regimes beyond attention — MoE routing
and SSM state decay. Every boundary below is *measured* on synthetic operators
before it is acted on (the formal derivations belong to the theory paper);
where the data said MSE was already optimal (consumer-weighted codebooks) we
reported no win rather than manufacture one.

### Added
- **`operator_sensitivity`** — the (A2) analysis for `GATE_SELECTION` and
  `STATE_DECAY` (the regimes `operator_trace` added for MoE/SSM):
  - **Routing (gates):** selection is carried by the **margin**, not the
    magnitude. `routing_margins` (top-k boundary gap), `differential_fraction`
    (the routing analog of `tangential_fraction` — common-mode logit error is
    free, only the differential component flips selection), and
    `routing_sensitivity` / `predict_routing_flips`. Measured: at 4-bit gate
    quantization, low-margin tokens flip ~88× more than high-margin ones.
  - **Recurrences (SSM decay):** the **slow (long-memory) channels are
    fragile** and the error **compounds over the sequence** — the recurrent
    analog of the RoPE-slow-channel key finding. `decay_gain` (`1/(1-a)`),
    `decay_time_constant`, `decay_sensitivity` (grows toward `a→1` and with
    seq-len), and `quantize_decay(basis="log_tau")` — quantizing the decay in
    the log-time-constant basis cuts state drift **5–6× vs linear at matched
    bits**, the SSM analog of NF4-for-keys. Measured: a fixed decay error is
    amplified ~28–52× more in slow than fast channels.
  - Write-up + honest scope: `docs/notes/operator_sensitivity_ssm_moe.md`.

## 1.6.0 — 2026-07-15

Toward human-out-of-the-loop, operator-dependent quantization: the (A2)
consumer no longer has to be *declared* — it is *inferred* from the model.

### Added
- **`operator_trace`** — an operator-regime classifier that maps every
  parameter tensor to the operator its output flows into (`SOFTMAX_SCORE`,
  `LINEAR_RESIDUAL`, `GATE_SELECTION`, `STATE_DECAY`, `NORM`) and, from that
  regime, to its (A2) quantization discipline — turning the manual "keys feed
  softmax, V/O write the residual" reasoning into a pass. Two combined
  front-ends: a **structural** classifier (module type + name; always
  available) and a best-effort **torch.fx** graph pass that backtraces the
  *sink* operators (softmax / topk / cumsum-scan) to the `Linear` layers that
  feed them — so it tags the score/gate/state tensors even when the names are
  obfuscated, the capability needed on an *unseen* architecture. The
  regime→discipline table encodes the operator-dependent flip: the same
  attention projection's **weights** are the robust, symmetric side under
  weight PTQ while its **cached keys** are the fragile per-channel+DC side
  under activation quant (`QuantTarget.WEIGHT` vs `KV_ACTIVATION`).
  `trace_operators` / `recommend_quantization` are the entry points; unknown
  tensors default to the conservative per-channel+zero-point discipline.
  `GATE_SELECTION`/`STATE_DECAY` regimes seed the SSM/MoE (item 3) work.
  Write-up: `docs/notes/operator_trace.md`.

## 1.5.1 — 2026-07-15

Theory-to-practice round: the companion paper's v0.8 results
([the-angular-observer](https://github.com/ahb-sjsu/the-angular-observer))
land as instruments, following the house pattern of turning each incident
into an instrument — now joined by a behavioral-equivalency metric answering
*The Illusion of Equivalency* (Rababah et al., arXiv:2607.08734).

(1.5.0 was an incomplete release built from a partial tree and is superseded/
yanked; 1.5.1 is the first release carrying the full tree below.)

### Added
- **`behavioral_agreement`** — a decision-level quantization-quality metric
  answering the *illusion of equivalency*: aggregate accuracy can be
  preserved while individual decisions churn. Ships `flip_rate` (symmetric
  McNemar split — regressions **and** recoveries), prediction-level
  `behavioral_agreement`, and a `noise_floor` control (churn between two
  near-lossless requantizations) so drift is reported as *excess over floor*
  with a z-score — fixing Correctness Agreement's two defects (bounded by
  `min(acc)`, blind to recoveries; no noise-floor control). scipy-free.
  The de-confounded companion experiment
  (`experiments/matched_bit_projection_sensitivity.py`) shows that at matched
  bits, weight-space drift is equal across Q/K/V/O while **V/O are
  functionally 2.3–6× more quantization-sensitive than Q/K** across three
  architectures (Qwen2.5-1.5B, Gemma-3-4B, and the paper's own Mistral-7B) —
  reversing the paper's ranking. Write-up:
  `docs/notes/projection_sensitivity_deconfounded.md`.
- **`rank_certificate`** — distribution-free rank-agreement floors for
  compressed retrieval (a shipped theorem): measured robust distortion κ,
  one-pass corpus concentration μ̂(κ), guaranteed floors Kendall τ ≥ 1−2μ̂ and
  Spearman ≥ 1−3μ̂ (Daniels), `max_certifiable_kappa` as the per-corpus
  vacuity threshold. `autotune` results now carry `kappa` / `mu_hat` /
  `tau_floor` / `rank_certified` per operating point — a vacuous certificate
  is the principled "exact reranking required" signal, derived per corpus
  instead of the fixed 2×/5×/10× menu.
- **`a2_probe`** — the (A2) consumer-metric probe: calibration-time
  quantizer-family selection against the declared consumer (cosine ranking,
  L2 ranking, attention logits). Reproduces the v1.2.0 KV-keys catastrophe
  on synthetic key statistics as a unit test; `recommend_key_quantizer`
  makes the keys→per-channel decision an instrument, not a memory. Also
  distinguishes and documents the two failure classes: radial-displacement
  (norm-dominated drift, guarded by the streaming statistic) vs
  direction-concentration (the actual keys regime, guarded by the
  end-to-end probe and the `median_unit_displacement` statistic).
- **`QualityMonitor`**: streaming (A2) tangential-fraction statistic over a
  reservoir of recorded originals, with `check_radial_drift()` (scipy-free
  KS), new `stats()` keys `median_tangential_fraction` /
  `radial_drift_detected`, and matching Prometheus gauges.
- `docs/KV_KEYS_FINDING.md`: "The general principle: condition (A2)"
  section, cross-cited with the theory paper (which cites this finding back
  as the scope boundary of the polar move).
- `docs/claims.md`: two new L5 rows (rank certificates; A2 probe/monitor).
- **Two pre-registered theory experiments** (CPU, deterministic, results
  committed): `benchmarks/heat_taper_experiment.py` — at matched total bits,
  an exponentially tapered bit schedule beats hard truncation on single-stage
  recall at constrained budgets (+1.6 pts at 512/768 bits) and certifies a
  non-vacuous tau floor at half the budget hard truncation needs, while raw
  pairwise Spearman marginally favors hard truncation (the boundary,
  documented) — `RESULTS_heat_taper.md`. `benchmarks/hubness_local_scaling.py`
  — a per-vector density quotient on ADCIndex candidates reproduces the
  theory paper's density dissociation in retrieval: +15.7 recall points
  (beating exact rerank) when the anisotropic mean is nuisance, −28 points
  when it is part of the truth — quotient density only when density is
  nuisance; `RESULTS_hubness_local_scaling.md`.
- **RoPE-offset frequency structure measured** (`benchmarks/
  rope_offset_frequency.py`, run on the atlas GPU host; `RESULTS_rope_offsets.md`):
  the per-channel DC offset that asym-NF4's zero-point absorbs is
  RoPE-frequency-structured — |offset| vs rotary wavelength at pooled Spearman
  0.91–0.98 across Qwen2.5-1.5B/7B/14B and Mistral-7B, with 96–99% of offset
  mass in channels whose wavelength exceeds the context window. Closes the
  GQA-collapse causal chain (structural DC + codebook waste + GQA error
  amplification) and motivates a deterministic, calibration-free
  frequency-derived zero-point. Folded into the TMLR draft
  (`paper/kv_tmlr/main.tex`, "Where the offset lives"). Includes a recorded
  config gotcha: transformers 5.x can hide `rope_theta` in the
  rope-parameters dict; the corrected read is in the script.
- **Deterministic zero-point validated** (`benchmarks/deterministic_zeropoint.py`,
  GPU host; results appended to `RESULTS_rope_offsets.md`): a zero-point
  computed purely from weights + config (k_proj bias through the
  position-averaged rotation) matches calibrated asym-NF4 on WikiText-2
  perplexity (12.533/9.179 vs 12.534/9.155 on Qwen2.5-1.5B/7B; fp16
  12.234/9.057; symmetric NF4 collapses to 30.96/241.3) — zero calibration
  data, zero stored per-channel metadata. Sparse zero-points on the
  config-identified DC channels alone slightly beat dense calibration at
  ~33% less metadata. Bias route is Qwen-family-specific (Mistral has no
  k_proj bias); folded into the TMLR draft's mechanism section.
- **LongBench confirmation of the deterministic zero-point** (GPU host, full
  200-sample qasper, published protocol, `tq_zp_lb_shard.py`): calibrated
  asym-NF4 anchor 42.35 (published 41.91 — harness parity), config-sparse
  zero-point 42.66, bias-derived (zero-calibration) zero-point **43.36**
  (fp16 43.77; symmetric NF4 4.69). Both calibration-lean variants beat
  dense calibration at the task level; folded into RESULTS_rope_offsets.md
  and the TMLR draft.
- **`PerChannelKV` zero-point modes shipped** (`zero_point=` "calibrated" |
  "sparse" | "bias"): the LongBench-validated calibration-lean zero-points
  are now library features, not just benchmark results. "bias" derives the
  zero-point from the model's k_proj bias through the position-averaged
  rotation — zero calibration data AND zero stored zero-point metadata
  (recomputed at decode; container carries zp_mode/rope_theta/position_start
  with backward-compatible defaults). "sparse" stores calibrated means only
  for the config-identified DC channels (~1/3 less zero-point metadata).
  Plumbed through `TurboQuantKVCache` (`key_zero_point` / `key_rope_theta` /
  `key_k_bias`), with cold flushes passing their absolute start position.
  New helpers `PerChannelKV.rope_averaged_bias` / `dc_channel_mask`.
  18 new tests (`tests/test_zero_point_modes.py`), synthetic ground truth
  built with an independent rotation implementation.
- **`AutoConfig`: "bias" zero-point is the Qwen-family default.** New
  `key_zero_point="auto"` field resolves to `"bias"` for Qwen-family models
  when the layer's k_proj bias is supplied to `build_cache(k_bias=...)`
  (and degrades gracefully to `"calibrated"` with an info log when it is
  not; explicit `"bias"` without a bias raises). New duck-typed helper
  `AutoConfig.extract_k_biases(model)` collects per-layer biases from an
  HF-style model without requiring torch. Non-Qwen families are unchanged.
- **Public-data replications of the two theory experiments** (BGE-M3 over
  WikiText-2, public model + text; `embed_wikitext_bge.py` regenerates the
  corpus). Heat-taper: the synthetic result does NOT replicate -- hard
  truncation wins every metric at every budget on the real spectrum, and the
  boundary is quantified (taper wins iff spectral effective rank << bit-head
  width: synthetic eff-rank 13.6 vs BGE 136.7) -- `heat_taper_public.py`,
  documented per the pre-registration in RESULTS_heat_taper.md. Hubness: the
  density dissociation CONFIRMS out-of-sample -- plain quotient -5.9 recall
  pts (observed-truth regime, as predicted before the run), while correcting
  only the compression-induced density shift (mu_recon - mu_orig, nuisance
  by construction) is safe (+0.3 pts) -- `hubness_public.py`,
  RESULTS_hubness_local_scaling.md; delta-centering is the variant to ship.
- **M4 fused decode: per-channel keys with dense-sparse outliers**
  (`kv_fused_pck.py` reference + `fused_decode_pck` CUDA kernel in
  `kv_kernel.py`; design in `docs/DESIGN_fused_kv_decode.md` section 8). Keys
  enter attention only through q.k, so the whole per-channel format becomes
  score terms: q.mu bias (all three zero-point modes fold here), per-channel
  weights x 16-entry grid (no shared LUT), and outliers as token-major-CSR
  score DELTAS applied by a warp-cooperative pass -- the dense loop never
  branches, divergence is bounded to ~3-entry rows. Exact vs
  decompress-then-attend across every key variant (15 tests, CPU + GPU;
  kernel max err 8e-8 on GV100) and 2-6x faster end-to-end than
  decompress-then-attend even with per-call CSR rebuild.
- README: component-map mermaid gains a "Guarantees & guardrails" subgraph
  (RankCertificate → autotune; a2_probe → keys family), How-It-Works gains
  the instrumented-boundary paragraph, Production/API/Highlights sections
  updated; `docs/api-stability.md` lists the new modules as Beta.

## v1.4.3

Documentation patch (no library API changes).

### Changed
- Removed meta-commentary from the README and docs (text about search indexing / release history /
  review process rather than the software itself).
- **Library-growth table**: the v1.4.x row now uses the same **pytest-collected item count** (514) as
  the earlier rows. A prior row briefly showed the raw `def test_` function count (~445), which looked
  like a regression but was just a different, smaller metric — no tests were removed (function count
  went 429 → 446 across 1.4.0 → 1.4.3). Footnote clarified.

## v1.4.2

Version-coherence and positioning patch (no library API changes).

### Fixed
- **Version coherence.** `CITATION.cff` was left at 1.4.0 after the 1.4.1 release; all current-version
  declarations now agree (`pyproject.toml`, `turboquant_pro/__init__.py`, `CITATION.cff`, PyPI). The
  "v1.1.0" seen in some search crawls is stale indexing of the historical "Release v1.1.0" commit — no
  current file declares 1.1.0.

### Changed
- README "Not to be confused with" states plainly that turboquant-pro is **distinct from the
  `turboquant` package focused on HuggingFace KV-cache compression** (the Google/ICLR TurboQuant
  KV-cache algorithm); the original TurboQuant paper is about online vector quantization, and here that
  quantizer is one component of a retrieval-first toolkit.

## v1.4.1

Documentation, reproducibility, and positioning release (no library API changes) — publishes the
three rounds of external review response to PyPI so the public page matches the repo.

### Added
- **`benchmarks/canonical_embedding.py`** — one tested harness running every embedding method
  (flat / PQ / OPQ / IVFPQ / RaBitQ / PCA-only / TQ-only / PCA+TQ / ADCIndex) at an **identical**
  rerank protocol on public ann-benchmarks data with provided ground-truth; bytes/vec computed
  analytically. Verified end-to-end (all 9 methods).
- **`notebooks/claims/`** — one Colab notebook per evidence-ladder claim (`00` flagship canonical
  SOTA table; `01`–`04` embedding/CPU incl. an OOD anisotropic/heavy-tailed stress test; `10`–`12`
  KV-cache/GPU), each embedding the verified harness. `_gen_notebooks.py` regenerates them.
- **`CLAIMS.md`** (repo root) — claim → reproduction table (Claim / Public reproduction? / Dataset /
  Command-or-notebook / Hardware / Status), Track 1 (central, CPU) vs Track 2 (GPU, experimental).
- **`docs/claims.md`** (evidence ladder, L1–L5) and **`docs/api-stability.md`** (Stable/Beta/
  Experimental tiers); **`benchmarks/RESULTS_canonical.md`** (protocol + one-command recipe).

### Fixed
- **`PCAMatryoshkaPipeline.estimate_storage()`** no longer reports hard-coded 1024→384 @ 3-bit
  regardless of configuration. It is now an instance method defaulting to the pipeline's real
  `input_dim` / `output_dim` / `bits` (explicit overrides still accepted); the dimension-agnostic
  form is available as the static `estimate_storage_for(...)`. Regression test in `tests/test_pca.py`.
  (Reported in external review #3.)

### Changed
- **README**: slimmed the dense headline claims paragraph (full list now in `CLAIMS.md` with
  reproduction status); added a **Version** block, an inline API-stability table, and a
  **"Not to be confused with"** section (incl. vLLM's TurboQuant integration) stating what
  turboquant-pro uniquely does; Benchmarks section now opens with the one-*Run all* SOTA pointer.
- **Test count** removed from static prose in favour of the CI badge (single source of truth).

## v1.4.0

### Added
- **Asymmetric (zero-point) NF4 keys — `nf4_asym` / `key_nf4_asym`.** Symmetric NF4 scales
  per channel by abs-max about *zero*; KV keys carry a large per-channel DC offset, so a
  symmetric grid wastes ~half its codes on the empty side. On high-ratio-GQA models this
  error exceeds attention's tolerance and generation **collapses** (Qwen2.5-7B: LongBench
  qasper 43.8 fp16 → **4.7**; WikiText-2 perplexity 7.46 → **74.7**, degenerate repetition).
  `nf4_asym` subtracts the per-channel mean, NF4-quantizes the residual, and adds the mean
  back — one calibration-free codebook robust across architectures.
- **`TurboQuantKVCache.robust()`** — recommended factory: asym-NF4 keys + 2% dense-sparse
  outliers, 4-bit K/V. Prefer it over passing `key_nf4=True` (the fragile symmetric grid).
- **Compact NF4/asym-NF4 storage** — store per-channel scalars (abs-max, and the mean for
  asym) instead of the expanded `(B,H,D,16)` level table. Compression ratio **6.3× → 7.9×**
  (on par with uniform 4-bit), no quality change.
- **Cross-model KV-quant matrix** in `benchmarks/kvquant_matrix/` (Llama-2-7B/13B, Mistral-7B,
  Qwen2.5-7B × fp16/NF4/uniform/asym-NF4; LongBench + WikiText-2), a decision guide, the
  reproducible harness, and a TMLR paper draft.

### Result
- asym-NF4 **ties** symmetric NF4 where NF4 already works (Llama-2-7B qasper 20.81≈20.82;
  Mistral 28.74; both *beat* NF4 on triviaqa and WikiText-2 ppl) and **rescues** the Qwen
  collapse to **41.9 qasper / 7.50 ppl** (+8 over asymmetric uniform; vs NF4's 4.7 / 74.7).
- **No universal best naive codebook:** plain NF4 wins on MHA/low-GQA but collapses at high
  GQA; asymmetric uniform never collapses but loses 5–9 qasper on MHA. asym-NF4 dominates both.
- **Honest limitation:** all 4-bit KV quant (asym-NF4 included) degrades on very-long-generation
  tasks (e.g. 512-token summarization, gov_report/multi_news) as the residual key error
  compounds across the decode — a generation-length effect that affects MHA *and* GQA models.
  *[ERRATUM 2026-08-15: this does not reproduce under `nf4a` as labeled (re-measured gap
  −0.31 vs recorded 13.7, n=40); the degradation is real and larger (26.64) under symmetric
  `nf4` only. See the Errata section at the top of this file and
  `benchmarks/kvquant_matrix/REVAL-2026-08-08.md`.]*

## v1.3.0

### Added
- **Calibration-free key-quality boosters for `PerChannelKV`** (the KVQuant recipe
  without its Fisher/K-means calibration):
  - `nf4=True` — NormalFloat-4 non-uniform levels (fixed codebook, per-channel abs-max
    scale). Better reconstruction than uniform or quantile-NUQ on Gaussian keys.
  - `outlier_frac` — **dense-and-sparse**: keep the top-`frac` magnitude entries per
    channel in fp16. Fixes the outlier-key-channel collapse that uniform low-bit
    quantization inflicts on attention (the LongBench `qasper` regime).
- **`TurboQuantKVCache`** exposes `key_nf4` and `key_outlier_frac` (default off → v1.2.0
  behavior unchanged).
- **Real LongBench task scores** in `benchmarks/RESULTS_longbench.md` (full 200-sample
  splits, Llama-2-7B-chat) + the runner `benchmarks/tq_enh_lb_shard.py`.

### Result
- On `qasper` (outlier-sensitive), per-channel **uniform 4-bit** scores 14.38 vs fp16
  22.06. **NF4 + 2% outliers + sink** recovers it to **20.82** — within 0.24 of KVQuant
  nuq4-1% (21.06) and **exceeding it on `triviaqa`** (83.32 vs 83.16), **with no
  calibration**. Outlier sweep 1%/2%/3% → qasper 20.23/20.82/20.67, so **2% is the sweet
  spot**; ship `outlier_frac=0.02`.

## v1.2.0

### Added
- **`PerChannelKV`** — per-channel quantizer for KV-cache **keys** (asymmetric uniform,
  optional non-uniform/NUQ, with 2/3/4-bit packing). This is the **correct architecture
  for keys**, replacing PolarQuant on the key path.

### Fixed (significant)
- **KV-cache keys no longer destroy generation.** PolarQuant's per-vector normalization
  is near-lossless for *values* but **catastrophic for keys**: it preserves each key's
  norm and quantizes its *direction*, discarding the per-channel scale that attention's
  `softmax(Q·Kᵀ)` depends on. Measured on Qwen2.5 (post-RoPE keys, perplexity):
  PolarQuant-K4 keys → ppl ≈ 10⁴ (yet reconstruction 0.095!), per-channel-K4 keys →
  ppl ≈ 15 (near fp16). Confirmed on 1.5B + 7B, at 512 + 4k context.
- **`TurboQuantKVCache` now uses `PerChannelKV` for keys by default** (`per_channel_keys=True`,
  values stay PolarQuant). Opt back to legacy with `per_channel_keys=False`.

### Note
- Reconstruction fidelity (cosine-sim / attention-output error) is *anti-correlated* with
  perplexity for keys, so the prior reconstruction-only benchmarks could not detect this.
  A **generation/perplexity** benchmark is added (`benchmarks/benchmark_kvcache_postrope.py`,
  `benchmarks/kv_quant_shootout.py`). See `docs/KV_KEYS_FINDING.md`.

## v1.1.0

### Added
- **`ADCIndex`** — fast compressed-domain search (asymmetric-distance scan over the
  packed codes). Optional AVX2 kernel (`turboquant_pro/_adc`, build with
  `pip install turboquant-pro[fast]` + `python -m turboquant_pro._adc`) with a correct
  numpy fallback. ~3700 qps at recall@10 0.9995 (7.9× over flat reconstruct).
- **Fused KV-decode kernel** — `turboquant_pro.kv_kernel` (split-K CUDA flash-decode)
  and `turboquant_pro.kv_fused` (reference + hot/cold online-softmax merge), wired into
  `TurboQuantKVCache.fused_decode`. Beats decompress-then-attend up to 13× at 32k
  context; exact to ≤4e-7.
- **`PCAMatryoshka.suggest_output_dim`** — variance-aware truncation-dim selection.
- **`turboquant_pro.format`** — TQE1 versioned, self-describing compressed-vector
  container (`pack`/`unpack`/`pack_batch`/`unpack_batch`); spec in `docs/FORMAT_SPEC.md`.
- Public ANN benchmarks across text **and vision** (GloVe-100, NYTimes-256,
  deep-image-96) with honest scope; `COMPREHENSIVE_ANALYSIS.md`.

### Changed
- **AutoConfig defaults keys to 4-bit.** The `compression` preset moves K3/V2 → K4/V2.
  Keys amplify quantization error through the attention softmax; 4-bit keys roughly
  halve the per-layer attention error vs 3-bit on real Qwen2.5-7B activations
  (`benchmarks/RESULTS_longbench.md`). Only `extreme` drops keys below 4-bit.
- Corrected citations repo-wide against arXiv (TurboQuant 2504.19874, PolarQuant
  2502.02617, QJL 2406.03482); removed a fabricated title.

### Notes
- The AVX2/CUDA kernels are optional accelerators with CPU/numpy fallbacks; the
  pure-Python wheel installs everywhere.

## v1.0.0
- Learned codebook fine-tuning (`LearnedQuantizer`), multi-modal presets
  (`ModalityPreset`), production observability (`QualityMonitor`).
