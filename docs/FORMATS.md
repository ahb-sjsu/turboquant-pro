# Formats at a glance

The six on-disk / in-contract formats TurboQuant Pro ships, side by side. Each is
**versioned** and **self-describing** — a reader reconstructs the data with no
out-of-band metadata — because a format that drifts is not an industry-standard
tool. Full specs are linked per section.

| Format | Magic | Version field | What it holds | Integrity | Spec |
|---|---|---|---|---|---|
| **TQE1** record | `TQE1` | `uint8` (1, 2, 3) | one compressed embedding/KV vector | length-checked | [FORMAT_SPEC.md](FORMAT_SPEC.md) |
| **TQIX** index | `TQIX` | `uint16` (1, 2, 3, 4) | a whole persisted ADC index | **CRC32 per section** | [index_file.py](../turboquant_pro/index_file.py) |
| **Plugin** container | — (in-memory) | plugin-defined | one quantizer's compressed output | conformance kit | [PLUGINS.md](PLUGINS.md) |
| **TQPW** packed weights | `TQPW` | `uint16` (1) | a planned model's weight codes + grid | **CRC32 per section** | [PACKED_WEIGHTS_SPEC.md](PACKED_WEIGHTS_SPEC.md) |
| **Certificate** JSON | `schema` field | `schema_version` int | a distribution-free rank floor | JSON Schema + golden | [CERTIFICATE_SPEC.md](CERTIFICATE_SPEC.md) |
| **Fuzz evidence** directory | `case.json` | `schema_version` int | one geometry-aware retrieval finding | SHA-256 per payload | [FUZZ.md](FUZZ.md) |

---

## 1. TQE1 — the compressed-vector record

The atom: one embedding (or KV vector) as a self-describing little-endian record.
`version==1` is the 20-byte default (`"qr"` rotation, byte-identical to early
releases); `version==2` inserts a rotation byte; `version==3` inserts a rotation
byte and a codebook byte (`17  1  cb  uint8 (0=legacy, 1=lloyd-max)`, header 22
bytes) and is written only for a non-legacy codebook.

```
v1 (20-byte header)                       v2 adds one byte:
 off  sz  field                            off sz field
 0    4   magic   b"TQE1"                   16  1  rot  uint8 (0=qr, 1=hadamard)
 4    1   version uint8 (==1)               (codelen + codes shift by 1)
 5    1   bits    uint8 (2|3|4)
 6    2   dim     uint16   (quantized dim)
 8    4   seed    uint32   (reproduces the rotation)
 12   4   norm    float32  (per-vector L2 norm)
 16   4   codelen uint32
 20   ..  codes   codelen bytes (bit-packed indices)
```

- **Codebooks:** `legacy` (v1/v2, the default) and `lloyd-max` (v3 only). The
  legacy table is not the Lloyd-Max quantizer at 3 and 4 bits; it is frozen because
  stored data depends on it. Both tables are listed by value in
  [FORMAT_SPEC.md § Codebooks](FORMAT_SPEC.md#codebooks).
- **Self-describing decode:** `bits`, `dim`, `seed`, `norm`, rotation, and codebook travel
  *with* the record, so `unpack(buf)` reconstructs it with no side metadata (a wrong
  seed silently decodes to a different vector — so it must never live out-of-band).
- **Rotation from the seed:** drawn from a frozen generator specified in
  [FORMAT_SPEC.md § Rotation derivation](FORMAT_SPEC.md#rotation-derivation)
  (`turboquant_pro/frozen_rng.py`), not from NumPy's random streams. The dense `qr`
  rotation decodes to within rounding across machines; the others bit for bit.
- **Batches:** `pack_batch` concatenates records back-to-back; `record_size` walks
  them. No container header — TQIX is the container.
- **Forward compat:** readers reject an unknown `version` and may ignore trailing
  bytes after `codes` within a record.

### Compact rows: pgvector `bytea` and the NATS wire

Two places store a record without TQE1's header, to save its bytes. Neither
names the seed, rotation or codebook, so **both ends must agree on them out of
band**; a reader with other parameters would decode garbage, which is why the
decoder now refuses a record whose dimension, bit width, seed, rotation,
codebook or code length differs from its own (issue #348).

- **pgvector `bytea`** (`CompressedEmbedding.to_pgbytea`): `[float32 norm][codes]`,
  little-endian, codes packed as in TQE1. `from_pgbytea(data, dim, bits, seed=,
  rotation=, codebook=)` takes the writer's parameters and checks the row's
  length against `dim` and `bits`. `to_pgbytea(self_describing=True)` stores a
  full TQE1 record instead, and `from_pgbytea` reads either.
- **NATS wire** (`turboquant_pro.nats_codec`): `[u8 version=1][u8 bits][u16 dim]
  [f32 norm][codes]`. The codec on each side is built with the same seed,
  rotation and codebook.

### `tqvector` (the PostgreSQL extension): not TQE1

The `pgext` extension's `tqvector` type has its own storage and is **not**
interchangeable with TQE1 records or with `TurboQuantPGVector`'s bytea rows. A
value is the serde encoding of `TqVector` (`pgext/src/types.rs`: `dim: u16`,
`bits: u8`, `norm: f32`, `data` (codes), `seed: u32`, `format_version: u8`),
which pgrx stores as CBOR. Rows written before `seed` and `format_version`
existed decode with seed 42 and version 0. The rotation comes from a 32-bit LCG
(`x <- 1664525 x + 1013904223`) through Box-Muller: a dense rotation by modified
Gram-Schmidt up to 512 dimensions, seeded sign flips above
(`pgext/src/compress.rs`, which is the definition). `dim` is 1 to 65,535;
`tq_compress` refuses anything else (issue #370). To move vectors between the
extension and the Python library, decompress and compress again.

### TQHNSW: the compressed HNSW graph file

`CompressedHNSW.save` writes `TQHNSW02`: a fixed header (`M`, `ef_construction`,
top layer, entry point, record count, `u16 dim`, `u8 bits`, `u32 seed`), then the
rotation and codebook names (each a `u8` length and UTF-8 bytes), then one record
per node (`i32 id`, `f32 norm`, codes, and each layer's neighbour list,
ANS-coded). `load` refuses a quantizer whose dimension, bit width, seed,
rotation or codebook differs from the header, and a record whose code length
does not match. `TQHNSW01` files, which name no rotation or codebook, still
load; for them the caller's quantizer is taken on trust.

`append()`/`sync()` add records at the end: the new nodes, and a fresh record
for every saved node whose neighbour lists changed. A node can therefore have
several records; the last one wins, and the header counts records, not nodes.
The records are written and synced before the header, so a crash leaves the old
count and the loader ignores the unfinished tail. `sync()` compacts with a full
atomic save once superseded records outnumber the nodes (issue #346).

## 2. TQIX — the persisted index container

The whole `TQEIndex` on disk: a versioned directory of CRC-checked byte sections.
Fixed 12-byte header, then a section table, then payloads.

```
header (12 bytes)                         directory: n_sections × 56 bytes
 off  sz  field                            off sz field
 0    4   magic   b"TQIX"                   0   32 name    utf-8, null-padded
 4    2   version uint16                    32  8  offset  uint64 (from file start)
 6    2   n_sections uint16                 40  8  length  uint64
 8    4   reserved uint32                   48  4  crc32   uint32 (of the bytes)
                                            52  4  flags   uint32
 then: section payloads, back to back
```

- **Corruption is detected, never silent:** every section carries a CRC32;
  `read_container` raises `IndexCorruptionError` on any mismatch or truncation. A
  single-byte-flip fuzzer guards the invariant "detected, or byte-identical."
  A **memory-mapped** open (`TQEIndex.open(path, mmap=True)`, the default for
  sharded indexes, DuckDB and the console) checks the small sections' CRCs, the
  layout and that every mapped array's declared shape fills its section, but does
  not read the large sections, so a flipped byte inside them is not seen. Pass
  `verify=True` (also on `ShardedIndex.open`) to check their CRCs at open with one
  streaming read, or run `tqp index verify PATH`.
- **Sections lie apart and inside the file:** every section starts after the
  directory, ends within the file and overlaps no other. A reader rejects any
  other layout before reading a payload, so a hostile directory cannot make it
  read one region many times over.
- **Reader rules for the directory:** a section name is UTF-8, at most 32 bytes,
  null-padded, and unique. A reader rejects a file whose directory repeats a name
  or holds a name that is not UTF-8 (`IndexCorruptionError`), rather than letting
  one section shadow another. `reserved` (header) and `flags` (each entry) are
  written as 0 and ignored on read; a change that alters how a section's bytes are
  read must change the version (or the magic), never only a flag, so that a reader
  which ignores the flags never misreads a file.
- **What the version means:** the 12-byte header and the 56-byte entries are the
  same in every version. The version number belongs to the format the magic names:
  index versions 1 to 4 for `TQIX` (below), 1 for `TQPW`. The container reader
  returns it; the format's reader (`TQEIndex.open`, `packed_weights.read`) rejects a
  version it does not implement.
- **Atomic writes:** written to a temp file and `os.replace`d in — a crash mid-write
  never leaves a torn index.
- **Sections the index layer stores:** `meta` (JSON: format version, tool version,
  PCA/quant params, ids/next_id, dtypes), `pca_mean` / `pca_components` /
  `pca_eigenvalues` / `pca_all_eigenvalues`, the ADC payload `codes` / `cnorm` /
  `vrnorm`, `ids`, `tombstones`, and optional `originals` (for exact rerank +
  certify).
- **Versioning:** v1 = implicit positional ids; v2 = explicit ids + tombstone bitmap;
  v3 (new in 1.9.0) = a **lossless compact re-encoding** of the v2 sections —
  reconstruction and rankings are bit-identical to v2 (asserted by tests, not
  sampled). v4 = v3 plus `quant.codebook` in `meta`, written only for a non-legacy
  codebook (`TQEIndex.create(..., codebook="lloyd-max")`, `tqp index create
  --codebook lloyd-max`), so a reader that predates it refuses the file instead of
  decoding its codes against the wrong table. Legacy indexes stay v3.
  `tqp index migrate --to-version 2` upgrades in place, as does
  `TQEIndex.migrate(3)`. See the
  [production lifecycle guide](guides/production_lifecycle.md).
- **v3 compaction (1.9.0):** the payload shrinks four ways without touching
  fidelity — (1) sub-byte quantizer codes are **bit-packed at slot granularity**
  (2 codes/byte at 3–4 bits, 4 codes/byte at 2-bit, vs one byte per code in v2);
  (2) `arange`-reconstructible `ids` are **elided from the file entirely** (a
  `meta` field `ids_arange_start` records the start) and empty tombstones are
  dropped; (3) IVF member sidecars shrink to `uint32`. Measured **24.1 B/row**
  all-in (codes 12 + norms 8 + members 4) vs **41 B/row** for the same layout in
  v2, at 2M rows / 4-bit / `--no-originals` (~1.7× smaller).
- **v3 compatibility:** v1/v2 files keep opening unchanged, and a writer can pin
  `format_version=2` to emit for old readers. On a memory-mapped open a
  `PackedCodes` view unpacks only the rows a probe actually gathers — so packing
  also halves code I/O on the storage-bound path — while a RAM open unpacks once.

### TQIX `meta` and arrays: what every reader agrees on

These hold for the Python and Rust readers alike (issue #368):

- `meta` is UTF-8 JSON whose top level is an object. No object in it may repeat a
  key; readers reject the file rather than pick the first or the last value.
- Array sections are raw C-order bytes, **little-endian**. A `dtype` in
  `meta.arrays` is one of `|b1 |u1 |i1 <u2 <i2 <u4 <i4 <u8 <i8 <f2 <f4 <f8`; anything
  else (a big-endian `>f4`, an object dtype) is corruption. Writers convert to
  little-endian before writing.
- `meta.n_rows` equals the codes section's first dimension, and each array's declared
  shape fills its section exactly.

## 3. Plugin container — a contract, not a byte layout

A quantizer plugin's `compress(x)` returns an **opaque container** of its own
design; the *contract* (not a fixed layout) is what makes it interoperable. The
executable [conformance kit](PLUGINS.md) enforces it:

| Capability | Method(s) | Conformance check |
|---|---|---|
| **Required** round-trip | `compress` / `decompress` | shape, finite, error envelope |
| Bit-packing | `compress(packed=True)`, container `.packed` | packed ≡ unpacked decode, exercised |
| **Affine** (fused decode) | `grid_params` / `codes` / `outlier_csr` | `mu + weight·grid[codes]` (+overlay) ≡ decompress, exactly |
| Serialization | container `to_bytes` / `from_bytes` | byte round-trip ≡ decompress |
| Native dtype | `native_dtype()` | passthrough naming |

A container that exposes the **affine** capability inherits the fused
compute-on-codes decode with zero kernel work (keys enter attention only through
`q·k`, so score equality follows from container equality). See the reference
implementation in
[`tqp-reference-plugin`](https://github.com/ahb-sjsu/tqp-reference-plugin), which
passes roundtrip + packed + affine + serialization.

## 4. Certificate JSON — the durable rank floor

`tqp certify` emits a provenance-stamped, schema-locked JSON. Non-finite
measurements serialize as `null` (never bare `NaN`), so it is always spec-valid.

```jsonc
{
  "schema": "turboquant-pro/rank-certificate",   // format identity
  "schema_version": 1,                            // bumps only on breaking change
  "tool_version": "1.8.0",
  "created_utc": "2026-07-17T…Z",
  "inputs": { "original": {"path","shape","dtype","sha256"},
              "reconstructed": {…} },             // provenance: what was certified
  "params": { "metric": "cosine", "n_anchors": 200, "seed": 0 },
  "certificate": {
    "kappa": 1.02, "mu_hat": 0.06,                // measured distortion + concentration
    "tau_floor": 0.876, "spearman_floor": 0.814,  // GUARANTEED rank floors
    "n_pairs": 2016, "max_certifiable_kappa": 1.19,
    "vacuous": false                              // true => no positive floor
  },
  "interpretation": "…",
  "passed": true
}
```

- **Compatibility promise** ([CERTIFICATE_SPEC.md](CERTIFICATE_SPEC.md)):
  `schema_version` bumps only on a breaking change; fields are additive within v1;
  `null` always means non-finite; provenance (`inputs.*.sha256`, `tool_version`,
  `created_utc`) is guaranteed present.
- **Drift-guarded:** a committed golden fixture is regenerated and compared in CI, so
  the format cannot silently drift.
- **Optional additive sections** (still `schema_version` 1): `task` (declared
  consumer + target), `environment` (tool/python/numpy/platform/git/hardware), and
  `limitations` — plus a `--html` human report. A base certificate carries none of
  them; their presence never bumps the version.
- **What it means:** a floor on rank preservation over the measured pairs (tail
  penalty included, sampling error not), never reconstruction quality — see the [certification guide](guides/certification.md).

## 5. TQPW: packed weights

The stored form of a `tqp.weight_plan/1` encoded by `tqp plan encode-weights`. It uses
the TQIX container under the magic `TQPW`. Sections are a JSON `meta` (names, shapes
and widths), then per matrix its codes and its grid. The codes are one LSB-first
stream at the matrix's own width (1 to 8 bits, the TQE1 packing). The grid is a
float16 `(lo, step)` per row and group of 128 input columns. The payload is exactly the
plan's `stored_bits`. A weight decodes as the float32 `r * step + lo`, one rounding of
an exact value, so every reader gets the same bits. There is a golden file and a
dependency-free reader (`contrib/tqpw_reader.py`). Full spec:
[PACKED_WEIGHTS_SPEC.md](PACKED_WEIGHTS_SPEC.md).

## 6. Geometry profiles and fuzz evidence

`tqp geometry profile` emits `turboquant-pro/geometry-profile` JSON.
Version 2 records the consumer metric used for reverse-kNN occurrence counts, hub strata, and k-to-2k hub stability.
The corpus hash canonicalizes rows to contiguous float32, matching the retrieval target.

`tqp fuzz retrieval` emits a versioned `run.json` and one checksummed directory per retained case.
Each case contains versioned `case.json`, the float32 query, exact and compressed evidence, environment metadata, a replay command, an optional embedded corpus, and `checksums.txt` covering every payload.
Readers reject unsafe or duplicate manifest paths, missing or unlisted files, symbolic links, checksum mismatches, unknown case schemas, and corpus-hash mismatches before evaluation.
The complete field and replay contract is documented in [FUZZ.md](FUZZ.md).

---

Everything here obeys the project's one rule: acceptance is rank fidelity / a
certificate / the consumer metric — **never reconstruction cosine.** See the
[documentation hub](README.md).
