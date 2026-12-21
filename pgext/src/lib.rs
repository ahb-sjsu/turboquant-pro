//! TurboQuant compressed vector type for PostgreSQL.
//!
//! Provides `tqvector` — a compressed embedding type that stores vectors
//! as bit-packed scalar-quantized indices with a separate L2 norm.
//! Supports 2, 3, and 4-bit quantization via PolarQuant + Lloyd-Max.
//!
//! # Usage
//! ```sql
//! -- Single vector
//! SELECT tq_compress(embedding, 3) FROM chunks LIMIT 1;
//!
//! -- Bulk compress a whole table (GPU-accelerated if available)
//! SELECT tq_bulk_compress('chunks', 'embedding', 'chunks_tq', 3);
//!
//! -- Search with cosine distance
//! SELECT id, tqv <=> query_tqv AS dist
//! FROM chunks_tq ORDER BY dist LIMIT 10;
//!
//! -- Search with L2 (Euclidean) distance
//! SELECT id, tqv <-> query_tqv AS dist
//! FROM chunks_tq ORDER BY dist LIMIT 10;
//! ```
//!
//! Copyright (c) 2026 Andrew H. Bond. MIT License.

use pgrx::prelude::*;

pgrx::pg_module_magic!();

mod codebook;
mod compress;
/// The frozen on-disk encoding: golden bytes and roundtrip properties.
/// Test-only, so it costs nothing in the shipped extension (issue #165).
#[cfg(test)]
mod format_tests;
mod gpu;
mod types;

pub use types::TqVector;

// ─── Single-vector functions ─────────────────────────────────────

/// Compress a float4 array to a tqvector.
#[pg_extern(immutable, parallel_safe)]
fn tq_compress(embedding: Vec<f32>, bits: default!(i32, 3)) -> TqVector {
    if bits != 2 && bits != 3 && bits != 4 {
        pgrx::error!("bits must be 2, 3, or 4");
    }
    // tqvector stores the dimension as u16; a longer array used to be stored
    // with its length truncated (65,537 read back as 1).
    if embedding.is_empty() || embedding.len() > u16::MAX as usize {
        pgrx::error!(
            "tq_compress takes 1 to {} dimensions, got {}",
            u16::MAX,
            embedding.len()
        );
    }
    compress::compress(&embedding, bits as u8, 42)
}

/// Decompress a tqvector back to a float4 array.
#[pg_extern(immutable, parallel_safe)]
fn tq_decompress(tqv: TqVector) -> Vec<f32> {
    compress::decompress(&tqv)
}

/// Cosine similarity between two compressed vectors.
#[pg_extern(immutable, parallel_safe)]
fn tq_cosine_sim(a: TqVector, b: TqVector) -> f32 {
    if a.dim != b.dim {
        pgrx::error!("dimension mismatch: {} vs {}", a.dim, b.dim);
    }
    let va = compress::decompress(&a);
    let vb = compress::decompress(&b);

    let dot: f32 = va.iter().zip(vb.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = va.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = vb.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a < 1e-30 || norm_b < 1e-30 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Cosine distance (1 - similarity) for ORDER BY.
#[pg_extern(immutable, parallel_safe)]
fn tq_cosine_dist(a: TqVector, b: TqVector) -> f32 {
    1.0 - tq_cosine_sim(a, b)
}

/// Squared L2 (Euclidean) distance between two compressed vectors.
///
/// Returns ``sum_d (a[d] - b[d])^2`` after decompression. Skips the
/// final ``sqrt`` — for ORDER BY ranking the result is monotone with
/// the true L2 distance, so this is faster when the absolute distance
/// is not needed.
#[pg_extern(immutable, parallel_safe)]
fn tq_l2_distance_squared(a: TqVector, b: TqVector) -> f32 {
    if a.dim != b.dim {
        pgrx::error!("dimension mismatch: {} vs {}", a.dim, b.dim);
    }
    let va = compress::decompress(&a);
    let vb = compress::decompress(&b);

    va.iter()
        .zip(vb.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// L2 (Euclidean) distance between two compressed vectors.
#[pg_extern(immutable, parallel_safe)]
fn tq_l2_distance(a: TqVector, b: TqVector) -> f32 {
    tq_l2_distance_squared(a, b).sqrt()
}

// ─── Metadata functions ──────────────────────────────────────────

#[pg_extern(immutable, parallel_safe)]
fn tq_dim(tqv: TqVector) -> i32 {
    tqv.dim as i32
}

#[pg_extern(immutable, parallel_safe)]
fn tq_bits(tqv: TqVector) -> i32 {
    tqv.bits as i32
}

#[pg_extern(immutable, parallel_safe)]
fn tq_ratio(tqv: TqVector) -> f32 {
    let original = tqv.dim as f32 * 4.0;
    let compressed = tqv.data.len() as f32 + 4.0;
    original / compressed
}

#[pg_extern(immutable, parallel_safe)]
fn tq_norm(tqv: TqVector) -> f32 {
    tqv.norm
}

#[pg_extern(immutable, parallel_safe)]
fn tq_size_bytes(tqv: TqVector) -> i32 {
    (tqv.data.len() + 4) as i32
}

// ─── Batch compress (CPU, amortized rotation) ────────────────────

// Note: tq_compress_batch for arrays of arrays is not practical
// in SQL. Use tq_bulk_compress() for table-level batch compression.

// ─── Bulk compress utility ───────────────────────────────────────

/// A table name as SQL would read it (optionally schema-qualified, quoted
/// parts kept as written), re-quoted part by part by PostgreSQL itself.
fn quoted_relation(name: &str) -> String {
    Spi::get_one_with_args::<String>(
        "SELECT string_agg(quote_ident(p), '.' ORDER BY n) \
         FROM unnest(parse_ident($1)) WITH ORDINALITY AS t(p, n)",
        vec![(PgBuiltInOids::TEXTOID.oid(), name.into_datum())],
    )
    .unwrap_or_else(|e| pgrx::error!("invalid table name {:?}: {}", name, e))
    .unwrap_or_else(|| pgrx::error!("invalid table name {:?}", name))
}

/// A single column name as SQL would read it, re-quoted by PostgreSQL.
fn quoted_column(name: &str) -> String {
    Spi::get_one_with_args::<String>(
        "SELECT CASE WHEN cardinality(a) = 1 THEN quote_ident(a[1]) END \
         FROM parse_ident($1) AS a",
        vec![(PgBuiltInOids::TEXTOID.oid(), name.into_datum())],
    )
    .unwrap_or_else(|e| pgrx::error!("invalid column name {:?}: {}", name, e))
    .unwrap_or_else(|| pgrx::error!("column name must be one identifier: {:?}", name))
}

/// Bulk compress all embeddings from a source table into a target table.
///
/// Reads vectors in batches, compresses with amortized rotation
/// (one rotation matrix per batch, not per vector), and inserts
/// into the target table.
///
/// Table and column names are read as SQL reads them (`public.chunks`,
/// `"My Table"`) and quoted again before use; ids and vectors travel as
/// query parameters, never as SQL text. The source table needs an `id`
/// column, and the vector column must cast to `float4[]` (pgvector's
/// `vector` does; so do `float4[]` and `float8[]`). Every vector must have
/// the same dimension and no NULL elements.
///
/// Returns the number of vectors compressed.
///
/// Usage:
///   SELECT tq_bulk_compress('chunks', 'embedding', 'chunks_tq', 3, 500);
#[pg_extern]
fn tq_bulk_compress(
    source_table: &str,
    source_column: &str,
    target_table: &str,
    bits: default!(i32, 3),
    batch_size: default!(i32, 500),
) -> i64 {
    if bits != 2 && bits != 3 && bits != 4 {
        pgrx::error!("bits must be 2, 3, or 4");
    }
    if batch_size < 1 {
        pgrx::error!("batch_size must be at least 1");
    }

    let bits_u8 = bits as u8;
    let batch = batch_size as usize;
    let src = quoted_relation(source_table);
    let tgt = quoted_relation(target_table);
    let col = quoted_column(source_column);

    // Create target table
    Spi::run(&format!(
        "CREATE TABLE IF NOT EXISTS {} (id TEXT, tqv tqvector)",
        tgt
    ))
    .unwrap_or_else(|e| pgrx::error!("Create table: {}", e));

    // Count
    let total: i64 = Spi::get_one::<i64>(&format!(
        "SELECT COUNT(*)::int8 FROM {} WHERE {} IS NOT NULL",
        src, col
    ))
    .unwrap_or_else(|e| pgrx::error!("Count: {}", e))
    .unwrap_or(0);

    if total == 0 {
        pgrx::notice!("No vectors found");
        return 0;
    }

    pgrx::notice!(
        "Compressing {} vectors ({}-bit, batch={})",
        total,
        bits,
        batch
    );

    let insert = format!("INSERT INTO {} (id, tqv) VALUES ($1, $2)", tgt);
    let tq_oid = PgOid::from(TqVector::type_oid());
    let mut dim: Option<usize> = None;
    let mut count: i64 = 0;
    let mut offset: i64 = 0;

    while offset < total {
        // Read batch
        let sql = format!(
            "SELECT id::text, {}::float4[] FROM {} WHERE {} IS NOT NULL \
             ORDER BY id LIMIT {} OFFSET {}",
            col, src, col, batch, offset
        );

        let mut ids: Vec<String> = Vec::new();
        let mut vecs: Vec<Vec<f32>> = Vec::new();

        Spi::connect(|client| {
            let tbl = client
                .select(&sql, None, None)
                .unwrap_or_else(|e| pgrx::error!("Read: {}", e));
            for row in tbl {
                let id: Option<String> = row
                    .get::<String>(1)
                    .unwrap_or_else(|e| pgrx::error!("Read id: {}", e));
                let arr: Option<Vec<Option<f32>>> = row
                    .get::<Vec<Option<f32>>>(2)
                    .unwrap_or_else(|e| pgrx::error!("Read {}: {}", col, e));
                if let (Some(id), Some(arr)) = (id, arr) {
                    let emb: Vec<f32> =
                        arr.into_iter().collect::<Option<_>>().unwrap_or_else(|| {
                            pgrx::error!("row id {:?}: {} has a NULL element", id, col)
                        });
                    if emb.is_empty() {
                        continue;
                    }
                    let want = *dim.get_or_insert(emb.len());
                    if emb.len() != want || want > u16::MAX as usize {
                        pgrx::error!(
                            "row id {:?}: dimension {} (expected {}, at most {})",
                            id,
                            emb.len(),
                            want,
                            u16::MAX
                        );
                    }
                    ids.push(id);
                    vecs.push(emb);
                }
            }
        });

        if vecs.is_empty() {
            break;
        }

        // Batch compress (amortized rotation)
        let compressed = compress::compress_batch(&vecs, bits_u8, 42);

        // Insert the compressed vectors
        Spi::connect(|mut client| {
            for (id, tqv) in ids.iter().zip(compressed.into_iter()) {
                client
                    .update(
                        &insert,
                        None,
                        Some(vec![
                            (PgBuiltInOids::TEXTOID.oid(), id.as_str().into_datum()),
                            (tq_oid, tqv.into_datum()),
                        ]),
                    )
                    .unwrap_or_else(|e| pgrx::error!("Insert: {}", e));
            }
        });

        count += ids.len() as i64;
        offset += batch as i64;

        if count % 2000 == 0 || offset >= total {
            pgrx::notice!("Progress: {}/{}", count, total);
        }
    }

    pgrx::notice!("Done: {} vectors compressed", count);
    count
}

// ─── Operator: <=> ───────────────────────────────────────────────

extension_sql!(
    r#"
CREATE OPERATOR <=> (
    LEFTARG = tqvector,
    RIGHTARG = tqvector,
    FUNCTION = tq_cosine_dist,
    COMMUTATOR = <=>
);

COMMENT ON OPERATOR <=> (tqvector, tqvector) IS
    'TurboQuant cosine distance (1 - cosine_similarity)';

CREATE OPERATOR <-> (
    LEFTARG = tqvector,
    RIGHTARG = tqvector,
    FUNCTION = tq_l2_distance,
    COMMUTATOR = <->
);

COMMENT ON OPERATOR <-> (tqvector, tqvector) IS
    'TurboQuant L2 (Euclidean) distance';
"#,
    name = "tqvector_distance_operators",
);
