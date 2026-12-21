//! The malformed-file corpus (`tests/malformed/make_corpus.py`): the reader refuses every file with an `Err`, never a
//! panic, a huge allocation or minutes of rotation work (issue #367). `tqread` turns that `Err` into exit status 1.
//!
//! Set `TQFORMAT_MALFORMED` to the corpus directory; without it the test only says it was skipped.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use tqformat::decode::{check_rotation_budget, Decoder, DEFAULT_MAX_ROTATION_COST};
use tqformat::index::Index;
use tqformat::json::Json;
use tqformat::tqe;

fn corpus() -> Option<PathBuf> {
    match std::env::var_os("TQFORMAT_MALFORMED") {
        Some(p) => Some(PathBuf::from(p)),
        None => {
            eprintln!("TQFORMAT_MALFORMED is not set: malformed corpus skipped");
            None
        }
    }
}

/// What `tqread decode` does: parse, check the rotation budget, decode every record.
fn decode_all(bytes: &[u8]) -> tqformat::Result<usize> {
    let recs = tqe::parse_batch(bytes)?;
    check_rotation_budget(&recs, DEFAULT_MAX_ROTATION_COST)?;
    let mut dec = Decoder::new();
    for r in &recs {
        dec.decode(r)?;
    }
    Ok(recs.len())
}

/// What `tqread info` does for an index: open (every CRC), then read the codes, ids and tombstones.
fn read_index(path: &std::path::Path) -> tqformat::Result<usize> {
    let idx = Index::open(path)?;
    let (_, rows, _) = idx.codes()?;
    idx.ids()?;
    idx.tombstones()?;
    for name in idx.array_names() {
        idx.array(&name)?;
    }
    Ok(rows)
}

#[test]
fn every_file_is_refused() {
    let Some(dir) = corpus() else { return };
    let m = Json::parse(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let mut checked = 0;
    for (name, spec) in m.as_object().unwrap() {
        let kind = spec.get("kind").and_then(Json::as_str).unwrap();
        let stage = spec.get("stage").and_then(Json::as_str).unwrap();
        let path = dir.join(name);
        let t0 = Instant::now();
        match kind {
            "tqe" => {
                let bytes = std::fs::read(&path).unwrap();
                if stage == "parse" {
                    assert!(tqe::parse_batch(&bytes).is_err(), "{name}: parsed");
                }
                assert!(decode_all(&bytes).is_err(), "{name}: decoded");
            }
            "tqix" => assert!(read_index(&path).is_err(), "{name}: opened"),
            _ => continue, // TQHNSW has no Rust reader
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "{name}: took {:?}", t0.elapsed());
        checked += 1;
    }
    assert!(checked >= 15, "only {checked} files checked");
}
