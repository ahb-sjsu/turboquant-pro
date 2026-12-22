//! TQE1 decoding: the spec's four steps, as `TurboQuantPGVector.decompress_embedding` performs them.
//!
//! 1. unpack `dim` indices of `bits` each;
//! 2. look each up in the record's codebook scaled by `1/sqrt(dim)` (see [`crate::codebook::centroids`]);
//! 3. invert the rotation regenerated from `(rotation, dim, seed)` (see [`crate::rotation`]);
//! 4. multiply by `norm`, in single precision.

use std::collections::hash_map::Entry;
use std::collections::HashMap;

use crate::bits::unpack_bits;
use crate::codebook::{centroids, Codebook};
use crate::error::{Error, Result};
use crate::rotation::{exactness_of, Exactness, RotationData};
use crate::tqe::{Record, Rotation};

/// Decodes records, keeping each regenerated rotation and centroid table for the next record that shares it (a
/// batch file usually holds one quantizer's records, so the rotation is built once).
#[derive(Debug, Default)]
pub struct Decoder {
    rotations: HashMap<(Rotation, u16, u32), RotationData>,
    tables: HashMap<(u8, Codebook, u16), Vec<f32>>,
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder::default()
    }

    /// The reconstructed float32 vector of `rec`.
    pub fn decode(&mut self, rec: &Record<'_>) -> Result<Vec<f32>> {
        let dim = rec.dim as usize;
        let idx = unpack_bits(rec.codes, dim, rec.bits)?;
        let key = (rec.bits, rec.codebook, rec.dim);
        if let Entry::Vacant(e) = self.tables.entry(key) {
            e.insert(centroids(rec.bits, rec.codebook, dim)?);
        }
        let table = &self.tables[&key];
        let y: Vec<f32> = idx.iter().map(|&i| table[i as usize]).collect();
        let rot = self.rotation(rec)?;
        let mut x = rot.unrotate(&y);
        for v in &mut x {
            *v *= rec.norm;
        }
        Ok(x)
    }

    /// Whether decoding `rec` is bit-exact against the reference decoder (without building its rotation).
    pub fn exactness(&self, rec: &Record<'_>) -> Result<Exactness> {
        Ok(exactness_of(rec.rotation, rec.dim as usize))
    }

    fn rotation(&mut self, rec: &Record<'_>) -> Result<&RotationData> {
        let key = (rec.rotation, rec.dim, rec.seed);
        if let Entry::Vacant(e) = self.rotations.entry(key) {
            e.insert(RotationData::build(rec.rotation, rec.dim as usize, rec.seed)?);
        }
        Ok(&self.rotations[&key])
    }
}

/// Relative cost of deriving one rotation: a dense `qr` rotation draws a dim x dim Gaussian and factorises it, about
/// `dim^3` work; the others are near free. In units of one 1024-dimension QR.
pub fn rotation_cost(rotation: Rotation, dim: usize) -> f64 {
    match exactness_of(rotation, dim) {
        Exactness::BitExact => 0.0,
        _ => (dim as f64 / 1024.0).powi(3),
    }
}

/// The default for [`check_rotation_budget`], as in `contrib/tqe1_reader.py`: four 4096-dimension QR rotations, or
/// 256 at 1024. Records written by one quantizer share one rotation; a file with many seeds is suspect.
pub const DEFAULT_MAX_ROTATION_COST: f64 = 256.0;

/// Refuse a batch whose distinct rotations cost more than `limit` units before deriving any (issue #367); returns the
/// cost.
pub fn check_rotation_budget(records: &[Record<'_>], limit: f64) -> Result<f64> {
    let mut keys: Vec<(Rotation, u16, u32)> = records.iter().map(|r| (r.rotation, r.dim, r.seed)).collect();
    keys.sort_unstable_by_key(|&(rot, dim, seed)| (rot.name(), dim, seed));
    keys.dedup();
    let cost: f64 = keys.iter().map(|&(rot, dim, _)| rotation_cost(rot, dim as usize)).sum();
    if cost > limit {
        return Err(Error::RotationBudget { rotations: keys.len(), cost, limit });
    }
    Ok(cost)
}

/// Decode one record without keeping its rotation.
pub fn decode(rec: &Record<'_>) -> Result<Vec<f32>> {
    Decoder::new().decode(rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::Codebook;

    fn rec(dim: u16, seed: u32, rotation: Rotation) -> Record<'static> {
        Record {
            version: 3,
            bits: 3,
            dim,
            seed,
            norm: 1.0,
            rotation,
            codebook: Codebook::Legacy,
            codes: &[],
            trailers: &[],
            size: 0,
        }
    }

    #[test]
    fn a_batch_of_many_dense_seeds_is_refused_before_any_rotation() {
        // Ten 4096-dim records with different seeds: 640 units, each a 4096 x 4096 QR. Refused at once.
        let many: Vec<_> = (0..10).map(|s| rec(4096, s, Rotation::Qr)).collect();
        assert!(matches!(
            check_rotation_budget(&many, DEFAULT_MAX_ROTATION_COST),
            Err(Error::RotationBudget { rotations: 10, .. })
        ));
        // One quantizer's records share a rotation, whatever their number.
        let one: Vec<_> = (0..1000).map(|_| rec(4096, 7, Rotation::Qr)).collect();
        assert_eq!(check_rotation_budget(&one, DEFAULT_MAX_ROTATION_COST).unwrap(), 64.0);
        // Hadamard and structured qr are near free.
        let cheap: Vec<_> = (0..1000).map(|s| rec(8192, s, Rotation::Qr)).collect();
        assert_eq!(check_rotation_budget(&cheap, DEFAULT_MAX_ROTATION_COST).unwrap(), 0.0);
    }
}
