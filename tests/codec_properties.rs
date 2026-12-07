//! The byte transforms a save stacks on a tensor, as properties: every one
//! of them undone gives back exactly what went in, at any length - the
//! interesting ones straddle the chunk sizes the parallel paths split on -
//! and the ones that read stored bytes never panic on bytes that are wrong.
//!
//! Kani cannot follow these through rayon's thread pool, which is why they
//! are properties and not proofs; see `INVARIANTS.md`.

use moonclip::compression::{compress, decompress, decompress_prefix};
use moonclip::delta::{apply_delta, apply_delta_in_place, compute_delta};
use moonclip::manifest::CompressionAlgo;
use moonclip::pack::{decode_header, encode_header};
use moonclip::shuffle::{shuffle, unshuffle};
use proptest::prelude::*;

/// Lengths around the edges the code splits on: the delta's 4 KiB minimum,
/// its 1 MiB scan chunk, the unshuffle block of 8192 elements.
fn length() -> impl Strategy<Value = usize> {
    prop_oneof![
        0usize..64,
        4090usize..4100,
        (1usize << 20) - 3..(1 << 20) + 3,
        8192usize * 4 - 5..8192 * 4 + 5,
        0usize..200_000,
    ]
}

/// Bytes that compress the way tensors do: runs, not noise.
fn bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len).map(|i| { if i % 97 == 0 { x ^= x << 13; x ^= x >> 7; x ^= x << 17; } (x >> (i % 8 * 8)) as u8 }).collect()
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
        ..ProptestConfig::default()
    })]

    #[test]
    fn unshuffle_undoes_shuffle(len in length(), seed in any::<u64>(), itemsize in 0usize..9) {
        let data = bytes(len, seed);
        let shuffled = shuffle(&data, itemsize);
        prop_assert_eq!(shuffled.len(), data.len());
        prop_assert!(unshuffle(&shuffled, itemsize) == data);
    }

    /// A delta, applied to its base, is the target; one that is not taken
    /// (too small, unchanged, another length) is a full save, never a wrong
    /// delta.
    #[test]
    fn a_delta_applied_to_its_base_is_the_target(len in length(), seed in any::<u64>(), changes in prop::collection::vec((any::<usize>(), any::<u8>()), 0..16)) {
        let base = bytes(len, seed);
        let mut target = base.clone();
        for (at, b) in changes {
            if !target.is_empty() { let n = target.len(); target[at % n] ^= b; }
        }
        match compute_delta(&base, &target) {
            Some(delta) => {
                prop_assert!(apply_delta(&base, &delta).unwrap() == target);
                let mut in_place = base.clone();
                apply_delta_in_place(&mut in_place, &delta).unwrap();
                prop_assert!(in_place == target);
            }
            None => prop_assert!(base.len() < 4096 || base == target),
        }
        prop_assert!(apply_delta(&base, &[0u8; 3]).is_err() || base.len() == 3);
    }

    #[test]
    fn decompress_undoes_compress(len in length(), seed in any::<u64>(), level in prop::option::of(1i32..6), prefix in any::<usize>()) {
        let algo = level.map_or(CompressionAlgo::None, |level| CompressionAlgo::Zstd { level });
        let data = bytes(len, seed);
        let packed = compress(&data, &algo).unwrap();
        prop_assert!(decompress(&packed, &algo, len as u64).unwrap() == data);
        let max = if data.is_empty() { 0 } else { prefix % (data.len() + 1) };
        let head = decompress_prefix(&packed, &algo, max).unwrap();
        prop_assert!(head == data[..max.min(head.len())] && head.len() == max, "prefix of {} gave {}", max, head.len());
    }

    /// Stored bytes that are not what was written - a flipped bit, a cut -
    /// come out as an error or as bytes, never as a panic or an abort: the
    /// load that reads them can then fall back to an older step (GPU-468).
    #[test]
    fn decompressing_damaged_bytes_never_panics(len in 0usize..20_000, seed in any::<u64>(), flips in prop::collection::vec((any::<usize>(), 0u8..8), 0..4), cut in any::<usize>()) {
        let algo = CompressionAlgo::Zstd { level: 1 };
        let mut packed = compress(&bytes(len, seed), &algo).unwrap();
        for (at, bit) in flips {
            let n = packed.len();
            packed[at % n] ^= 1 << bit;
        }
        packed.truncate(cut % (packed.len() + 1));
        let _ = decompress(&packed, &algo, len as u64);
        let _ = decompress_prefix(&packed, &algo, 4096);
    }

    #[test]
    fn a_pack_header_reads_back(offset in any::<u64>(), len in any::<u64>(), junk in prop::collection::vec(any::<u8>(), 0..48)) {
        prop_assert_eq!(decode_header(&encode_header(offset, len)), Some((offset, len)));
        let _ = decode_header(&junk);
    }
}
