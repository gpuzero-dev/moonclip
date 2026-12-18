//! Byte-plane transpose, applied to XOR deltas before compression.
//!
//! An XOR delta of float weights after an optimizer step has a shape that
//! defeats a general-purpose compressor. In little-endian fp32 the low
//! mantissa bytes change on nearly every step while the high mantissa,
//! exponent and sign almost never do, so zstd sees:
//!
//! ```text
//! noise noise zero zero  noise noise zero zero  ...
//! ```
//!
//! The zeros never form a run, and zstd has to earn every one of them.
//! Transposing the stream into byte planes — every byte 0, then every byte 1,
//! and so on — collapses the unchanged planes into long runs it encodes
//! almost for free. HDF5, blosc and zarr all ship the same filter.
//!
//! Measured on a 201 MB XOR delta across two real AdamW steps, zstd level 3:
//!
//! | | time | size |
//! |---|---|---|
//! | as-is | 1329 ms | 55.4% of raw |
//! | shuffled | 445 ms + 97 ms to shuffle | 45.0% of raw |
//!
//! **2.45x faster and 18.8% smaller** — not a trade, a win on both axes,
//! which is why this is on by default for deltas.
//!
//! Full tensors are shuffled too since GPU-596. On them it is a trade, and an
//! earlier measure (~10% slower for ~8% smaller) left them out. Measured
//! again on the whole state of deepseek-1b (weights and AdamW moments, 11.3 GB
//! of float32, 16 threads, zstd 3): 10.13 GB in 4.3 s as-is, 9.13 GB in 5.5 s
//! shuffled, 9.9% smaller. A checkpoint goes to a bucket at about 10 MB/s on
//! the nodes we rent (GPU-578), where that GB is 100 s of upload, and as many
//! of download at every fork or resume; the second of compression is not in
//! the same league.

use crate::compression::{compress, decompress};
use crate::error::Result;
use crate::manifest::{CompressionAlgo, TensorEntry};
use rayon::prelude::*;

/// Elements per block, both ways. Sized to keep the bytes a task writes
/// inside L2 while its reads stream through the tensor or each plane.
const BLOCK: usize = 8192;

/// Group `data` into `itemsize` byte planes.
///
/// A trailing partial element is copied through unchanged, so the transform
/// round-trips for any length.
pub fn shuffle(data: &[u8], itemsize: usize) -> Vec<u8> {
    // `itemsize <= 1` first: it subsumes the zero case, which makes the
    // division below safe by construction rather than by a guard.
    if itemsize <= 1 {
        return data.to_vec();
    }
    let count = data.len() / itemsize;
    if count == 0 {
        return data.to_vec();
    }
    let n = count * itemsize;

    let mut out = vec![0u8; data.len()];
    out[n..].copy_from_slice(&data[n..]);
    // A task per block of elements, writing its stretch of every plane, as
    // `unshuffle` reads them. A task per plane was two for bf16, so two
    // threads of the pool, each striding the whole tensor (GPU-607).
    let mut planes: Vec<std::slice::ChunksMut<'_, u8>> =
        out[..n].chunks_mut(count).map(|plane| plane.chunks_mut(BLOCK)).collect();
    let blocks: Vec<Vec<&mut [u8]>> = (0..count.div_ceil(BLOCK))
        .map(|_| planes.iter_mut().map(|plane| plane.next().expect("a block per plane")).collect())
        .collect();
    blocks.into_par_iter().enumerate().for_each(|(block, dst)| {
        // A plane at a time over the block's elements, which stay in cache
        // across the planes: each pass writes one run, without an index.
        let src = &data[block * BLOCK * itemsize..];
        for (plane, out) in dst.into_iter().enumerate() {
            for (slot, element) in out.iter_mut().zip(src.chunks_exact(itemsize)) {
                *slot = element[plane];
            }
        }
    });
    out
}

/// Inverse of [`shuffle`].
pub fn unshuffle(data: &[u8], itemsize: usize) -> Vec<u8> {
    // `itemsize <= 1` first: it subsumes the zero case, which makes the
    // division below safe by construction rather than by a guard.
    if itemsize <= 1 {
        return data.to_vec();
    }
    let count = data.len() / itemsize;
    if count == 0 {
        return data.to_vec();
    }
    let n = count * itemsize;

    let mut out = vec![0u8; data.len()];
    out[n..].copy_from_slice(&data[n..]);
    out[..n]
        .par_chunks_mut(itemsize * BLOCK)
        .enumerate()
        .for_each(|(block, dst)| {
            let first = block * BLOCK;
            // A plane at a time, as `shuffle` writes them: the block's
            // elements stay in cache across the planes.
            for plane in 0..itemsize {
                let src = &data[plane * count + first..];
                for (element, &byte) in dst.chunks_exact_mut(itemsize).zip(src) {
                    element[plane] = byte;
                }
            }
        });
    out
}

/// Compress a full tensor's bytes in the form they are stored in: grouped
/// into byte planes when its elements have more than one byte (GPU-596).
/// Returns the compressed bytes and whether they were shuffled, which the
/// entry has to record for the read to undo it.
///
/// The planes cost one more tensor-sized buffer while they are compressed,
/// as a delta's already do.
pub fn compress_full(
    data: &[u8],
    dtype: &str,
    algo: &CompressionAlgo,
) -> Result<(Vec<u8>, bool)> {
    let itemsize = element_size(dtype);
    if itemsize <= 1 {
        return Ok((compress(data, algo)?, false));
    }
    let planes = crate::profile::time(crate::profile::Phase::Shuffle, || shuffle(data, itemsize));
    Ok((compress(&planes, algo)?, true))
}

/// A stored tensor's bytes, decompressed and put back in element order when
/// its entry says they were shuffled. Every read of a full goes through
/// here: an entry written before GPU-596 says `shuffled: false` and reads as
/// it always did.
pub fn decompress_stored(
    compressed: &[u8],
    entry: &TensorEntry,
    algo: &CompressionAlgo,
) -> Result<Vec<u8>> {
    let raw = decompress(compressed, algo, entry.raw_size)?;
    Ok(if entry.shuffled { unshuffle(&raw, element_size(&entry.dtype)) } else { raw })
}

/// Byte width of one element of `dtype`.
///
/// Unknown dtypes return 1, which makes the shuffle a no-op rather than a
/// corruption: a filter that cannot be inverted must never be applied.
///
/// That default is safe but not free, and the cost is invisible: a dtype
/// missing from this table loses the filter and compresses worse, with
/// nothing anywhere to say so. `complex128` was in exactly that position —
/// stored correctly, at 16 bytes an element, shuffled as if it were bytes.
///
/// **Extending this table is safe for checkpoints already written**, and the
/// reason is `TensorEntry::shuffled`, not luck. A delta written when a dtype
/// mapped to 1 recorded `shuffled: false`, because the save path only sets
/// the flag when `itemsize > 1`; the load path unshuffles only when the flag
/// is set, so it never applies a transform the writer did not. A new width
/// here changes what future deltas do and nothing about old ones.
pub fn element_size(dtype: &str) -> usize {
    match dtype {
        "complex128" => 16,
        "float64" | "int64" | "uint64" | "complex64" => 8,
        "float32" | "int32" | "uint32" | "complex32" => 4,
        "float16" | "bfloat16" | "int16" | "uint16" => 2,
        // Named rather than left to the default so the table reads as a
        // complete answer instead of a partial one. One-byte elements have
        // no planes to transpose: `shuffle` returns early on `itemsize <= 1`.
        "int8" | "uint8" | "bool" => 1,
        "float8_e4m3fn" | "float8_e5m2" | "float8_e4m3fnuz" | "float8_e5m2fnuz"
        | "float8_e8m0fnu" | "float8_e4m3b11fnuz" | "float8_e5m3fnu" => 1,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn round_trips_at_every_length() {
        // Lengths either side of the element size and the block boundary: the
        // ragged tail is the case a plane transpose gets wrong.
        for &itemsize in &[2usize, 4, 8] {
            for len in [
                0, 1, itemsize - 1, itemsize, itemsize + 1,
                1000, itemsize * BLOCK,
                itemsize * BLOCK + itemsize + 1,
                100_003,
            ] {
                let data = noise(len, len as u64 + itemsize as u64);
                let there = shuffle(&data, itemsize);
                assert_eq!(there.len(), data.len(), "itemsize {itemsize}, len {len}");
                assert_eq!(
                    unshuffle(&there, itemsize),
                    data,
                    "itemsize {itemsize}, len {len}"
                );
            }
        }
    }

    /// The stored layout is every element's byte 0, then every byte 1, and so
    /// on, whatever the work is split into: a full written before the blocks
    /// (GPU-607) reads back through `unshuffle` as it was written.
    #[test]
    fn the_planes_are_the_same_bytes_however_the_work_is_split() {
        for &itemsize in &[2usize, 4, 8, 16] {
            for len in [itemsize, BLOCK * itemsize - 1, 3 * BLOCK * itemsize + itemsize + 3, 100_003] {
                let data = noise(len, 7 + len as u64);
                let count = len / itemsize;
                let mut want: Vec<u8> = (0..itemsize)
                    .flat_map(|plane| (0..count).map(move |i| (plane, i)))
                    .map(|(plane, i)| data[i * itemsize + plane])
                    .collect();
                want.extend_from_slice(&data[count * itemsize..]);
                assert_eq!(shuffle(&data, itemsize), want, "itemsize {itemsize}, len {len}");
                assert_eq!(unshuffle(&want, itemsize), data, "itemsize {itemsize}, len {len}");
            }
        }
    }

    #[test]
    fn groups_the_planes() {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(shuffle(&data, 4), vec![1, 5, 2, 6, 3, 7, 4, 8]);
    }

    #[test]
    fn itemsize_one_is_identity() {
        let data = noise(1000, 7);
        assert_eq!(shuffle(&data, 1), data);
        assert_eq!(unshuffle(&data, 1), data);
    }

    /// The reason the filter exists: an XOR delta whose high bytes are
    /// untouched has to compress better shuffled than not.
    #[test]
    fn unchanged_planes_compress_away() {
        use crate::compression::compress;
        use crate::manifest::CompressionAlgo;

        let algo = CompressionAlgo::Zstd { level: 3 };
        // fp32 where only the two low mantissa bytes moved, as a small
        // optimizer step leaves them.
        let mut delta = vec![0u8; 400_000];
        let noisy = noise(200_000, 0x1234);
        for (i, chunk) in delta.chunks_mut(4).enumerate() {
            chunk[0] = noisy[i * 2];
            chunk[1] = noisy[i * 2 + 1];
        }

        let plain = compress(&delta, &algo).unwrap().len();
        let shuffled = compress(&shuffle(&delta, 4), &algo).unwrap().len();
        assert!(
            shuffled < plain,
            "shuffled delta must compress smaller: {shuffled} vs {plain}"
        );
    }

    #[test]
    fn element_size_defaults_to_one_for_unknown_dtypes() {
        assert_eq!(element_size("float32"), 4);
        assert_eq!(element_size("bfloat16"), 2);
        // A dtype nobody taught it about must disable the filter, not guess.
        assert_eq!(element_size("float8_e4m3"), 1);
    }

    /// The dtypes the table used to miss, and the one it still deliberately
    /// answers with 1.
    #[test]
    fn the_table_covers_the_dtypes_torch_actually_produces() {
        assert_eq!(element_size("complex128"), 16);
        assert_eq!(element_size("complex64"), 8);
        assert_eq!(element_size("complex32"), 4);
        assert_eq!(element_size("uint32"), 4);
        assert_eq!(element_size("uint64"), 8);
        // One byte per element: there are no planes to transpose, so 1 is
        // the right answer here and not a fallback.
        for fp8 in [
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
            "float8_e4m3b11fnuz",
            "float8_e5m3fnu",
        ] {
            assert_eq!(element_size(fp8), 1, "{fp8}");
        }
    }

    /// complex128 was the case that cost something: 16 bytes an element,
    /// shuffled as if it were bytes, so the filter did nothing and nothing
    /// said so. The transform has to round-trip at that width like any other.
    #[test]
    fn a_sixteen_byte_element_round_trips() {
        for len in [0, 15, 16, 17, 16 * BLOCK, 16 * BLOCK + 17] {
            let data = noise(len, len as u64);
            let there = shuffle(&data, 16);
            assert_eq!(unshuffle(&there, 16), data, "len {len}");
        }
    }
}
