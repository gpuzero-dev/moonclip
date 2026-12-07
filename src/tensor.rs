use std::collections::HashMap;
use std::sync::Arc;

use crate::cast::{self, DType, DTypePolicy, is_castable_float};
use crate::compression;
use crate::delta;
use crate::error::{Result, MoonclipError};
use crate::hash::hash_hex;
use crate::manifest::{CompressionAlgo, TensorEntry, TensorStorage};
use crate::profile;
use crate::shuffle;
use crate::storage::StorageBackend;

/// A tensor ready to be saved: name + raw bytes + metadata.
/// This is the Rust-side representation of one tensor from a PyTorch state_dict.
#[derive(Debug, Clone)]
pub struct TensorData {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub data: Vec<u8>,
}

/// Result of processing a single tensor for saving.
pub struct ProcessedTensor {
    pub entry: TensorEntry,
    /// The data to write to storage (None if skipped).
    pub write_data: Option<Vec<u8>>,
}

/// Tensors smaller than this skip the delta machinery entirely.
/// Must match delta::DELTA_MIN_SIZE semantics.
const DELTA_MIN_SIZE: usize = 4096;

/// Raw bytes sampled from the start of a base tensor to judge the delta.
const SAMPLE_RAW: usize = 64 * 1024;
/// Compressed window read from storage to produce the sample.
const SAMPLE_WINDOW: usize = 256 * 1024;
/// Minimum sample size to trust the verdict.
const SAMPLE_MIN: usize = 8 * 1024;

/// Lazy handle to the base snapshot's data for delta comparison.
///
/// Tensor bytes are read from storage on demand (range reads from the
/// pack file), so unchanged tensors (hash match) and tensors whose
/// sampled window rules the delta out cost little or no base I/O.
pub struct BaseCache {
    /// Storage to read base data from.
    pub storage: Arc<dyn StorageBackend>,
    /// Pack file of the base snapshot (None for legacy per-file storage).
    pub pack_file: Option<String>,
    /// That pack, held open for the save's reads of it, where the backend
    /// keeps a handle (GPU-608).
    pub reader: Option<Box<dyn crate::storage::RangeReader>>,
    /// Tensor entries from the base snapshot, keyed by name.
    pub entries: HashMap<String, TensorEntry>,
    /// Compression algo of the base snapshot.
    pub compression: CompressionAlgo,
    /// Raw bytes of the base snapshot, when the coordinator kept them after
    /// writing it. Present only for the snapshot those bytes came from.
    ///
    /// Reading and decompressing the base was 36% of the write path's CPU,
    /// and it decompresses the same bytes this process wrote moments earlier.
    /// Holding them costs one resident copy of the state and removes that
    /// work entirely. See `CoordinatorConfig::keep_base_in_memory`.
    pub raw: Option<Arc<HashMap<String, Vec<u8>>>>,
}

impl BaseCache {
    /// Read the compressed bytes for a tensor (full entry).
    fn read_compressed(&self, entry: &TensorEntry) -> Result<Option<Vec<u8>>> {
        if let Some(ref pack) = self.pack_file {
            let data = crate::storage::read_range(
                self.storage.as_ref(),
                self.reader.as_deref(),
                pack,
                entry.offset,
                entry.compressed_size as usize,
            )?;
            if data.len() == entry.compressed_size as usize {
                return Ok(Some(data));
            }
            return Ok(None);
        }
        if let Some(ref filename) = entry.filename {
            match self.storage.get(filename) {
                Ok(mut data) => {
                    let expected = entry.compressed_size as usize;
                    if expected > 0 && data.len() > expected {
                        data.truncate(expected);
                    }
                    Ok(Some(data))
                }
                Err(_) => Ok(None), // missing base file → full save
            }
        } else {
            Ok(None)
        }
    }

    /// Best-effort decompression of the first ~`max_raw` bytes of a base
    /// tensor, reading only a small window of compressed data.
    /// Returns None when no usable sample could be produced.
    fn sample_prefix(&self, entry: &TensorEntry, max_raw: usize) -> Option<Vec<u8>> {
        // The start of a shuffled full is the start of its first byte plane,
        // not its first elements: no prefix of it is a sample. The verdict
        // then comes from the whole base, which the delta needs anyway when
        // it pays (GPU-596).
        if entry.storage != TensorStorage::Full || entry.shuffled {
            return None;
        }
        let window = (entry.compressed_size as usize).min(SAMPLE_WINDOW);
        let compressed = if let Some(ref pack) = self.pack_file {
            crate::storage::read_range(self.storage.as_ref(), self.reader.as_deref(), pack, entry.offset, window).ok()?
        } else {
            // Legacy per-file storage: read the file (cheap, page-cached).
            let filename = entry.filename.as_ref()?;
            let mut data = self.storage.get(filename).ok()?;
            data.truncate(window);
            data
        };
        compression::decompress_prefix(&compressed, &self.compression, max_raw).ok()
    }

    /// Whether this tensor's base bytes are already in memory, making
    /// `base_bytes` free and the sampled pre-check pointless.
    fn has_raw(&self, name: &str) -> bool {
        self.raw.as_ref().is_some_and(|r| r.contains_key(name))
    }

    /// Raw bytes of a base tensor. Returns None for delta/skipped bases.
    ///
    /// Borrows from the in-memory base when it is there, so the common case
    /// costs nothing at all — not even a copy.
    fn base_bytes(&self, entry: &TensorEntry) -> Result<Option<std::borrow::Cow<'_, [u8]>>> {
        use std::borrow::Cow;

        if entry.storage != TensorStorage::Full {
            return Ok(None); // Can't delta-chain against non-full bases
        }
        if let Some(bytes) = self.raw.as_ref().and_then(|r| r.get(&entry.name)) {
            return Ok(Some(Cow::Borrowed(bytes.as_slice())));
        }
        match self.read_compressed(entry)? {
            Some(compressed) => Ok(Some(Cow::Owned(shuffle::decompress_stored(
                &compressed,
                entry,
                &self.compression,
            )?))),
            None => Ok(None),
        }
    }
}

/// Plan intra-snapshot deduplication.
///
/// Returns, for each input tensor, `Some(name)` of the tensor that will
/// actually hold its bytes when it is a duplicate, or `None` when it is
/// the one to store.
///
/// Models routinely contain several names bound to identical bytes: tied
/// input/output embeddings share storage outright, and per-layer buffers
/// such as causal masks are built identically in every block. Storing them
/// once per name inflates every checkpoint — a tied 32k-vocab embedding in
/// fp32 is written twice. `torch.save` avoids this because pickle memoizes
/// shared storages; Moonclip has to do it explicitly.
///
/// Keyed on (hash, dtype): the cast applied later is deterministic, so
/// equal input bytes of the same dtype stay equal afterwards. Shapes may
/// differ — each alias entry keeps its own.
///
/// The hashes come back too, one per tensor: a tensor saved without a cast
/// is stored as these very bytes, and hashing them again in
/// [`process_tensor`] was a second pass over the whole state at every save
/// (GPU-605).
pub fn dedup_plan(tensors: &[TensorData]) -> (Vec<Option<String>>, Vec<String>) {
    use rayon::prelude::*;

    let hashes: Vec<String> = profile::time(profile::Phase::DedupHash, || {
        tensors.par_iter().map(|t| hash_hex(&t.data)).collect()
    });

    let mut first_seen: HashMap<(&str, &str), &str> = HashMap::new();
    let mut plan = vec![None; tensors.len()];

    for (i, t) in tensors.iter().enumerate() {
        if t.data.len() < DELTA_MIN_SIZE {
            continue; // not worth an extra manifest entry
        }
        let key = (hashes[i].as_str(), t.dtype.as_str());
        match first_seen.get(&key) {
            Some(owner) => plan[i] = Some((*owner).to_string()),
            None => {
                first_seen.insert(key, t.name.as_str());
            }
        }
    }

    (plan, hashes)
}

/// Build the entry for a tensor whose bytes live under another name.
/// Metadata is inherited from the tensor that was actually stored, so the
/// two agree on dtype, cast and hash; only name and shape are its own.
///
/// Inheriting `quant_scale` is safe for the same reason the rest is: aliasing
/// is decided by [`dedup_plan`] on the *pre-cast* bytes, so two aliased
/// tensors held the same values before quantization, hence the same amax,
/// hence the same scale. Were aliasing ever moved onto the quantized bytes,
/// this line would become a silent scale error on every tensor that happens
/// to be an exact multiple of another.
pub fn make_alias_entry(tensor: &TensorData, target: &TensorEntry) -> TensorEntry {
    TensorEntry {
        name: tensor.name.clone(),
        shape: tensor.shape.clone(),
        dtype: target.dtype.clone(),
        original_dtype: target.original_dtype.clone(),
        quant_scale: target.quant_scale,
        storage: TensorStorage::Alias,
        alias_of: Some(target.name.clone()),
        filename: None,
        offset: 0,
        compressed_size: 0,
        raw_size: target.raw_size,
        hash_raw: target.hash_raw.clone(),
        hash_compressed: None,
        shuffled: false,
    }
}

/// Process a tensor for saving: optionally cast dtype, compare with base,
/// decide skip/delta/full, compress, and return the entry + data to write.
///
/// `base_cache`: lazy handle to the base snapshot (None for first save).
/// `delta_max_ratio`: see [`crate::delta::pays_off`].
/// `save_dtype`: resolved per tensor name; see [`crate::cast::DTypePolicy`].
pub fn process_tensor(
    tensor: &TensorData,
    base_cache: Option<&BaseCache>,
    compression: &CompressionAlgo,
    delta_max_ratio: f64,
    save_dtype: &DTypePolicy,
) -> Result<ProcessedTensor> {
    process_hashed_tensor(tensor, None, base_cache, compression, delta_max_ratio, save_dtype)
}

/// [`process_tensor`] for a tensor whose bytes `hash` is already known, as
/// [`dedup_plan`] knows them: used unless a cast changes the bytes.
pub fn process_hashed_tensor(
    tensor: &TensorData,
    hash: Option<&str>,
    base_cache: Option<&BaseCache>,
    compression: &CompressionAlgo,
    delta_max_ratio: f64,
    save_dtype: &DTypePolicy,
) -> Result<ProcessedTensor> {
    use std::borrow::Cow;

    // The target is this tensor's, not the snapshot's: the weights and the
    // optimizer moments routinely want different ones.
    let save_dtype = save_dtype.for_tensor(&tensor.name);

    // Cast if requested and applicable — otherwise borrow without cloning
    let (working_data, working_dtype, quant_scale): (Cow<[u8]>, Cow<str>, Option<f32>) =
        if *save_dtype != DType::None && is_castable_float(&tensor.dtype) {
            let (d, t, s) = cast::cast_tensor(&tensor.data, &tensor.dtype, save_dtype)?;
            (Cow::Owned(d), Cow::Owned(t), s)
        } else {
            (Cow::Borrowed(&tensor.data), Cow::Borrowed(&tensor.dtype), None)
        };

    let raw_hash = match (&working_data, hash) {
        (Cow::Borrowed(_), Some(hash)) => hash.to_string(),
        _ => profile::time(profile::Phase::RawHash, || hash_hex(&working_data)),
    };

    // Determine original_dtype field (set only if we actually cast)
    let orig_dtype = if *working_dtype != tensor.dtype {
        Some(tensor.dtype.clone())
    } else {
        None
    };

    // Check if we can skip (identical to base)
    if let Some(cache) = base_cache {
        if let Some(base_entry) = cache.entries.get(&tensor.name) {
            if base_entry.hash_raw == raw_hash {
                return Ok(ProcessedTensor {
                    entry: TensorEntry {
                        name: tensor.name.clone(),
                        shape: tensor.shape.clone(),
                        dtype: working_dtype.to_string(),
                        original_dtype: orig_dtype.clone(),
                        quant_scale,
                        storage: TensorStorage::Skipped,
                        alias_of: None,
                        filename: None,
                        offset: 0,
                        compressed_size: 0,
                        raw_size: working_data.len() as u64,
                        hash_raw: raw_hash,
                        hash_compressed: None,
                        shuffled: false,
                    },
                    write_data: None,
                });
            }

            // Try delta encoding (only against full bases with matching size)
            if base_entry.raw_size == working_data.len() as u64
                && base_entry.storage == TensorStorage::Full
                && working_data.len() >= DELTA_MIN_SIZE
            {
                // Judge the delta on a decompressed prefix of the base:
                // reading a small window avoids decompressing the whole
                // base tensor just to throw the delta away.
                // The sampled window exists to avoid decompressing a base that
                // the delta is going to be thrown away against. With the base
                // already in memory there is nothing to avoid, and the probe
                // would be pure added work.
                let sample = if cache.has_raw(&tensor.name) {
                    None
                } else {
                    profile::time(profile::Phase::SamplePrefix, || {
                        cache.sample_prefix(base_entry, SAMPLE_RAW)
                    })
                };
                let sampled_verdict = match sample {
                    Some(prefix) if prefix.len() >= SAMPLE_MIN => {
                        Some(profile::time(profile::Phase::PaysOff, || {
                            delta::pays_off(
                                &prefix,
                                &working_data,
                                compression,
                                delta_max_ratio,
                                shuffle::element_size(&working_dtype),
                            )
                        }))
                    }
                    _ => None, // no usable window → decide after decompressing
                };

                if sampled_verdict != Some(false) {
                    let base = profile::time(profile::Phase::BaseDecompress, || {
                        cache.base_bytes(base_entry)
                    })?;
                    if let Some(base_raw) = base {
                        // Without an earlier window, take the verdict now
                        // from the decompressed base — no extra I/O here.
                        let worth_it = sampled_verdict.unwrap_or_else(|| {
                            profile::time(profile::Phase::PaysOff, || {
                                delta::pays_off(
                                    &base_raw,
                                    &working_data,
                                    compression,
                                    delta_max_ratio,
                                    shuffle::element_size(&working_dtype),
                                )
                            })
                        });

                        let xor = profile::time(profile::Phase::XorDelta, || {
                            worth_it
                                .then(|| delta::compute_delta(&base_raw, &working_data))
                                .flatten()
                        });
                        if let Some(xor_delta) = xor {
                            // Group the delta into byte planes before zstd
                            // sees it. The unchanged high bytes of every
                            // float then form long runs instead of being
                            // interleaved with the noisy low ones: on real
                            // AdamW deltas this compresses 2.45x faster and
                            // 19% smaller. See `crate::shuffle`.
                            let itemsize = shuffle::element_size(&working_dtype);
                            let shuffled = itemsize > 1;
                            // The unshuffled delta goes as soon as the
                            // shuffled one exists: it used to live through
                            // the compression too, one more tensor-sized
                            // buffer per thread at the peak (GPU-443).
                            let to_compress = if shuffled {
                                let planes = profile::time(profile::Phase::Shuffle, || {
                                    shuffle::shuffle(&xor_delta, itemsize)
                                });
                                drop(xor_delta);
                                planes
                            } else {
                                xor_delta
                            };
                            let compressed =
                                profile::time(profile::Phase::CompressDelta, || {
                                    compression::compress(&to_compress, compression)
                                })?;
                            let compressed_hash = hash_hex(&compressed);

                            return Ok(ProcessedTensor {
                                entry: TensorEntry {
                                    name: tensor.name.clone(),
                                    shape: tensor.shape.clone(),
                                    dtype: working_dtype.to_string(),
                                    original_dtype: orig_dtype.clone(),
                                    quant_scale,
                                    storage: TensorStorage::DeltaXor,
                                    alias_of: None,
                                    filename: None, // Set by coordinator after packing
                                    offset: 0,      // Set by coordinator after packing
                                    compressed_size: compressed.len() as u64,
                                    raw_size: working_data.len() as u64,
                                    hash_raw: raw_hash,
                                    hash_compressed: Some(compressed_hash),
                                    shuffled,
                                },
                                write_data: Some(compressed),
                            });
                        }
                    }
                }
            }
        }
    }

    // Full save
    make_full_entry(
        tensor,
        &working_data,
        &working_dtype,
        &orig_dtype,
        quant_scale,
        &raw_hash,
        compression,
    )
}

fn make_full_entry(
    tensor: &TensorData,
    working_data: &[u8],
    working_dtype: &str,
    original_dtype: &Option<String>,
    quant_scale: Option<f32>,
    raw_hash: &str,
    compression: &CompressionAlgo,
) -> Result<ProcessedTensor> {
    let (compressed, shuffled) = profile::time(profile::Phase::CompressFull, || {
        shuffle::compress_full(working_data, working_dtype, compression)
    })?;
    let compressed_hash = hash_hex(&compressed);

    Ok(ProcessedTensor {
        entry: TensorEntry {
            name: tensor.name.clone(),
            shape: tensor.shape.clone(),
            dtype: working_dtype.to_string(),
            original_dtype: original_dtype.clone(),
            quant_scale,
            storage: TensorStorage::Full,
            alias_of: None,
            filename: None, // Set by coordinator after packing
            offset: 0,      // Set by coordinator after packing
            compressed_size: compressed.len() as u64,
            raw_size: working_data.len() as u64,
            hash_raw: raw_hash.to_string(),
            hash_compressed: Some(compressed_hash),
            shuffled,
        },
        write_data: Some(compressed),
    })
}

/// Where one tensor's compressed bytes are to come from.
///
/// The distinction exists for callers that want a handful of tensors out of a
/// pack holding thousands. Loading a whole snapshot reads the pack once and
/// slices it, which is right when every slice is wanted; asking for one tensor
/// that way costs the entire checkpoint to get a few kilobytes, and over a
/// network it costs it twice over.
#[derive(Clone, Copy)]
pub enum PackSource<'a> {
    /// The pack is already in memory, whole: every tensor is a slice of it.
    Whole(&'a [u8]),
    /// The pack is on storage and only part of it is wanted: each tensor is a
    /// ranged read of its own span, through the pack's handle when the
    /// backend keeps one (GPU-608).
    Ranged(&'a str, Option<&'a dyn crate::storage::RangeReader>),
    /// Legacy per-file storage, where each entry names its own file.
    PerFile,
}

/// An owning [`PackSource`], for the resolver, which has to hand one back
/// rather than borrow one.
#[derive(Clone)]
pub enum OwnedPack {
    Whole(Arc<Vec<u8>>),
    Ranged(Arc<str>, Option<Arc<dyn crate::storage::RangeReader>>),
    PerFile,
}

impl OwnedPack {
    pub fn as_source(&self) -> PackSource<'_> {
        match self {
            OwnedPack::Whole(bytes) => PackSource::Whole(bytes),
            OwnedPack::Ranged(path, reader) => PackSource::Ranged(path, reader.as_deref()),
            OwnedPack::PerFile => PackSource::PerFile,
        }
    }
}

/// What a base-entry lookup answers with: the entry, the compression of the
/// snapshot it came from, and where that snapshot's bytes are to be read from.
pub type BaseEntry = (TensorEntry, CompressionAlgo, OwnedPack);

/// Resolver for base-snapshot tensor entries during load.
pub type BaseEntryResolver<'a> = dyn Fn(uuid::Uuid, &str) -> Result<BaseEntry> + Sync + 'a;

/// Load a tensor's raw bytes, resolving delta chains if needed.
/// If the tensor was saved with a cast (e.g. fp32→bf16), it is
/// automatically uncast back to the original dtype.
///
/// `pack_data`: pre-loaded pack file bytes (if available). If None,
/// falls back to reading individual files from storage.
pub fn load_tensor(
    entry: &TensorEntry,
    snap_base_id: Option<uuid::Uuid>,
    storage: &dyn StorageBackend,
    compression: &CompressionAlgo,
    pack: PackSource<'_>,
    find_base_entry: &BaseEntryResolver<'_>,
) -> Result<Vec<u8>> {
    let raw = load_tensor_raw(entry, snap_base_id, storage, compression, pack, find_base_entry)?;

    // Uncast if needed (e.g. bf16 on disk → fp32 for training)
    if let Some(ref orig_dtype) = entry.original_dtype {
        if orig_dtype != &entry.dtype {
            return cast::uncast_tensor(&raw, &entry.dtype, orig_dtype, entry.quant_scale);
        }
    }

    Ok(raw)
}

/// Extract compressed bytes for a tensor, using pack_data if available,
/// otherwise falling back to individual file reads.
fn extract_compressed(
    entry: &TensorEntry,
    storage: &dyn StorageBackend,
    pack: PackSource<'_>,
) -> Result<Vec<u8>> {
    match pack {
        PackSource::Whole(bytes) => {
            let start = entry.offset as usize;
            let end = start + entry.compressed_size as usize;
            if end <= bytes.len() {
                return Ok(bytes[start..end].to_vec());
            }
            // Falls through to the per-file path, as it always has: a pack
            // too short for the offset is a manifest describing something
            // other than these bytes, and the legacy layout is the only
            // remaining place the tensor could be.
        }
        PackSource::Ranged(path, reader) => {
            let data =
                crate::storage::read_range(storage, reader, path, entry.offset, entry.compressed_size as usize)?;
            if data.len() == entry.compressed_size as usize {
                return Ok(data);
            }
            return Err(MoonclipError::Storage(format!(
                "Tensor '{}' wanted {} bytes at offset {} of '{path}', got {}",
                entry.name,
                entry.compressed_size,
                entry.offset,
                data.len()
            )));
        }
        PackSource::PerFile => {}
    }

    // Fallback to individual file
    let filename = entry.filename.as_ref().ok_or_else(|| {
        MoonclipError::NotFound(format!("No filename for tensor '{}'", entry.name))
    })?;
    let mut data = storage.get(filename)?;
    let expected_len = entry.compressed_size as usize;
    if expected_len > 0 && data.len() > expected_len {
        data.truncate(expected_len);
    }
    Ok(data)
}

/// Find a tensor in the base snapshot, following the alias if the base stored
/// one under that name.
///
/// Deduplication keeps the first of a set of identical tensors and records the
/// rest as `Alias` entries pointing at it — and which one comes first is
/// decided by the order the state dict was iterated in. That order is not
/// stable across saves: wrapping a model differently, or an optimizer that
/// rebuilds its groups, is enough to swap them. When it swaps, the tensor that
/// was the alias is now the one carrying bytes, it is unchanged since the base
/// so the save writes it `Skipped`, and resolving that skip lands on the
/// base's alias entry — which holds no bytes and cannot be read on its own.
///
/// Following the reference here is what the loader already does within a
/// single snapshot; the base is no different. Without it a perfectly good
/// checkpoint of a model with tied weights is simply unreadable.
fn resolve_base_entry(
    base_id: uuid::Uuid,
    name: &str,
    find_base_entry: &BaseEntryResolver<'_>,
) -> Result<BaseEntry> {
    let mut current = name.to_string();
    // One hop is the rule: an alias points at a tensor that holds bytes. The
    // bound is for a manifest that is corrupt or written by something else —
    // a cycle here would hang a load rather than fail it.
    for _ in 0..8 {
        let (entry, compression, pack) = find_base_entry(base_id, &current)?;
        if entry.storage != TensorStorage::Alias {
            return Ok((entry, compression, pack));
        }
        current = entry.alias_of.clone().ok_or_else(|| {
            MoonclipError::NotFound(format!("Alias '{current}' in the base has no target"))
        })?;
    }

    Err(MoonclipError::Delta(format!(
        "Alias chain starting at '{name}' in base snapshot {base_id} does not end"
    )))
}


/// The compressed bytes of `entry` are the ones it was written with, where
/// it recorded their hash (cheap with xxHash3).
fn verify_compressed(entry: &TensorEntry, compressed: &[u8]) -> Result<()> {
    if let Some(ref expected) = entry.hash_compressed {
        let actual = hash_hex(compressed);
        if &actual != expected {
            return Err(MoonclipError::IntegrityError {
                expected: expected.clone(),
                actual,
            });
        }
    }
    Ok(())
}

/// Load raw bytes without uncasting.
fn load_tensor_raw(
    entry: &TensorEntry,
    snap_base_id: Option<uuid::Uuid>,
    storage: &dyn StorageBackend,
    compression: &CompressionAlgo,
    pack: PackSource<'_>,
    find_base_entry: &BaseEntryResolver<'_>,
) -> Result<Vec<u8>> {
    match entry.storage {
        // Aliases are resolved by the caller once every other tensor in
        // the snapshot has been loaded — their bytes live under another
        // name in the same rank entry.
        TensorStorage::Alias => Err(MoonclipError::NotFound(format!(
            "Tensor '{}' is an alias of '{}' and must be resolved after the \
             snapshot's other tensors",
            entry.name,
            entry.alias_of.as_deref().unwrap_or("?")
        ))),
        TensorStorage::Skipped => {
            // Load from base snapshot
            let base_id = snap_base_id.ok_or_else(|| {
                MoonclipError::Delta(format!(
                    "Tensor '{}' is skipped but snapshot has no base",
                    entry.name
                ))
            })?;
            let (base_entry, base_compression, base_pack) =
                resolve_base_entry(base_id, &entry.name, find_base_entry)?;
            load_tensor_raw(
                &base_entry,
                None,
                storage,
                &base_compression,
                base_pack.as_source(),
                find_base_entry,
            )
        }
        TensorStorage::Full => {
            let compressed = extract_compressed(entry, storage, pack)?;
            verify_compressed(entry, &compressed)?;
            shuffle::decompress_stored(&compressed, entry, compression)
        }
        TensorStorage::DeltaXor => {
            let compressed = extract_compressed(entry, storage, pack)?;
            // Before the decompression, as a full tensor's are: its frames'
            // headers say how much to allocate, and a bit flipped in one
            // asked for terabytes - the process aborted at resume, where an
            // error would have let the caller fall back to an older step
            // (GPU-468).
            verify_compressed(entry, &compressed)?;
            let mut delta_data = compression::decompress(&compressed, compression, entry.raw_size)?;
            // Each buffer goes as soon as the next one exists: with a thread
            // per core loading at once, every tensor-sized buffer kept alive
            // here is that many times over in the load's peak (GPU-443).
            drop(compressed);
            if entry.shuffled {
                delta_data = shuffle::unshuffle(&delta_data, shuffle::element_size(&entry.dtype));
            }

            // Load base tensor
            let base_id = snap_base_id.ok_or_else(|| {
                MoonclipError::Delta(format!(
                    "Delta tensor '{}' has no base snapshot",
                    entry.name
                ))
            })?;
            let (base_entry, base_compression, base_pack) =
                resolve_base_entry(base_id, &entry.name, find_base_entry)?;
            let mut raw = load_tensor_raw(
                &base_entry,
                None,
                storage,
                &base_compression,
                base_pack.as_source(),
                find_base_entry,
            )?;

            // Apply XOR delta, over the base: nothing else reads it.
            delta::apply_delta_in_place(&mut raw, &delta_data)?;
            drop(delta_data);

            // Verify reconstructed tensor integrity
            let actual = hash_hex(&raw);
            if actual != entry.hash_raw {
                return Err(MoonclipError::IntegrityError {
                    expected: entry.hash_raw.clone(),
                    actual,
                });
            }

            Ok(raw)
        }
    }
}

/// Process multiple tensors in parallel using rayon.
/// Returns entries and data to write, preserving order.
///
/// Takes references so the caller can leave deduplicated tensors out
/// without copying the ones it keeps, each with its hash from
/// [`dedup_plan`].
pub fn process_tensors_parallel(
    tensors: &[(&TensorData, &str)],
    base_cache: Option<&BaseCache>,
    compression: &CompressionAlgo,
    delta_max_ratio: f64,
    save_dtype: &DTypePolicy,
) -> Result<Vec<ProcessedTensor>> {
    use rayon::prelude::*;

    tensors
        .par_iter()
        .map(|&(tensor, hash)| {
            process_hashed_tensor(
                tensor,
                Some(hash),
                base_cache,
                compression,
                delta_max_ratio,
                save_dtype,
            )
        })
        .collect()
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::{DType, DTypePolicy};
    use crate::storage::LocalStorage;

    /// Deterministic pseudo-random bytes.
    ///
    /// Real weight tensors barely compress, so tests that exercise the
    /// delta/full decision must not use runs of constant bytes: those
    /// compress to almost nothing in full form, and a delta against them
    /// legitimately saves nothing.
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

    fn td(name: &str, data: Vec<u8>, dtype: &str) -> TensorData {
        TensorData {
            name: name.into(),
            shape: vec![data.len()],
            dtype: dtype.into(),
            data,
        }
    }

    /// Regression: tied input/output embeddings are the same bytes under
    /// two names. Storing both is what made Moonclip's checkpoints larger
    /// than `torch.save`'s, whose pickler memoizes shared storages.
    #[test]
    fn dedup_plan_aliases_tied_weights() {
        let shared = noise(64_000, 0x77);
        let tensors = vec![
            td("token_emb.weight", shared.clone(), "float32"),
            td("blocks.0.attn.qkv.weight", noise(64_000, 0x88), "float32"),
            td("head.weight", shared, "float32"),
        ];

        let (plan, _) = dedup_plan(&tensors);
        assert_eq!(plan[0], None, "first occurrence holds the bytes");
        assert_eq!(plan[1], None, "distinct tensor is stored on its own");
        assert_eq!(plan[2].as_deref(), Some("token_emb.weight"));
    }

    /// The hash `dedup_plan` took is the stored tensor's when nothing casts
    /// it, so it is not taken twice (GPU-605); a cast changes the bytes, and
    /// the hash is then of what is stored.
    #[test]
    fn the_dedup_hash_is_reused_unless_a_cast_changes_the_bytes() {
        let compression = CompressionAlgo::Zstd { level: 1 };
        let tensors = vec![td("w", noise(64_000, 0x55), "float32")];
        let (_, hashes) = dedup_plan(&tensors);
        assert_eq!(hashes[0], hash_hex(&tensors[0].data));

        let uncast =
            process_hashed_tensor(&tensors[0], Some("from-dedup"), None, &compression, 0.95, &DTypePolicy::none())
                .unwrap();
        assert_eq!(uncast.entry.hash_raw, "from-dedup", "the bytes were hashed again");

        let cast = process_hashed_tensor(
            &tensors[0],
            Some("from-dedup"),
            None,
            &compression,
            0.95,
            &DTypePolicy::uniform(DType::BFloat16),
        )
        .unwrap();
        let (stored, _, _) = cast::cast_tensor(&tensors[0].data, "float32", &DType::BFloat16).unwrap();
        assert_eq!(cast.entry.hash_raw, hash_hex(&stored), "a cast tensor kept the hash of its uncast bytes");
    }

    #[test]
    fn dedup_plan_separates_dtypes_and_small_tensors() {
        let bytes = noise(64_000, 0x99);
        let tensors = vec![
            td("a", bytes.clone(), "float32"),
            // Same bytes, different dtype: the cast applied later differs,
            // so these must not share storage.
            td("b", bytes, "int32"),
            // Below the size threshold: an extra manifest entry would cost
            // more than the bytes it saves.
            td("tiny_a", vec![1u8; 64], "float32"),
            td("tiny_b", vec![1u8; 64], "float32"),
        ];

        let (plan, _) = dedup_plan(&tensors);
        assert_eq!(plan[1], None, "different dtype must not alias");
        assert_eq!(plan[3], None, "tiny tensors are not aliased");
    }

    fn make_base_cache(
        storage: Arc<dyn StorageBackend>,
        entries: Vec<TensorEntry>,
        compression: &CompressionAlgo,
    ) -> BaseCache {
        let entry_map = entries.into_iter().map(|e| (e.name.clone(), e)).collect();
        BaseCache {
            storage,
            pack_file: None,
            reader: None,
            entries: entry_map,
            compression: compression.clone(),
            raw: None,
        }
    }

    /// The same base, but with its raw bytes already in memory — what the
    /// coordinator hands over when it retained the last full snapshot.
    fn make_base_cache_in_memory(
        storage: Arc<dyn StorageBackend>,
        entries: Vec<TensorEntry>,
        compression: &CompressionAlgo,
        raw: Vec<(&str, Vec<u8>)>,
    ) -> BaseCache {
        let mut cache = make_base_cache(storage, entries, compression);
        cache.raw = Some(Arc::new(
            raw.into_iter().map(|(n, d)| (n.to_string(), d)).collect(),
        ));
        cache
    }

    #[test]
    fn skip_identical_tensor() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        // Save a "base" tensor
        let data = vec![42u8; 8192];
        let raw_hash = hash_hex(&data);
        let compressed = compression::compress(&data, &compression).unwrap();
        let base_filename = "snapshots/base/rank_0/test_tensor.bin".to_string();
        storage.put(&base_filename, &compressed).unwrap();

        let base_entry = TensorEntry {
            name: "test_tensor".into(),
            shape: vec![8192],
            dtype: "uint8".into(),
            storage: TensorStorage::Full,
            alias_of: None,
            filename: Some(base_filename),
            offset: 0,
            compressed_size: compressed.len() as u64,
            raw_size: 8192,
            hash_raw: raw_hash.clone(),
            hash_compressed: None,
            shuffled: false,
            original_dtype: None,
            quant_scale: None,
        };

        let cache = make_base_cache(Arc::clone(&storage), vec![base_entry], &compression);

        // Process same tensor again → should be Skipped
        let tensor = TensorData {
            name: "test_tensor".into(),
            shape: vec![8192],
            dtype: "uint8".into(),
            data: data.clone(),
        };

        let result = process_tensor(
            &tensor,
            Some(&cache),
            &compression,
            0.5,
            &DTypePolicy::none(),
        )
        .unwrap();

        assert_eq!(result.entry.storage, TensorStorage::Skipped);
        assert!(result.write_data.is_none());
    }

    #[test]
    fn delta_on_small_change() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data_v1 = noise(50_000, 0xabcd);
        let compressed_v1 = compression::compress(&data_v1, &compression).unwrap();
        let base_filename = "snapshots/base/rank_0/big_tensor.bin".to_string();
        storage.put(&base_filename, &compressed_v1).unwrap();

        let base_entry = TensorEntry {
            name: "big_tensor".into(),
            shape: vec![50_000],
            dtype: "uint8".into(),
            storage: TensorStorage::Full,
            alias_of: None,
            filename: Some(base_filename),
            offset: 0,
            compressed_size: compressed_v1.len() as u64,
            raw_size: 50_000,
            hash_raw: hash_hex(&data_v1),
            hash_compressed: None,
            shuffled: false,
            original_dtype: None,
            quant_scale: None,
        };

        let cache = make_base_cache(Arc::clone(&storage), vec![base_entry], &compression);

        // Change 2 bytes
        let mut data_v2 = data_v1.clone();
        data_v2[0] = 1;
        data_v2[25000] = 2;

        let tensor = TensorData {
            name: "big_tensor".into(),
            shape: vec![50_000],
            dtype: "uint8".into(),
            data: data_v2,
        };

        let result = process_tensor(
            &tensor,
            Some(&cache),
            &compression,
            0.95,
            &DTypePolicy::none(),
        )
        .unwrap();

        assert_eq!(result.entry.storage, TensorStorage::DeltaXor);
        assert!(result.write_data.is_some());
        assert!(result.entry.compressed_size < 1000);
    }

    #[test]
    fn dense_change_falls_back_to_full() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data_v1 = noise(200_000, 0x1111);
        let compressed_v1 = compression::compress(&data_v1, &compression).unwrap();
        let base_filename = "snapshots/base/rank_0/dense.bin".to_string();
        storage.put(&base_filename, &compressed_v1).unwrap();

        let base_entry = TensorEntry {
            name: "dense".into(),
            shape: vec![200_000],
            dtype: "uint8".into(),
            storage: TensorStorage::Full,
            alias_of: None,
            filename: Some(base_filename),
            offset: 0,
            compressed_size: compressed_v1.len() as u64,
            raw_size: 200_000,
            hash_raw: hash_hex(&data_v1),
            hash_compressed: None,
            shuffled: false,
            original_dtype: None,
            quant_scale: None,
        };

        let cache = make_base_cache(Arc::clone(&storage), vec![base_entry], &compression);

        // Unrelated data: the XOR is as incompressible as the tensor
        // itself, so the delta buys nothing and must be stored Full.
        let data_v2 = noise(200_000, 0x2222);
        let tensor = TensorData {
            name: "dense".into(),
            shape: vec![200_000],
            dtype: "uint8".into(),
            data: data_v2,
        };

        let result = process_tensor(&tensor, Some(&cache), &compression, 0.95, &DTypePolicy::none()).unwrap();
        assert_eq!(result.entry.storage, TensorStorage::Full);
        assert!(result.write_data.is_some());
    }

    #[test]
    fn full_save_no_base() {
        let compression = CompressionAlgo::Zstd { level: 1 };

        let tensor = TensorData {
            name: "new_tensor".into(),
            shape: vec![1024],
            dtype: "float32".into(),
            data: vec![7u8; 4096],
        };

        let result = process_tensor(
            &tensor,
            None,
            &compression,
            0.5,
            &DTypePolicy::none(),
        )
        .unwrap();

        assert_eq!(result.entry.storage, TensorStorage::Full);
        assert!(result.write_data.is_some());
        assert!(result.entry.hash_compressed.is_some());
    }

    // ── Read path ───────────────────────────────────────────────────
    //
    // Everything above tests what a save decides. These test that the
    // decision can be undone, which is the only thing a checkpoint is for.
    // A save that cannot be read back is worse than no save at all: the run
    // paid for it and finds out at resume.

    /// Put processed bytes where the entry will look for them.
    fn persist(
        storage: &dyn StorageBackend,
        mut entry: TensorEntry,
        data: Option<Vec<u8>>,
        path: &str,
    ) -> TensorEntry {
        if let Some(bytes) = data {
            storage.put(path, &bytes).unwrap();
            entry.filename = Some(path.into());
        }
        entry
    }

    /// A resolver over a fixed set of base entries, standing in for what the
    /// coordinator reads out of the manifest at load time.
    /// What a base lookup hands back: the entry, how it was compressed,
    /// and its bytes when the caller already holds them.
    type Resolved = (TensorEntry, CompressionAlgo, OwnedPack);

    fn base_resolver(
        entries: Vec<TensorEntry>,
        compression: CompressionAlgo,
    ) -> impl Fn(uuid::Uuid, &str) -> Result<Resolved> + Sync {
        let map: HashMap<String, TensorEntry> =
            entries.into_iter().map(|e| (e.name.clone(), e)).collect();
        move |_id, name| {
            map.get(name)
                .cloned()
                .map(|e| (e, compression.clone(), OwnedPack::PerFile))
                .ok_or_else(|| MoonclipError::NotFound(name.into()))
        }
    }

    /// Store `data` as a Full tensor and hand back its entry, the way a first
    /// save leaves the base snapshot.
    fn store_base(
        storage: &Arc<dyn StorageBackend>,
        name: &str,
        data: &[u8],
        dtype: &str,
        compression: &CompressionAlgo,
    ) -> TensorEntry {
        let tensor = td(name, data.to_vec(), dtype);
        let processed = process_tensor(&tensor, None, compression, 0.95, &DTypePolicy::none()).unwrap();
        assert_eq!(processed.entry.storage, TensorStorage::Full);
        persist(
            storage.as_ref(),
            processed.entry,
            processed.write_data,
            &format!("base/{name}.bin"),
        )
    }

    /// Keeping the base in memory is an optimisation, so the only thing that
    /// matters is that it changes nothing: the same delta, byte for byte, as
    /// the base read back from disk.
    #[test]
    fn an_in_memory_base_produces_the_same_delta_as_disk() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let v1 = noise(40_000, 0x1357);
        let base_entry = store_base(&storage, "w", &v1, "float32", &compression);

        let mut v2 = v1.clone();
        v2[7] ^= 0x3f;
        v2[30_000] ^= 0x81;
        let tensor = td("w", v2, "float32");

        let from_disk = process_tensor(
            &tensor,
            Some(&make_base_cache(
                Arc::clone(&storage),
                vec![base_entry.clone()],
                &compression,
            )),
            &compression,
            0.95,
            &DTypePolicy::none(),
        )
        .unwrap();

        let from_memory = process_tensor(
            &tensor,
            Some(&make_base_cache_in_memory(
                Arc::clone(&storage),
                vec![base_entry],
                &compression,
                vec![("w", v1)],
            )),
            &compression,
            0.95,
            &DTypePolicy::none(),
        )
        .unwrap();

        assert_eq!(from_disk.entry.storage, TensorStorage::DeltaXor);
        assert_eq!(from_memory.entry.storage, from_disk.entry.storage);
        assert_eq!(from_memory.entry.hash_raw, from_disk.entry.hash_raw);
        assert_eq!(from_memory.entry.shuffled, from_disk.entry.shuffled);
        assert_eq!(
            from_memory.write_data, from_disk.write_data,
            "the retained base must produce an identical delta"
        );
    }

    /// Proves the retained bytes are actually what gets used: there is no
    /// base on disk at all here, so a delta can only come from memory.
    #[test]
    fn an_in_memory_base_needs_no_disk_read() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let v1 = noise(40_000, 0x2468);
        // An entry that describes a file which was never written.
        let base_entry = TensorEntry {
            name: "w".into(),
            shape: vec![40_000],
            dtype: "float32".into(),
            original_dtype: None,
            quant_scale: None,
            storage: TensorStorage::Full,
            alias_of: None,
            filename: Some("nowhere/w.bin".into()),
            offset: 0,
            compressed_size: 1234,
            raw_size: 40_000,
            hash_raw: hash_hex(&v1),
            hash_compressed: None,
            shuffled: false,
        };

        let mut v2 = v1.clone();
        v2[900] ^= 0x11;
        let cache = make_base_cache_in_memory(
            Arc::clone(&storage),
            vec![base_entry],
            &compression,
            vec![("w", v1)],
        );

        let processed = process_tensor(
            &td("w", v2, "float32"),
            Some(&cache),
            &compression,
            0.95,
            &DTypePolicy::none(),
        )
        .unwrap();

        assert_eq!(
            processed.entry.storage,
            TensorStorage::DeltaXor,
            "with no base on disk, a delta can only have come from memory"
        );
    }

    #[test]
    fn a_full_tensor_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data = noise(40_000, 0x11);
        let entry = store_base(&storage, "w", &data, "float32", &compression);

        assert!(entry.shuffled, "an fp32 full goes through the byte shuffle (GPU-596)");

        let resolve = base_resolver(vec![], compression.clone());
        let got =
            load_tensor(&entry, None, storage.as_ref(), &compression, PackSource::PerFile, &resolve).unwrap();
        assert_eq!(got, data);
    }

    /// One-byte elements have no planes: their fulls are stored as they are,
    /// and say so.
    #[test]
    fn a_full_of_bytes_is_not_shuffled() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };
        let entry = store_base(&storage, "w", &noise(40_000, 0x12), "uint8", &compression);
        assert!(!entry.shuffled);
    }

    /// A full written before GPU-596 holds its bytes in element order and an
    /// entry that says `shuffled: false`: it has to read back as it always
    /// did, since stores written by 0.4.8 and before are full of them.
    #[test]
    fn a_full_written_before_the_shuffle_still_reads() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data = noise(40_000, 0x13);
        // As make_full_entry wrote it until GPU-596.
        let compressed = compression::compress(&data, &compression).unwrap();
        storage.put("old/w.bin", &compressed).unwrap();
        let entry = TensorEntry {
            name: "w".into(),
            shape: vec![10_000],
            dtype: "float32".into(),
            original_dtype: None,
            quant_scale: None,
            storage: TensorStorage::Full,
            alias_of: None,
            filename: Some("old/w.bin".into()),
            offset: 0,
            compressed_size: compressed.len() as u64,
            raw_size: data.len() as u64,
            hash_raw: hash_hex(&data),
            hash_compressed: Some(hash_hex(&compressed)),
            shuffled: false,
        };

        let resolve = base_resolver(vec![], compression.clone());
        let got =
            load_tensor(&entry, None, storage.as_ref(), &compression, PackSource::PerFile, &resolve).unwrap();
        assert_eq!(got, data);

        // And it stays a base a new delta can be taken against.
        let mut next = data.clone();
        next[400] ^= 0x01;
        let cache = make_base_cache(Arc::clone(&storage), vec![entry.clone()], &compression);
        let processed =
            process_tensor(&td("w", next.clone(), "float32"), Some(&cache), &compression, 0.95, &DTypePolicy::none())
                .unwrap();
        assert_eq!(processed.entry.storage, TensorStorage::DeltaXor);
        let delta = persist(storage.as_ref(), processed.entry, processed.write_data, "delta/w.bin");
        let resolve = base_resolver(vec![entry], compression.clone());
        let got = load_tensor(
            &delta,
            Some(uuid::Uuid::new_v4()),
            storage.as_ref(),
            &compression,
            PackSource::PerFile,
            &resolve,
        )
        .unwrap();
        assert_eq!(got, next);
    }

    /// The guarantee the byte-shuffle format change rests on. If the filter
    /// were inverted wrongly this would not raise — it would hand back
    /// plausible noise — so the assertion has to be on the bytes.
    #[test]
    fn a_shuffled_delta_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };
        let base_id = uuid::Uuid::new_v4();

        let v1 = noise(40_000, 0xabcd);
        let base_entry = store_base(&storage, "w", &v1, "float32", &compression);

        let mut v2 = v1.clone();
        v2[100] ^= 0xff;
        v2[20_000] ^= 0x0f;

        let cache = make_base_cache(
            Arc::clone(&storage),
            vec![base_entry.clone()],
            &compression,
        );
        let tensor = td("w", v2.clone(), "float32");
        let processed = process_tensor(&tensor, Some(&cache), &compression, 0.95, &DTypePolicy::none())
            .unwrap();

        assert_eq!(processed.entry.storage, TensorStorage::DeltaXor);
        assert!(
            processed.entry.shuffled,
            "an fp32 delta must go through the byte shuffle"
        );

        let entry = persist(
            storage.as_ref(),
            processed.entry,
            processed.write_data,
            "delta/w.bin",
        );
        let resolve = base_resolver(vec![base_entry], compression.clone());
        let got = load_tensor(
            &entry,
            Some(base_id),
            storage.as_ref(),
            &compression,
            PackSource::PerFile,
            &resolve,
        )
        .unwrap();
        assert_eq!(got, v2, "the delta must reconstruct the updated tensor");
    }

    #[test]
    fn a_skipped_tensor_resolves_through_the_base() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };
        let base_id = uuid::Uuid::new_v4();

        let data = noise(40_000, 0x55);
        let base_entry = store_base(&storage, "w", &data, "float32", &compression);

        let cache = make_base_cache(
            Arc::clone(&storage),
            vec![base_entry.clone()],
            &compression,
        );
        let tensor = td("w", data.clone(), "float32");
        let processed = process_tensor(&tensor, Some(&cache), &compression, 0.95, &DTypePolicy::none())
            .unwrap();
        assert_eq!(processed.entry.storage, TensorStorage::Skipped);
        assert!(processed.write_data.is_none(), "a skip writes no bytes");

        // The snapshot stores nothing for this tensor, so the whole value has
        // to come from the base.
        let resolve = base_resolver(vec![base_entry], compression.clone());
        let got = load_tensor(
            &processed.entry,
            Some(base_id),
            storage.as_ref(),
            &compression,
            PackSource::PerFile,
            &resolve,
        )
        .unwrap();
        assert_eq!(got, data);
    }

    /// Corruption has to be reported, not returned. Weights that are subtly
    /// wrong restart a run that then trains on garbage.
    #[test]
    fn corrupted_bytes_are_caught_not_returned() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data = noise(40_000, 0x77);
        let entry = store_base(&storage, "w", &data, "float32", &compression);

        let path = entry.filename.clone().unwrap();
        let mut stored = storage.get(&path).unwrap();
        stored[entry.compressed_size as usize / 2] ^= 0xff;
        storage.put(&path, &stored).unwrap();

        let resolve = base_resolver(vec![], compression.clone());
        let result = load_tensor(&entry, None, storage.as_ref(), &compression, PackSource::PerFile, &resolve);
        assert!(
            matches!(result, Err(MoonclipError::IntegrityError { .. })),
            "expected an integrity error, got {result:?}"
        );
    }

    #[test]
    fn an_alias_cannot_be_loaded_on_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data = noise(40_000, 0x99);
        let target = store_base(&storage, "token_emb", &data, "float32", &compression);
        let alias = make_alias_entry(&td("head", data, "float32"), &target);

        let resolve = base_resolver(vec![], compression.clone());
        let err = load_tensor(&alias, None, storage.as_ref(), &compression, PackSource::PerFile, &resolve)
            .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("token_emb"),
            "the error must name the tensor holding the bytes, got: {message}"
        );
    }

    /// Saving in bf16 to halve the checkpoint must still hand training back
    /// fp32 buffers, or `load_state_dict` fails on dtype.
    #[test]
    fn a_cast_tensor_comes_back_in_its_original_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data = noise(40_000, 0xbb);
        let tensor = td("w", data.clone(), "float32");
        let processed =
            process_tensor(&tensor, None, &compression, 0.95, &DTypePolicy::uniform(DType::BFloat16)).unwrap();

        assert_eq!(processed.entry.dtype, "bfloat16");
        assert_eq!(processed.entry.original_dtype.as_deref(), Some("float32"));
        assert_eq!(
            processed.entry.raw_size as usize,
            data.len() / 2,
            "bf16 is half of fp32 on disk"
        );

        let entry = persist(storage.as_ref(), processed.entry, processed.write_data, "w.bin");
        let resolve = base_resolver(vec![], compression.clone());
        let got =
            load_tensor(&entry, None, storage.as_ref(), &compression, PackSource::PerFile, &resolve).unwrap();
        assert_eq!(
            got.len(),
            data.len(),
            "load must uncast back to fp32 width, not hand back bf16"
        );
    }

    /// The float8 equivalent of `a_cast_tensor_comes_back_in_its_original_dtype`,
    /// and the one that proves the scale survives the manifest: the value is
    /// carried on the entry, not alongside the bytes, so a save path that
    /// computed it correctly and a load path that never read it would both
    /// look right in isolation.
    #[test]
    fn a_float8_tensor_comes_back_scaled_and_in_its_original_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        // Weight-shaped values well outside float8's own ±448: without the
        // scale being applied on both sides, nothing here can come back.
        let values: Vec<f32> = (0..8192).map(|i| ((i as f32) * 0.013).sin() * 3000.0).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let tensor = td("w", data.clone(), "float32");
        let processed =
            process_tensor(&tensor, None, &compression, 0.95, &DTypePolicy::uniform(DType::Float8E4M3)).unwrap();

        assert_eq!(processed.entry.dtype, "float8_e4m3fn");
        assert_eq!(processed.entry.original_dtype.as_deref(), Some("float32"));
        assert_eq!(
            processed.entry.raw_size as usize,
            data.len() / 4,
            "float8 is a quarter of fp32 on disk"
        );
        let scale = processed
            .entry
            .quant_scale
            .expect("a float8 entry must record the scale its bytes mean nothing without");
        assert!(scale > 0.0 && scale.is_finite(), "scale was {scale}");

        let entry = persist(storage.as_ref(), processed.entry, processed.write_data, "w.bin");
        let resolve = base_resolver(vec![], compression.clone());
        let got =
            load_tensor(&entry, None, storage.as_ref(), &compression, PackSource::PerFile, &resolve).unwrap();
        assert_eq!(got.len(), data.len(), "load must uncast back to fp32 width");

        let back: Vec<f32> = got
            .chunks_exact(4)
            .map(|q| f32::from_le_bytes([q[0], q[1], q[2], q[3]]))
            .collect();
        let amax = values.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = values
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs() / amax)
            .fold(0f32, f32::max);
        assert!(
            worst < 0.05,
            "values came back off by {worst} of amax — the scale did not survive"
        );
    }

    /// A tensor that arrives already float8 is stored as it is: no cast, no
    /// scale, no `original_dtype`, and the same bytes back. This is the half
    /// of float8 support that is genuinely lossless, and it must stay that
    /// way even with a `save_dtype` set — casting it up to bf16 to honour the
    /// setting would double the size of the one dtype chosen to shrink it.
    #[test]
    fn a_native_float8_tensor_is_stored_untouched_whatever_save_dtype_says() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let compression = CompressionAlgo::Zstd { level: 1 };

        let data = noise(40_000, 0x5e);
        for save_dtype in [DType::None, DType::BFloat16, DType::Float32] {
            let tensor = td("w8", data.clone(), "float8_e4m3fn");
            let processed =
                process_tensor(
                    &tensor,
                    None,
                    &compression,
                    0.95,
                    &DTypePolicy::uniform(save_dtype.clone()),
                )
                .unwrap();

            assert_eq!(processed.entry.dtype, "float8_e4m3fn", "{save_dtype:?}");
            assert_eq!(processed.entry.original_dtype, None, "{save_dtype:?}");
            assert_eq!(processed.entry.quant_scale, None, "{save_dtype:?}");
            assert_eq!(processed.entry.raw_size as usize, data.len(), "{save_dtype:?}");

            let entry = persist(
                storage.as_ref(),
                processed.entry,
                processed.write_data,
                &format!("w8_{save_dtype:?}.bin"),
            );
            let resolve = base_resolver(vec![], compression.clone());
            let got =
                load_tensor(&entry, None, storage.as_ref(), &compression, PackSource::PerFile, &resolve).unwrap();
            assert_eq!(got, data, "{save_dtype:?}: float8 bytes must be bit-exact");
        }
    }

    /// An unchanged tensor is stored once and referenced afterwards. The
    /// reference has to carry its own scale: the skip is decided on the
    /// *quantized* bytes, so a later step whose values are an exact multiple
    /// of an earlier one's produces identical bytes under a different scale,
    /// and reusing the base's scale would hand back the wrong magnitudes with
    /// nothing to show for it.
    #[test]
    fn a_skipped_float8_tensor_keeps_its_own_scale() {
        let values: Vec<f32> = (0..4096).map(|i| ((i as f32) * 0.11).sin()).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let compression = CompressionAlgo::Zstd { level: 1 };

        let first = process_tensor(
            &td("w", data.clone(), "float32"),
            None,
            &compression,
            0.95,
            &DTypePolicy::uniform(DType::Float8E4M3),
        )
        .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let base_entry = persist(
            storage.as_ref(),
            first.entry.clone(),
            first.write_data,
            "w.bin",
        );

        let cache = BaseCache {
            storage: Arc::clone(&storage),
            pack_file: None,
            reader: None,
            entries: HashMap::from([("w".to_string(), base_entry)]),
            compression: compression.clone(),
            raw: None,
        };

        // Same values scaled by 4: the quantized bytes are identical, so the
        // hash matches and the tensor is skipped — but it is four times as
        // large, and only the entry's own scale says so.
        let scaled: Vec<u8> = values
            .iter()
            .flat_map(|v| (v * 4.0).to_le_bytes())
            .collect();
        let second = process_tensor(
            &td("w", scaled, "float32"),
            Some(&cache),
            &compression,
            0.95,
            &DTypePolicy::uniform(DType::Float8E4M3),
        )
        .unwrap();

        assert_eq!(
            second.entry.storage,
            TensorStorage::Skipped,
            "identical quantized bytes should still skip"
        );
        let base_scale = first.entry.quant_scale.unwrap();
        let skip_scale = second.entry.quant_scale.unwrap();
        assert!(
            (skip_scale / base_scale - 4.0).abs() < 1e-3,
            "the skipped entry kept the base's scale ({base_scale}) instead of its own \
             ({skip_scale})"
        );
    }
}
