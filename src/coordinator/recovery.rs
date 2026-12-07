//! Putting a store back together at open time.
//!
//! Everything here runs once, in `Core::new`, before anything has trained, and
//! every function takes the storage and the manifest rather than a `Core`:
//! recovery decides what the coordinator's starting state *is*, so it cannot
//! be a method on the thing it is deciding.
//!
//! Two failures are covered, and they are not the same one. A checkpoint whose
//! packs are on disk but whose manifest entry never landed is **complete and
//! unreferenced** — a process killed between the two writes — and is recovered
//! by reading the packs' own descriptors. A checkpoint whose data is missing or
//! corrupt is neither, and is reclaimed instead of resurrected.

use super::*;

/// How old a half-written file is before startup takes it for abandoned: a
/// save is minutes, and no rank is an hour into writing one file.
const STALE_PARTIAL: std::time::Duration = std::time::Duration::from_secs(3600);

fn rebuild_from_packs(
    storage: &dyn StorageBackend,
    id: &str,
    files: &[String],
) -> Option<Snapshot> {
    let mut descriptors: Vec<pack::PackDescriptor> = Vec::new();

    for file in files.iter().filter(|f| f.ends_with(".pack")) {
        let header = storage.get_range(file, 0, pack::HEADER_LEN as usize).ok()?;
        // No header means a pack written before this format. It still loads
        // through the manifest; it just cannot be recovered without one.
        let (offset, length) = pack::decode_header(&header)?;
        let encoded = storage.get_range(file, offset, length as usize).ok()?;
        if encoded.len() != length as usize {
            return None; // truncated write
        }
        let descriptor: pack::PackDescriptor = serde_json::from_slice(&encoded).ok()?;
        if descriptor.snapshot_id.to_string() != id {
            return None; // a pack claiming to belong somewhere else
        }
        descriptors.push(descriptor);
    }

    let first = descriptors.first()?.clone();

    // Every rank has to be here. A snapshot missing one rank's shard is not a
    // smaller checkpoint, it is an unusable one.
    let ranks: HashMap<u32, RankEntry> = descriptors
        .iter()
        .map(|d| (d.rank.rank, d.rank.clone()))
        .collect();
    if ranks.len() as u32 != first.world_size {
        return None;
    }

    Some(Snapshot {
        // A snapshot recovered from its sidecars was pinned or not; the pin
        // lives in the manifest that was lost, so this starts unpinned.
        pinned: false,
        id: first.snapshot_id,
        step: first.step,
        created_at: first.created_at,
        ranks,
        base_snapshot_id: first.base_snapshot_id,
        metadata: first.metadata,
        compression: first.compression,
        finalized: true,
    })
}

/// Whether every byte the snapshot claims is present and intact.
///
/// Presence is not enough. A pack of the right length can still be a truncated
/// write padded by the filesystem, or a partial flush — and a snapshot readmitted
/// on those terms would fail much later, during a resume, which is the worst
/// moment to discover it. So each tensor's stored hash is checked against the
/// bytes actually on disk.
///
/// Reading the pack to do that is affordable precisely because this only runs
/// for orphans, which exist only after a crash.
fn snapshot_data_is_intact(storage: &dyn StorageBackend, snapshot: &Snapshot) -> bool {
    for rank_entry in snapshot.ranks.values() {
        // One handle per pack for every tensor checked in it (GPU-608). A
        // pack that cannot be opened fails the first read below.
        let reader = rank_entry.pack_file.as_ref().and_then(|pack| storage.open_ranged(pack).ok().flatten());
        for tensor in &rank_entry.tensors {
            // Skipped tensors and aliases store no bytes of their own; they
            // resolve through the base or through a sibling.
            let Some(ref expected) = tensor.hash_compressed else {
                continue;
            };

            let read = match (&rank_entry.pack_file, &tensor.filename) {
                (Some(pack), _) => crate::storage::read_range(
                    storage,
                    reader.as_deref(),
                    pack,
                    tensor.offset,
                    tensor.compressed_size as usize,
                ),
                (None, Some(file)) => storage.get(file),
                (None, None) => return false,
            };

            let Ok(bytes) = read else { return false };
            if bytes.len() != tensor.compressed_size as usize {
                return false;
            }
            if &crate::hash::hash_hex(&bytes) != expected {
                return false;
            }
        }
    }
    true
}

/// Recover snapshot data that no manifest entry refers to, or delete it.
///
/// A checkpoint lands in two stages: the bytes go to storage, then the manifest
/// that names them. A process killed between the two leaves data with nothing
/// pointing at it. Resume is right to ignore it while it stays that way — a
/// snapshot the manifest does not list must never be trusted — but leaving it
/// there forever is not right either: `apply_retention` walks
/// `manifest.snapshots`, so it cannot see those files and they outlive the run.
///
/// Seen in the field, not hypothesised: an FSDP run over eight GPUs killed with
/// SIGKILL mid-checkpoint left three snapshot directories against one manifest
/// entry, and resumed four steps further back than it needed to.
///
/// So each orphan is judged rather than assumed:
///
/// * it describes itself (`snapshot.json`), its data passes its own hashes, it
///   is finalised, and any base it deltas against is present → **put it back in
///   the manifest**. It was a complete checkpoint; only the bookkeeping was lost.
/// * anything else — no description, failed hashes, a missing base → **delete
///   it**. That is a write that never finished, and there is nothing to save.
///
/// **Startup is the only safe moment.** Here this process has submitted no save
/// and the background saver does not exist yet, so nothing it might touch is in
/// flight. What remains is a *different* process writing to the same storage
/// root concurrently — but two coordinators sharing a root already overwrite
/// each other's manifest, so that arrangement is broken well before this is.
///
/// Only directories named by a parsable UUID are considered. Anything else
/// under `snapshots/` was put there by something other than this code, and
/// guessing about it is how a cleanup routine deletes data it did not own.
///
/// Failures are logged and swallowed: this is housekeeping and must never stop
/// a training run from starting. Returns true when the manifest changed.
///
/// Called on rank 0 at startup, it also sweeps the files a killed write left
/// under `snapshots/` ([`StorageBackend::sweep_partials`]).
pub(super) fn recover_or_reclaim_orphans(storage: &dyn StorageBackend, manifest: &mut Manifest) -> bool {
    // First, what a write killed half way left behind (GPU-468). Older than
    // an hour only: another rank sharing this root may be writing one now.
    match storage.sweep_partials("snapshots", STALE_PARTIAL) {
        Ok(0) => {}
        Ok(freed) => eprintln!("[Moonclip] Removed {freed} bytes of writes that were never finished"),
        Err(e) => eprintln!("[Moonclip] Could not look for unfinished writes: {e}"),
    }

    let known: std::collections::HashSet<String> = manifest
        .snapshots
        .iter()
        .map(|s| s.id.to_string())
        .collect();

    let files = match storage.list("snapshots") {
        Ok(files) => files,
        Err(e) => {
            eprintln!("[Moonclip] Could not list snapshots: {e}");
            return false;
        }
    };

    let mut orphans: HashMap<String, Vec<String>> = HashMap::new();
    for file in files {
        let Some(id) = file
            .strip_prefix("snapshots/")
            .and_then(|rest| rest.split('/').next())
        else {
            continue;
        };
        if known.contains(id) || Uuid::parse_str(id).is_err() {
            continue;
        }
        orphans.entry(id.to_string()).or_default().push(file);
    }

    if orphans.is_empty() {
        return false;
    }

    // Read every candidate's description first, then admit them oldest-first:
    // a delta can only go back if its base is already there, and its base may
    // itself be one of these orphans.
    let mut candidates: Vec<Snapshot> = Vec::new();
    let mut rejects: Vec<String> = Vec::new();

    for (id, files) in &orphans {
        let described = rebuild_from_packs(storage, id, files);
        match described {
            Some(snapshot) if snapshot_data_is_intact(storage, &snapshot) => {
                candidates.push(snapshot)
            }
            _ => rejects.push(id.clone()),
        }
    }
    // In the order they were saved, not by step: a delta's base is always
    // saved before it, but after a resume from an older step it can be a
    // larger step - a delta at step 1 against a full at step 5 - and sorted by
    // step that delta came first, found no base, and had its files deleted.
    candidates.sort_by_key(|s| (s.created_at, s.step));

    let mut recovered = 0usize;
    for snapshot in candidates {
        let base_present = match snapshot.base_snapshot_id {
            None => true,
            Some(base) => manifest.snapshots.iter().any(|s| s.id == base),
        };
        if !base_present {
            // A delta whose base is gone reconstructs nothing.
            rejects.push(snapshot.id.to_string());
            continue;
        }
        manifest.snapshots.push(snapshot);
        recovered += 1;
    }

    let mut reclaimed = 0usize;
    for id in &rejects {
        for file in orphans.get(id).into_iter().flatten() {
            if let Err(e) = storage.delete(file) {
                eprintln!("[Moonclip] Could not delete orphaned {file}: {e}");
            }
        }
        // Best effort: the bytes are already gone, and an empty directory left
        // behind costs an inode, not a checkpoint.
        let _ = storage.remove_dir(&format!("snapshots/{id}"));
        reclaimed += 1;
    }

    if recovered > 0 {
        // Save order again, which `load_latest` reads as "newest last": by
        // step, a write a rewind left behind, pinned, came back as the newest.
        manifest.snapshots.sort_by_key(|s| (s.created_at, s.step));
        eprintln!(
            "[Moonclip] Recovered {recovered} complete checkpoint(s) a previous \
             run wrote but was killed before recording"
        );
    }
    if reclaimed > 0 {
        eprintln!(
            "[Moonclip] Discarded {reclaimed} incomplete snapshot(s) left by an \
             interrupted run"
        );
    }

    recovered > 0
}

/// The store's manifest, or a new one, governed by `config`'s retention.
///
/// **The retention and lineage are the opener's, not the store's.** The manifest records
/// the policy it was written under, and an existing store used to keep that
/// one whatever the manager opening it was given: a run resumed with another
/// `keep_last`, or moved from a delta at every step to a full every
/// checkpoint mid-run (GPU-418), went on keeping and cutting snapshots by the
/// numbers of the first run that made the store, and said nothing. The policy
/// is how this process wants its saves kept, so this process says it.
pub(super) fn load_manifest(storage: &dyn StorageBackend, config: &CoordinatorConfig) -> Result<Manifest> {
    match crate::manifest_io::load(storage, None)? {
        Some(mut manifest) => {
            manifest.retention = config.retention.clone();
            // And the rollback snapshots it keeps, for the same reason: a
            // store reopened without them went on protecting the old ones,
            // over every cap (GPU-566).
            manifest.lineage = config.lineage.clone();
            Ok(manifest)
        }
        None => Ok(Manifest {
            world_size: config.world_size,
            retention: config.retention.clone(),
            lineage: config.lineage.clone(),
            ..Default::default()
        }),
    }
}

/// Every file `snapshot` names for `rank`, or for all its ranks with `None`:
/// the pack, and any tensor stored in a file of its own.
pub(super) fn files_of(snapshot: &Snapshot, rank: Option<u32>) -> Vec<String> {
    let mut files = Vec::new();
    for (id, entry) in &snapshot.ranks {
        if rank.is_some_and(|r| r != *id) {
            continue;
        }
        files.extend(entry.pack_file.iter().cloned());
        files.extend(entry.tensors.iter().filter_map(|t| t.filename.clone()));
    }
    files
}

/// Whether every file a snapshot names is on this disk or in the bucket.
///
/// Used after a restore from remote, where the manifest and the data it points
/// at travel separately and can arrive out of step. A snapshot that is missing
/// a pack is not a degraded snapshot, it is an unloadable one, and leaving it
/// in the manifest turns a resume into a failure at the first read.
///
/// The bucket counts since GPU-239: a restore brings down only what a resume
/// needs, and a snapshot whose files are in the bucket is one a load fetches
/// when asked. Required to be *here* it was dropped from the manifest, and the
/// next sync uploaded a manifest that no longer named it, leaving its files in
/// the bucket with nothing pointing at them.
pub(super) fn snapshot_is_reachable(
    storage: &dyn StorageBackend,
    in_bucket: &std::collections::HashSet<&str>,
    snapshot: &Snapshot,
) -> bool {
    files_of(snapshot, None)
        .iter()
        .all(|file| in_bucket.contains(file.as_str()) || storage.exists(file).unwrap_or(false))
}
