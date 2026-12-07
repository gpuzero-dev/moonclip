//! How a [`Manifest`] lies in storage: a small index, a file per snapshot, and
//! a journal of what changed since the index was written.
//!
//! **Why not one file.** The manifest used to be written whole, pretty-printed,
//! at every save. Each snapshot in it carries an entry for every tensor -
//! name, shape, two hashes - so the file grew by a model's worth of entries
//! per save, and with a delta at every step it was rewritten once a step at a
//! size proportional to the window. Measured on 2026-10-22 (GPU-261): a model
//! of four parameters, no window to speak of, and 250 steps went from 0.8 s to
//! 20 s as the manifest reached 13 MB; a training loop never waits on the
//! writer until the writer is this far behind, and then it waits every step.
//!
//! **What goes where.** A snapshot's `ranks` - the tensor entries, almost all
//! of its bytes - never change once it is finalised. They go to
//! `snapshots/<id>/ranks.json`, written once, beside the packs they describe.
//! What does change after that - `pinned`, and `finalized` for a multi-rank
//! snapshot still collecting its shards - stays in `manifest.json`, which is
//! an index: one short entry per snapshot, naming the file that holds the
//! rest.
//!
//! **Why a journal.** The index still has an entry per snapshot, and was
//! still written whole at every save: 1.25 MB at 4000 snapshots, which a
//! window with a delta at every step reaches, and a save went from 2.3 ms to
//! 8.2 ms as the store grew (GPU-566). A save now writes one small file,
//! `journal/<generation>/<seq>.json`, saying what changed - snapshots added,
//! with the one each follows, snapshots removed, pins - and the index is
//! written again only when the journal reaches half the store's size. That is
//! a whole-index write every `n / 2` saves, so a save costs the same with 40
//! snapshots or 4000. A file of its own rather than an append: a put is atomic
//! on a disk and in a bucket alike, and no backend has to learn to append.
//!
//! Only a single-rank store keeps a journal, and only while every snapshot is
//! finalised: a multi-rank store has several processes writing its manifest,
//! and a snapshot still collecting shards changes in ways an entry does not
//! describe. Anything the journal cannot say - an order that changed, a
//! retention that changed - writes the index whole, as before.
//!
//! **Generations.** The index carries a generation, and a journal record
//! counts only if it is in that generation's directory, in sequence. Writing
//! the index starts the next generation and then removes the journal, so a
//! crash between the two leaves records of a generation the index already
//! contains, which the next read ignores and the next index write removes. A
//! record that is missing, damaged or out of sequence ends the replay there:
//! what follows it is not trusted, and the snapshots it would have named are
//! directories the index does not know, which startup recovery already judges
//! (`recover_or_reclaim_orphans`).
//!
//! **Checksums.** The index, every `ranks.json` and every record end with a
//! line holding the xxHash3-128 of what comes before it. Tensor bytes always
//! had a hash; the JSON around them did not, and one flipped bit could rename
//! a tensor or change its shape without an error (found on 2026-12-01, see
//! `INVARIANTS.md`). An index that does not match is an error, as one that
//! does not parse always was; a `ranks.json` that does not match makes its
//! snapshot unreadable, which is left out with every delta taken against it.
//!
//! **The order is the guarantee.** The file goes down before the index or the
//! record that names it, as packs do before the manifest. A crash between the
//! two leaves a snapshot directory nothing names, which recovery judges, and a
//! remote sync sends the index last for the same reason. The bucket never
//! holds a journal: the sync sends an index of its own (see
//! [`persist_index`]).
//!
//! **Older stores still open.** An entry with `ranks` inline is read as it
//! always was, a file without a checksum line is a version 3 file, and an
//! index without a generation is generation 0 with no journal. The format
//! version is 4. A Moonclip that predates it fails on the checksum line - it
//! does not parse - rather than reading an index without its journal, and
//! this one refuses an index newer than it knows.

use crate::error::{MoonclipError, Result};
use crate::hash::hash_hex;
use crate::manifest::{
    CompressionAlgo, LineageConfig, Manifest, RankEntry, RetentionPolicy, Snapshot,
};
use crate::storage::StorageBackend;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

/// The index, at the root of the store. The name every reader looks for.
pub const MANIFEST: &str = "manifest.json";

/// Each snapshot's own file, inside its directory.
pub const RANKS_FILE: &str = "ranks.json";

/// Where the records since the last index are, one directory a generation.
pub const JOURNAL_DIR: &str = "journal";

/// 4 was the first version with a journal and checksums. 5 shuffles full
/// tensors too (GPU-596): a Moonclip of format 4 would read such a full as
/// it was stored, planes and all, and a full's raw bytes are not checked
/// again after decompression. So it has to refuse the store, which it does
/// for any format above its own.
pub const FORMAT_VERSION: u32 = 5;

/// What starts a file's checksum line.
const SEAL: &[u8] = b"\nxxh3:";

/// Where `id`'s ranks are kept once it is finalised.
pub fn ranks_path(id: Uuid) -> String {
    format!("snapshots/{id}/{RANKS_FILE}")
}

fn journal_dir(generation: u64) -> String {
    format!("{JOURNAL_DIR}/{generation:016x}/")
}

fn record_path(generation: u64, seq: u64) -> String {
    format!("{JOURNAL_DIR}/{generation:016x}/{seq:016x}.json")
}

/// What this process last wrote or read of a store's manifest. Not part of
/// the format: the base the next journal record is a difference from.
#[derive(Debug, Clone, Default)]
pub struct OnDisk {
    /// The index's format: a record extends only a version 4 index, which an
    /// older Moonclip fails to parse instead of reading without its journal.
    format: u32,
    generation: u64,
    /// Records in this generation's journal, which is also the next `seq`.
    records: u64,
    /// The snapshots as storage has them, in order, with their pins.
    heads: Vec<(Uuid, bool)>,
    /// World size, retention and lineage as storage has them: a change in any
    /// is written in a new index, since a record does not carry them.
    settings: String,
}

#[derive(Serialize)]
struct IndexOut<'a> {
    format_version: u32,
    generation: u64,
    world_size: u32,
    snapshots: Vec<HeadOut<'a>>,
    retention: &'a RetentionPolicy,
    lineage: &'a LineageConfig,
}

/// A snapshot as the index holds it. The fields are `Snapshot`'s, in its
/// order, so an index entry with `ranks` inline is exactly an old one.
#[derive(Serialize)]
struct HeadOut<'a> {
    id: &'a Uuid,
    step: u64,
    created_at: &'a DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ranks: Option<&'a HashMap<u32, RankEntry>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ranks_in: Option<String>,
    base_snapshot_id: &'a Option<Uuid>,
    metadata: &'a HashMap<String, String>,
    compression: &'a CompressionAlgo,
    finalized: bool,
    pinned: bool,
}

#[derive(Serialize, Deserialize)]
struct IndexIn {
    #[serde(default)]
    format_version: u32,
    #[serde(default)]
    generation: u64,
    world_size: u32,
    snapshots: Vec<HeadIn>,
    retention: RetentionPolicy,
    lineage: LineageConfig,
}

#[derive(Serialize, Deserialize)]
struct HeadIn {
    id: Uuid,
    step: u64,
    created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ranks: Option<HashMap<u32, RankEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ranks_in: Option<String>,
    base_snapshot_id: Option<Uuid>,
    metadata: HashMap<String, String>,
    compression: CompressionAlgo,
    finalized: bool,
    #[serde(default)]
    pinned: bool,
}

/// One journal record: what changed since the one before it.
#[derive(Serialize)]
struct RecordOut<'a> {
    generation: u64,
    seq: u64,
    remove: Vec<&'a Uuid>,
    /// Each new snapshot with the one it follows in the manifest's order,
    /// `None` for the first: a merge publishes where the deltas it folds were,
    /// not at the end.
    add: Vec<(Option<&'a Uuid>, HeadOut<'a>)>,
    pin: Vec<(&'a Uuid, bool)>,
}

#[derive(Deserialize)]
struct RecordIn {
    generation: u64,
    seq: u64,
    remove: Vec<Uuid>,
    add: Vec<(Option<Uuid>, HeadIn)>,
    pin: Vec<(Uuid, bool)>,
}

/// A snapshot's own file. Names the snapshot it belongs to, so one put in
/// the wrong directory is refused rather than read as another's tensors.
#[derive(Serialize)]
struct RanksOut<'a> {
    snapshot_id: &'a Uuid,
    ranks: &'a HashMap<u32, RankEntry>,
}

#[derive(Deserialize)]
struct RanksIn {
    snapshot_id: Uuid,
    ranks: HashMap<u32, RankEntry>,
}

fn serialization(e: serde_json::Error) -> MoonclipError {
    MoonclipError::Serialization(e.to_string())
}

/// `json` with its checksum line. Compact JSON holds no newline, so the
/// last one in the file is always the seal's.
pub(crate) fn seal(mut json: Vec<u8>) -> Vec<u8> {
    let hash = hash_hex(&json);
    json.extend_from_slice(SEAL);
    json.extend_from_slice(hash.as_bytes());
    json
}

/// The JSON of a stored file, checked against its seal. A file without one
/// is accepted only where `required` is false: a version 3 index or
/// `ranks.json`, written before there were seals.
pub(crate) fn unseal<'a>(data: &'a [u8], what: &str, required: bool) -> Result<&'a [u8]> {
    // Trailing zeros: the local store pads what it writes to a page.
    let end = data.iter().rposition(|&b| b != 0).map(|i| i + 1).unwrap_or(0);
    let data = &data[..end];
    let Some(at) = data.windows(SEAL.len()).rposition(|w| w == SEAL) else {
        if required {
            return Err(MoonclipError::IntegrityError { expected: format!("a checksum line in {what}"), actual: "none".into() });
        }
        return Ok(data);
    };
    let (body, hash) = (&data[..at], &data[at + SEAL.len()..]);
    let actual = hash_hex(body);
    if actual.as_bytes() != hash {
        return Err(MoonclipError::IntegrityError {
            expected: format!("{what} {}", String::from_utf8_lossy(hash)),
            actual,
        });
    }
    Ok(body)
}

/// Whether `snapshot` goes out of line. A finalised one with something to
/// say: an unfinalised multi-rank snapshot has no ranks yet, and its file
/// would be written before the only thing it exists to hold.
fn out_of_line(snapshot: &Snapshot) -> bool {
    snapshot.finalized && !snapshot.ranks.is_empty()
}

fn head_out<'a>(manifest: &'a Manifest, s: &'a Snapshot) -> HeadOut<'a> {
    let written = manifest.ranks_written.contains(&s.id);
    HeadOut {
        id: &s.id,
        step: s.step,
        created_at: &s.created_at,
        ranks: (!written).then_some(&s.ranks),
        ranks_in: written.then(|| ranks_path(s.id)),
        base_snapshot_id: &s.base_snapshot_id,
        metadata: &s.metadata,
        compression: &s.compression,
        finalized: s.finalized,
        pinned: s.pinned,
    }
}

fn settings_of(manifest: &Manifest) -> String {
    serde_json::to_string(&(manifest.world_size, &manifest.retention, &manifest.lineage))
        .unwrap_or_default()
}

fn heads_of(manifest: &Manifest) -> Vec<(Uuid, bool)> {
    manifest.snapshots.iter().map(|s| (s.id, s.pinned)).collect()
}

/// Write `manifest`: the file of every finalised snapshot that has none yet,
/// then what changed - a journal record, or the whole index.
///
/// A snapshot's file is written once in the life of the store - its ranks do
/// not change after finalisation - and which ones exist is remembered in
/// `manifest.ranks_written`, so a save pays for its own snapshot and one
/// record, and for nothing else in the window.
pub fn persist(storage: &dyn StorageBackend, manifest: &mut Manifest) -> Result<()> {
    let unwritten: Vec<Uuid> = manifest
        .snapshots
        .iter()
        .filter(|s| out_of_line(s) && !manifest.ranks_written.contains(&s.id))
        .map(|s| s.id)
        .collect();
    for snapshot in manifest
        .snapshots
        .iter()
        .filter(|s| unwritten.contains(&s.id))
    {
        let body = serde_json::to_vec(&RanksOut {
            snapshot_id: &snapshot.id,
            ranks: &snapshot.ranks,
        })
        .map_err(serialization)?;
        storage.put(&ranks_path(snapshot.id), &seal(body))?;
    }
    manifest.ranks_written.extend(unwritten);
    // What retention and the merger removed is not on disk anymore either, and
    // a set that only grew would be a leak the length of the run.
    let present: HashSet<Uuid> = manifest.snapshots.iter().map(|s| s.id).collect();
    manifest.ranks_written.retain(|id| present.contains(id));

    if append_record(storage, manifest)? {
        return Ok(());
    }
    write_index(storage, manifest, true)
}

/// Write `manifest` as a whole index and nothing else, to a store this
/// process does not otherwise write: what a sync sends to the bucket, which
/// never holds a journal. The snapshots' own files are the caller's to copy.
pub fn persist_index(storage: &dyn StorageBackend, manifest: &mut Manifest) -> Result<()> {
    write_index(storage, manifest, false)
}

/// Fold the journal into the index, if it holds anything: what a store
/// closing cleanly does, so that the next open reads one file rather than
/// replaying up to half the store's size in records (GPU-566).
pub fn compact(storage: &dyn StorageBackend, manifest: &mut Manifest) -> Result<()> {
    if manifest.on_disk.as_ref().is_some_and(|d| d.records > 0) {
        write_index(storage, manifest, true)?;
    }
    Ok(())
}

/// Write the change since the last write as one journal record, if the
/// journal can say it. False when the index has to be written instead.
fn append_record(storage: &dyn StorageBackend, manifest: &mut Manifest) -> Result<bool> {
    let Some(disk) = manifest.on_disk.as_ref() else {
        return Ok(false);
    };
    if manifest.world_size != 1
        || disk.format != FORMAT_VERSION
        || disk.settings != settings_of(manifest)
        || disk.records >= (manifest.snapshots.len() as u64 / 2).max(64)
        || manifest.snapshots.iter().any(|s| !s.finalized)
    {
        return Ok(false);
    }

    let now: HashSet<Uuid> = manifest.snapshots.iter().map(|s| s.id).collect();
    let before: HashMap<Uuid, bool> = disk.heads.iter().copied().collect();
    // What both have must be in the same order: a record adds and removes,
    // it does not move.
    let kept_before = disk.heads.iter().map(|(id, _)| id).filter(|id| now.contains(id));
    let kept_now = manifest.snapshots.iter().map(|s| &s.id).filter(|id| before.contains_key(id));
    if !kept_before.eq(kept_now) {
        return Ok(false);
    }
    let remove: Vec<&Uuid> = disk.heads.iter().map(|(id, _)| id).filter(|id| !now.contains(id)).collect();
    let mut add = Vec::new();
    let mut pin = Vec::new();
    for (i, s) in manifest.snapshots.iter().enumerate() {
        match before.get(&s.id) {
            None => add.push((i.checked_sub(1).map(|p| &manifest.snapshots[p].id), head_out(manifest, s))),
            Some(&pinned) if pinned != s.pinned => pin.push((&s.id, s.pinned)),
            Some(_) => {}
        }
    }
    if remove.is_empty() && add.is_empty() && pin.is_empty() {
        return Ok(true);
    }
    let (generation, seq) = (disk.generation, disk.records);
    let record = RecordOut { generation, seq, remove, add, pin };
    let body = serde_json::to_vec(&record).map_err(serialization)?;
    storage.put(&record_path(generation, seq), &seal(body))?;
    let heads = heads_of(manifest);
    let disk = manifest.on_disk.as_mut().expect("checked above");
    disk.records += 1;
    disk.heads = heads;
    Ok(true)
}

/// Write the whole index as the next generation. With `sweep`, then remove
/// every journal record, all of which it now contains: after the index, so
/// that a crash between the two leaves records the next read ignores.
fn write_index(storage: &dyn StorageBackend, manifest: &mut Manifest, sweep: bool) -> Result<()> {
    // Random, not a count: two stores both counting from 1 would share
    // generations, and a restore into a directory holding another store's
    // journal would replay its records.
    let generation = Uuid::new_v4().as_u64_pair().0;
    let index = IndexOut {
        format_version: FORMAT_VERSION,
        generation,
        world_size: manifest.world_size,
        snapshots: manifest.snapshots.iter().map(|s| head_out(manifest, s)).collect(),
        retention: &manifest.retention,
        lineage: &manifest.lineage,
    };
    let json = serde_json::to_vec(&index).map_err(serialization)?;
    storage.put(MANIFEST, &seal(json))?;
    manifest.format_version = FORMAT_VERSION;
    manifest.on_disk = Some(OnDisk {
        format: FORMAT_VERSION,
        generation,
        records: 0,
        heads: heads_of(manifest),
        settings: settings_of(manifest),
    });
    if sweep {
        // Best effort: a record left behind is of an older generation, which
        // no read counts, and the next index write tries again.
        if let Ok(stale) = storage.list(JOURNAL_DIR) {
            let mut dirs = HashSet::new();
            for key in stale {
                if storage.delete(&key).is_ok() {
                    if let Some((dir, _)) = key.rsplit_once('/') {
                        dirs.insert(dir.to_string());
                    }
                }
            }
            for dir in dirs {
                let _ = storage.remove_dir(&dir);
            }
        }
    }
    Ok(())
}

/// The index and its journal as one consistent view: the index's bytes, the
/// index with its records applied, and how many were.
///
/// Another thread can compact while this reads - the save thread while the
/// sync thread reads the store - writing the next index and then removing
/// the journal this one is replaying. Read then, the old index came back
/// without its records: a view missing every save since the last index,
/// which a sync put up on the remote as its newest point (GPU-567). So the
/// index is read again after the replay, and the whole read again if it
/// changed. If it did not, no removal had begun - one only starts after the
/// next index is written - and the records read are a prefix of its journal.
fn read_consistent(storage: &dyn StorageBackend) -> Result<Option<(Vec<u8>, IndexIn, u64)>> {
    for _ in 0..16 {
        let data = match storage.get(MANIFEST) {
            Ok(data) => data,
            Err(MoonclipError::NotFound(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut index: IndexIn = serde_json::from_slice(unseal(&data, MANIFEST, false)?).map_err(serialization)?;
        let records = replay(storage, index.generation, &mut index.snapshots);
        let unchanged = match storage.get(MANIFEST) {
            Ok(again) => again == data,
            Err(MoonclipError::NotFound(_)) => false,
            Err(e) => return Err(e),
        };
        if unchanged {
            return Ok(Some((data, index, records)));
        }
    }
    Err(MoonclipError::Storage(format!(
        "{MANIFEST} kept changing while it was read: sixteen tries, each overtaken by a rewrite"
    )))
}

/// The index as it stands with its journal applied, ready to put in another
/// store, or `None` when there is none: what a sync sends to the bucket.
/// Built from the entries alone, without reading a snapshot's `ranks.json`,
/// which is a request each on a store a sync walks often (GPU-422). Without
/// a journal, the index as it is.
pub fn current_index(storage: &dyn StorageBackend) -> Result<Option<Vec<u8>>> {
    let (data, mut index, records) = match read_consistent(storage) {
        Ok(Some(read)) => read,
        Ok(None) => return Ok(None),
        // An index this cannot read goes as it is, as every index did before
        // there was a journal: the sync is not where a damaged one is judged.
        Err(MoonclipError::Serialization(_) | MoonclipError::IntegrityError { .. }) => match storage.get(MANIFEST) {
            Ok(data) => return Ok(Some(data[..data.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)].to_vec())),
            Err(MoonclipError::NotFound(_)) => return Ok(None),
            Err(e) => return Err(e),
        },
        Err(e) => return Err(e),
    };
    if records == 0 {
        return Ok(Some(data[..data.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)].to_vec()));
    }
    // A generation the bucket has no journal for, so a reader there never
    // replays this disk's records over it.
    index.generation = Uuid::new_v4().as_u64_pair().0;
    Ok(Some(seal(serde_json::to_vec(&index).map_err(serialization)?)))
}

/// Read the manifest in storage, or `None` when there is none.
///
/// `previous` is the manifest this process already holds, if any. A snapshot
/// in both is taken from it instead of from its file: its ranks cannot have
/// changed, and a multi-rank save re-reads the manifest at every step, which
/// would otherwise read every file in the window each time.
///
/// A snapshot whose file is missing or unreadable is left out, with a line
/// saying so, and so is any delta taken against it: an index naming data
/// nobody can read is the restore-from-a-partial-sync case, and resuming from
/// what is whole is the difference between losing some progress and losing
/// the run. An index that does not parse, or does not match its checksum, is
/// an error, as one that did not parse always was.
pub fn load(
    storage: &dyn StorageBackend,
    previous: Option<&mut Manifest>,
) -> Result<Option<Manifest>> {
    Ok(load_inner(storage, previous)?.map(|(manifest, _)| manifest))
}

/// [`load`], and whether the newest finalised snapshot the manifest names was
/// one of those left out. A reader on another thread than the writer - the
/// sync - asks: files a merge or a rewind removed while it read make the
/// newest look unreadable, and a view without it names an older point
/// (GPU-567).
pub fn load_view(storage: &dyn StorageBackend) -> Result<Option<(Manifest, bool)>> {
    load_inner(storage, None)
}

fn load_inner(
    storage: &dyn StorageBackend,
    previous: Option<&mut Manifest>,
) -> Result<Option<(Manifest, bool)>> {
    let Some((_, index, records)) = read_consistent(storage)? else {
        return Ok(None);
    };
    if index.format_version > FORMAT_VERSION {
        return Err(MoonclipError::Config(format!(
            "{MANIFEST} is format {}, written by a newer Moonclip than this one, which reads up to {FORMAT_VERSION}",
            index.format_version
        )));
    }
    let heads = index.snapshots;
    let newest = heads.iter().rev().find(|h| h.finalized).map(|h| h.id);

    let mut held: HashMap<Uuid, HashMap<u32, RankEntry>> = HashMap::new();
    if let Some(previous) = previous {
        for snapshot in previous.snapshots.iter_mut() {
            if previous.ranks_written.contains(&snapshot.id) {
                held.insert(snapshot.id, std::mem::take(&mut snapshot.ranks));
            }
        }
    }

    let mut ranks_written = HashSet::new();
    let mut snapshots = Vec::with_capacity(heads.len());
    let mut unreadable: HashSet<Uuid> = HashSet::new();
    for head in heads {
        let ranks = match (head.ranks, head.ranks_in) {
            (Some(inline), _) => inline,
            (None, Some(path)) => {
                let ranks = match held.remove(&head.id) {
                    Some(ranks) => Some(ranks),
                    None => read_ranks(storage, &path, head.id),
                };
                match ranks {
                    Some(ranks) => {
                        ranks_written.insert(head.id);
                        ranks
                    }
                    None => {
                        unreadable.insert(head.id);
                        continue;
                    }
                }
            }
            (None, None) => HashMap::new(),
        };
        snapshots.push(Snapshot {
            id: head.id,
            step: head.step,
            created_at: head.created_at,
            ranks,
            base_snapshot_id: head.base_snapshot_id,
            metadata: head.metadata,
            compression: head.compression,
            finalized: head.finalized,
            pinned: head.pinned,
        });
    }
    if !unreadable.is_empty() {
        // Bases are fulls, never deltas, so one pass finds every delta whose
        // base went.
        let before = snapshots.len();
        snapshots.retain(|s| s.base_snapshot_id.is_none_or(|base| !unreadable.contains(&base)));
        // At debug only (GPU-309). A store pulled from a bucket lists the
        // snapshots the last sync carried the manifest of but not yet the
        // files of, and a resume that leaves them out and goes on from what is
        // whole is the ordinary case: said on every such resume, "98
        // snapshot(s) ... have no readable ranks.json" read as damage.
        if crate::remote_sync::verbose_logging() {
            eprintln!(
            "[Moonclip] {} snapshot(s) in the manifest have no readable {RANKS_FILE}, \
             and {} delta(s) were taken against them; left out, resuming from what is whole.",
                unreadable.len(),
                before - snapshots.len()
            );
        }
    }

    let mut manifest = Manifest {
        format_version: index.format_version.max(FORMAT_VERSION),
        world_size: index.world_size,
        snapshots,
        retention: index.retention,
        lineage: index.lineage,
        ranks_written,
        on_disk: None,
    };
    // The heads as storage has them - those left out above included, so the
    // next record says they went - and the settings as the index has them.
    let mut disk = OnDisk {
        format: index.format_version,
        generation: index.generation,
        records,
        heads: heads_of(&manifest),
        settings: settings_of(&manifest),
    };
    disk.heads.extend(unreadable.iter().map(|id| (*id, false)));
    manifest.on_disk = Some(disk);
    let newest_left_out = newest.is_some_and(|id| !manifest.snapshots.iter().any(|s| s.id == id));
    Ok(Some((manifest, newest_left_out)))
}

/// Apply `generation`'s journal to the index's `heads`, in sequence, and
/// return how many records it applied. The first record that is missing,
/// damaged, of another generation or out of sequence ends it, with a line:
/// nothing after it is trusted.
fn replay(storage: &dyn StorageBackend, generation: u64, heads: &mut Vec<HeadIn>) -> u64 {
    let Ok(mut keys) = storage.list(&journal_dir(generation)) else {
        return 0;
    };
    keys.sort();
    let mut applied = 0u64;
    for key in keys {
        let expected = record_path(generation, applied);
        let record = (key == expected)
            .then(|| storage.get(&key).ok())
            .flatten()
            .and_then(|data| {
                let body = unseal(&data, &key, true).ok()?;
                serde_json::from_slice::<RecordIn>(body).ok()
            })
            .filter(|r| r.generation == generation && r.seq == applied);
        if !record.is_some_and(|r| apply(heads, r)) {
            eprintln!(
                "[Moonclip] Journal record {key} is not the next one or does not read; \
                 the manifest is taken as it was before it"
            );
            break;
        }
        applied += 1;
    }
    applied
}

/// One record applied to `heads`, whole or not at all: false, and `heads`
/// untouched, if it names a snapshot that is not there. A record that does
/// not fit the index it follows is not trusted.
fn apply(heads: &mut Vec<HeadIn>, record: RecordIn) -> bool {
    let gone: HashSet<Uuid> = record.remove.into_iter().collect();
    let mut present: HashSet<Uuid> = heads.iter().map(|h| h.id).filter(|id| !gone.contains(id)).collect();
    for (after, head) in &record.add {
        if after.is_some_and(|a| !present.contains(&a)) {
            return false;
        }
        present.insert(head.id);
    }
    if record.pin.iter().any(|(id, _)| !present.contains(id)) {
        return false;
    }
    heads.retain(|h| !gone.contains(&h.id));
    for (after, head) in record.add {
        let at = after.map_or(0, |a| heads.iter().position(|h| h.id == a).map_or(heads.len(), |p| p + 1));
        heads.insert(at, head);
    }
    for (id, pinned) in record.pin {
        if let Some(h) = heads.iter_mut().find(|h| h.id == id) {
            h.pinned = pinned;
        }
    }
    true
}

fn read_ranks(
    storage: &dyn StorageBackend,
    path: &str,
    id: Uuid,
) -> Option<HashMap<u32, RankEntry>> {
    let data = storage.get(path).ok()?;
    let read: RanksIn = serde_json::from_slice(unseal(&data, path, false).ok()?).ok()?;
    (read.snapshot_id == id).then_some(read.ranks)
}
