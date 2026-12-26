use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::cast::DTypePolicy;
use crate::error::{Result, MoonclipError};
use crate::inflight::InFlight;
use crate::manifest::*;
use crate::merger::{DeltaMerger, MergerConfig};
use crate::pack;
use crate::remote_sync::{PendingDeletes, RemoteSyncConfig, RemoteSyncer};
use crate::storage::StorageBackend;
use crate::tensor::{self, BaseCache, TensorData};


mod recovery;
mod saver;

use recovery::{files_of, load_manifest, recover_or_reclaim_orphans, snapshot_is_reachable};
use saver::{AsyncSaver, SaveJob};

/// Where pins live besides the manifest (GPU-154, and GPU-149 for why).
///
/// The manifest is held in memory by every process that has the store open and
/// written whole at each save, so a pin written by one process is erased by the
/// next save of another. Found by a fork that pinned its parent's step while
/// the parent kept training: at the end the parent's store had no pins at all.
/// This file is re-read before every retention pass, so every process honours
/// what any of them pinned.
const PINS_FILE: &str = "pins.json";

/// The raw bytes [`Coordinator::compact`] reads back at once.
const COMPACT_READ_BYTES: u64 = 512 << 20;

#[cfg(test)]
mod tests;

/// Configuration for the coordinator.
pub struct CoordinatorConfig {
    pub world_size: u32,
    pub rank: u32,
    pub compression: CompressionAlgo,
    pub retention: RetentionPolicy,
    pub lineage: LineageConfig,
    /// A tensor is stored as a XOR delta only when the delta compresses to
    /// less than this fraction of the compressed full tensor. See
    /// [`crate::delta::pays_off`].
    pub delta_max_ratio: f64,
    pub merger: Option<MergerConfig>,
    /// Keep for good the state of every this many steps (GPU-646): the first
    /// save at or past each multiple is written as a full and pinned, so
    /// neither retention nor [`Coordinator::compact`] takes it. For the points
    /// of a run somebody means to branch from, which a window drops as it moves.
    pub keep_every: Option<u64>,
    pub remote_storage: Option<Arc<dyn StorageBackend>>,
    pub remote_sync: Option<RemoteSyncConfig>,
    /// Target dtype for saving float tensors, chosen per tensor name.
    /// An empty policy keeps every tensor as it arrives.
    pub save_dtype: DTypePolicy,
    /// Run single-rank saves on a background thread (bound-1 queue).
    /// `save()` returns as soon as the tensor data is handed off; any
    /// error surfaces on the next save/load/flush call. Loads, listing
    /// and multi-rank operations always wait for pending saves first.
    pub async_save: bool,
    /// Keep the last full snapshot's raw bytes in memory, so the next delta
    /// does not read and decompress a base this process just wrote.
    ///
    /// That read-and-decompress was 36% of the write path's CPU, and it
    /// decompressed bytes this process had written moments earlier. With them
    /// retained it drops to nothing, and the delta path ends up costing
    /// slightly *less* than a full save while still writing half the bytes.
    ///
    /// The bytes are not copied to get here — they are the ones handed in for
    /// the full save, moved rather than dropped. Measured peak RSS cost is
    /// **+1.00x the saved state**, exactly one retained copy: for a 1B model
    /// checkpointed with its Adam state, about +11 GiB.
    ///
    /// **That is the reason to turn it off**, on a box whose memory is the
    /// binding constraint. Set it false to trade the CPU back.
    ///
    /// Applied per tensor: a tensor `save_dtype` casts is not retained,
    /// because a later delta is computed against the post-cast bytes on disk
    /// and those are not what arrives here. The rest of the snapshot still is.
    ///
    /// Nothing is kept when the retention policy rules every delta out (see
    /// [`RetentionPolicy::allows_deltas`]), and the base of the last full is
    /// dropped as soon as a new full begins, not when it ends (GPU-443).
    pub keep_base_in_memory: bool,
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        CoordinatorConfig {
            world_size: 1,
            rank: 0,
            compression: CompressionAlgo::Zstd { level: 3 },
            retention: RetentionPolicy::default(),
            lineage: LineageConfig::default(),
            delta_max_ratio: 0.95,
            merger: None,
            keep_every: None,
            remote_storage: None,
            remote_sync: None,
            save_dtype: DTypePolicy::none(),
            async_save: true,
            keep_base_in_memory: true,
        }
    }
}

/// The snapshot-level facts a pack needs to describe itself.
///
/// Passed down rather than read back from the manifest: at the moment the pack
/// is written the manifest does not know about this snapshot yet, which is
/// precisely the window the embedded descriptor closes.
struct SnapshotContext {
    step: u64,
    created_at: DateTime<Utc>,
    metadata: HashMap<String, String>,
}

/// Raw bytes of tensors compressed together before their blobs are written
/// and freed (GPU-443).
///
/// It bounds what a save holds beyond the shadow copy: a batch's compressed
/// blobs, and the working buffers of the tensors in flight - on the delta
/// path a tensor's XOR, its shuffled planes and its compressed form, several
/// times the tensor. Measured on 576 MB of float32 state in 16 MB tensors on
/// 16 cores, the peak over the state went from 1.5x to 1.1x for a full save
/// and from 2.8x to 2.2x for a delta with its base kept, between 256 MiB and
/// 64 MiB, with no difference in save time that stood out of the run-to-run
/// spread (8 to 18 s for eight saves of the same build): parallelism comes
/// from inside each tensor as well, compressed in 4 MiB frames (see
/// `crate::compression`). A tensor larger than the budget is a batch by
/// itself. A load reads and decompresses in batches of the same size.
pub(crate) const SAVE_BATCH_BYTES: usize = 64 << 20;

/// Compressed bytes up to which a load reads a pack whole rather than tensor
/// by tensor (GPU-443). Below it the single read is cheaper than many small
/// ones and the copy it holds is small; above it the copy is what matters,
/// since it sits beside the whole decompressed snapshot until the load ends.
const WHOLE_PACK_READ_LIMIT: u64 = 64 << 20;

/// The pinned snapshots as ``pins.json`` has them, or ``None`` for a
/// store that predates the file - whose pins are only the manifest's
/// flags.
///
/// The file names snapshots by id and is sealed like the manifest
/// (GPU-602). Until 0.4.11 it named steps, unsealed: a step pinned two
/// snapshots once a rewind rewrote it, and a damaged file read as
/// whatever it parsed to. A file of steps is still read, each step as the
/// newest snapshot there, which is the one that pin was made for, and is
/// written back as ids at the next pin; without that, a fork made before
/// would lose the step it starts from to the parent's retention.
pub(crate) fn read_pins(storage: &dyn StorageBackend, manifest: &Manifest) -> Result<Option<Vec<Uuid>>> {
    let bytes = match storage.get(PINS_FILE) {
        Ok(bytes) => bytes,
        Err(MoonclipError::NotFound(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let serialization = |e: serde_json::Error| MoonclipError::Serialization(format!("{PINS_FILE}: {e}"));
    match crate::manifest_io::unseal(&bytes, PINS_FILE, true) {
        Ok(body) => serde_json::from_slice::<Vec<Uuid>>(body).map(Some).map_err(serialization),
        Err(MoonclipError::IntegrityError { actual, .. }) if actual == "none" => {
            // No seal at all: the file of steps. Local storage pads what it
            // writes to a page with zeros; the JSON is what comes before.
            let end = bytes.iter().rposition(|&b| b != 0).map(|i| i + 1).unwrap_or(0);
            let steps: Vec<u64> = serde_json::from_slice(&bytes[..end]).map_err(serialization)?;
            Ok(Some(
                steps
                    .into_iter()
                    .filter_map(|step| {
                        manifest.snapshots.iter().rev().find(|s| s.step == step && s.finalized).map(|s| s.id)
                    })
                    .collect(),
            ))
        }
        Err(e) => Err(e),
    }
}

/// Bring the manifest's pin flags in line with ``pins.json``.
///
/// Before every retention pass, because the file can have changed under
/// this process: a fork pins its parent's step from its own process while
/// the parent keeps training, and the parent's manifest never hears of it.
/// The merger asks too, before it folds and again before it publishes
/// (GPU-603): a pin made from another process while it wrote was
/// folded away.
/// When the file exists it decides - an unpin from elsewhere counts as
/// much as a pin - and when it does not, the manifest's flags stand.
pub(crate) fn sync_pins(storage: &dyn StorageBackend, manifest: &mut Manifest) -> Result<()> {
    let Some(ids) = read_pins(storage, manifest)? else {
        return Ok(());
    };
    for snapshot in manifest.snapshots.iter_mut().filter(|s| s.finalized) {
        snapshot.pinned = ids.contains(&snapshot.id);
    }
    Ok(())
}

/// Split `unique` (indices into `tensors`) into consecutive batches of at most
/// `budget` raw bytes each, in order, never empty. Consecutive and in order
/// because the blobs land in the pack in the order the tensors come.
fn save_batches(tensors: &[TensorData], unique: &[usize], budget: usize) -> Vec<Vec<usize>> {
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut bytes = 0usize;
    for &i in unique {
        let len = tensors[i].data.len();
        if !current.is_empty() && bytes + len > budget {
            batches.push(std::mem::take(&mut current));
            bytes = 0;
        }
        current.push(i);
        bytes += len;
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// Whether a tensor's incoming bytes can serve as the in-memory base for a
/// later delta.
///
/// Decided per tensor, because `save_dtype` is. What a later delta is
/// computed against is the bytes on disk; for a tensor that was cast,
/// those are not the bytes that arrived here, and retaining them would
/// XOR the next delta against the wrong base. So the test is
/// `original_dtype.is_none()`, which is set by
/// [`tensor::process_tensor`] exactly when the stored bytes and the
/// incoming bytes are the same bytes.
///
/// The damage is not silent corruption, and it is worth being accurate
/// about which it is. A wrong base is caught three times over: a cast
/// that changes the width fails the length check in
/// [`crate::delta::compute_delta`], a cast that keeps it produces a
/// high-entropy XOR that [`crate::delta::pays_off`] rejects, and
/// anything that survives both fails the hash the load path verifies
/// after applying the delta. What it costs is the optimization it was
/// meant to provide — a full save where a delta belonged — or, in the
/// worst case, a checkpoint that refuses to load at resume. Two of those
/// three guards are heuristics about size, which is not what a
/// correctness argument should rest on; this is.
///
/// Under the old all-or-nothing rule a single cast turned the whole
/// optimization off. Per tensor, the ordinary configuration — moments to
/// bf16, weights untouched — keeps the weights in memory, which is the
/// third of the state where the delta actually pays.
///
/// A partial map needs no special handling downstream: `BaseCache` looks
/// each tensor up by name and falls back to storage on a miss, so a
/// tensor left out here simply takes the path it took before.
fn retainable(entry: &TensorEntry) -> bool {
    entry.storage == TensorStorage::Full && entry.original_dtype.is_none()
}

/// Rebuild a snapshot from the descriptions its own packs carry.
///
/// Every rank's pack describes the snapshot as well as its own contribution,
/// so a snapshot can be reassembled without a surviving rank 0 and without any
/// separate file. Returns None when the packs do not agree, are not of this
/// format, or do not add up to a complete snapshot — all of which mean there
/// is nothing safe to readmit.
/// The last full snapshot's raw tensor bytes, kept for the next delta.
struct RetainedBase {
    /// Which snapshot these bytes are. A base cache is only usable for the
    /// snapshot it was taken from; anything else and the delta would be
    /// computed against the wrong thing.
    snap_id: Uuid,
    tensors: Arc<HashMap<String, Vec<u8>>>,
}

/// Shared state + save/load logic. Owned via Arc by the Coordinator and
/// (when async saving is enabled) by the background save thread.
/// Read the manifest off a store, or start a fresh one shaped by the config.
///
/// Shared by construction and by [`Core::restore_from_remote`], which needs
/// exactly the same reading after it has pulled the file down: a restore that
/// left the in-memory manifest as it found it would put the snapshots on disk
/// and leave the manager still believing there are none.
pub(crate) struct Core {
    pub(crate) storage: Arc<dyn StorageBackend>,
    pub(crate) manifest: Arc<Mutex<Manifest>>,
    config: CoordinatorConfig,
    merger: Option<DeltaMerger>,
    syncer: Option<RemoteSyncer>,
    /// Snapshots being read right now, and the ones a merge has claimed.
    /// See [`crate::inflight`]: it is what keeps a merge from deleting the
    /// base a save is diffing against.
    in_flight: Arc<InFlight>,
    /// Files retention and the merger have deleted locally, waiting for the
    /// syncer to take them off the remote too.
    pending_deletes: Arc<PendingDeletes>,
    /// See [`CoordinatorConfig::keep_base_in_memory`].
    retained_base: Mutex<Option<RetainedBase>>,
    /// How often to save between checkpoints, with
    /// [`RetentionPolicy::window_steps`] set (GPU-517). See [`crate::cadence`].
    cadence: Option<crate::cadence::Cadence>,
    /// Whether the `save_dtype` patterns have already been checked against a
    /// real set of tensor names. Once per process: the answer cannot change
    /// between steps, and a run checkpointing every hundred steps would
    /// otherwise print the same complaint for a week.
    dtype_patterns_checked: AtomicBool,
    /// Set when [`Core::lock_manifest`] found the lock poisoned, meaning a
    /// panic unwound out of a critical section and the in-memory manifest may
    /// be half-updated. Cleared by the next successful re-read from storage.
    /// See [`Core::heal_manifest`].
    manifest_stale: AtomicBool,
}

/// The main checkpoint coordinator.
///
/// In single-rank mode (world_size=1), this handles everything.
/// In multi-rank mode, each rank has its own Coordinator instance
/// with the same storage backend and manifest. Rank 0 is responsible
/// for creating/finalizing snapshots.
pub struct Coordinator {
    // Declared before `core` so pending saves drain before teardown.
    saver: Option<AsyncSaver>,
    pub(crate) core: Arc<Core>,
}

/// A manager closing cleanly folds its journal into the index, so the next
/// open reads one file instead of replaying records (GPU-566): measured at
/// 4000 snapshots, 771 ms with the index alone against 1135 ms with half the
/// store in records. Not after a panic under the lock, whose copy of the
/// manifest is not to be written; the journal on disk is right either way.
impl Drop for Coordinator {
    fn drop(&mut self) {
        self.wait_idle();
        if self.core.manifest_stale.load(Ordering::Relaxed) {
            return;
        }
        if let Ok(mut manifest) = self.core.manifest.lock() {
            if let Err(e) = crate::manifest_io::compact(self.core.storage.as_ref(), &mut manifest) {
                eprintln!("[Moonclip] Could not fold the journal into the index at close: {e}");
            }
        }
    }
}

impl Coordinator {
    pub fn new(storage: Arc<dyn StorageBackend>, config: CoordinatorConfig) -> Result<Self> {
        if config.retention.max_full_snapshots == 0 {
            // Refused rather than obeyed: retention would evict every full
            // snapshot the moment it was written, and a run finds nothing to
            // resume from. Zero reads as "no limit" elsewhere, which is what
            // whoever passes it most likely meant (GPU-462).
            return Err(MoonclipError::Config(
                "max_full_snapshots is 0, which keeps no checkpoint at all;                  keep at least 1, or a large number for no limit in practice"
                    .into(),
            ));
        }
        if config.keep_every.is_some_and(|n| n == 0 || config.world_size != 1) {
            return Err(MoonclipError::Config(
                "keep_every needs a single-rank store and at least one step".into(),
            ));
        }
        let mut config = config;
        if let Some(window) = config.retention.window_steps {
            // The writer's time is measured on the single-rank save path; a
            // multi-rank store would choose its cadence from nothing.
            if config.world_size != 1 || window == 0 {
                return Err(MoonclipError::Config(
                    "window_steps needs a single-rank store and a window of at least one step"
                        .into(),
                ));
            }
            // The upload goes at each checkpoint (see `Core::save_sync_in_pool`),
            // not every so many saves: their number per window is the cadence's
            // to change.
            if let Some(sync) = config.remote_sync.as_mut() {
                sync.sync_every_n_saves = 0;
            }
        }
        let manifest = load_manifest(storage.as_ref(), &config)?;

        // Rank 0 only, for the same reason only rank 0 finalises: every rank
        // shares one storage root, and ranks 1..N write into directories rank 0
        // created.
        let mut manifest = manifest;
        // A snapshot some rank never finished - the process died between its
        // ranks - is nobody's to finish now: at startup nothing is being
        // saved. Left in the manifest it stayed "in progress" for good, and
        // every merge on its base stood down for it, for the rest of the
        // run and every run after (GPU-479). Out of the manifest, its files
        // are an orphan like any other, which the recovery below takes back
        // if they turn out whole, and removes if not.
        let abandoned = config.rank == 0 && {
            let before = manifest.snapshots.len();
            manifest.snapshots.retain(|s| s.finalized);
            manifest.snapshots.len() != before
        };
        let recovered = config.rank == 0 && recover_or_reclaim_orphans(storage.as_ref(), &mut manifest);
        if abandoned || recovered {
            // Persist immediately: a recovered checkpoint that only exists in
            // this process's memory would be lost again to the next crash, and
            // would be re-recovered on every startup until one happened not to.
            if let Err(e) = crate::manifest_io::persist(storage.as_ref(), &mut manifest) {
                eprintln!("[Moonclip] Could not persist recovered snapshots: {e}");
            }
        }

        let manifest = Arc::new(Mutex::new(manifest));

        let in_flight = Arc::new(InFlight::default());
        // Only the syncer drains this, so with no remote there is nothing to
        // drain it and nothing on a remote to delete — collecting keys would
        // be a leak that grows for the length of the run.
        let has_remote = config.remote_storage.is_some() && config.remote_sync.is_some();
        let pending_deletes = Arc::new(if has_remote {
            PendingDeletes::default()
        } else {
            PendingDeletes::disabled()
        });

        // Spawn merger if configured
        let merger = config.merger.clone().map(|mc| {
            DeltaMerger::new(
                mc,
                Arc::clone(&storage),
                Arc::clone(&manifest),
                config.compression.clone(),
                Arc::clone(&in_flight),
                Arc::clone(&pending_deletes),
            )
        });

        // Spawn remote syncer if configured
        let syncer = match (&config.remote_storage, &config.remote_sync) {
            (Some(remote), Some(sync_config)) => Some(RemoteSyncer::new(
                Arc::clone(&storage),
                Arc::clone(remote),
                sync_config.clone(),
                Arc::clone(&pending_deletes),
            )),
            _ => None,
        };

        let use_async = config.async_save && config.world_size == 1;
        // With a window the count of fulls is no cap but the most a window
        // may hold, in fulls' worth of bytes (GPU-517).
        let fulls = config.retention.max_full_snapshots as u64;
        let cadence = config.retention.window_steps.map(|w| crate::cadence::Cadence::new(w, fulls));

        let core = Arc::new(Core {
            storage,
            manifest,
            config,
            merger,
            syncer,
            in_flight,
            pending_deletes,
            retained_base: Mutex::new(None),
            cadence,
            dtype_patterns_checked: AtomicBool::new(false),
            manifest_stale: AtomicBool::new(false),
        });

        let saver = if use_async {
            Some(AsyncSaver::new(Arc::clone(&core)))
        } else {
            None
        };

        Ok(Coordinator { saver, core })
    }

    /// Save a checkpoint for this rank.
    ///
    /// For single-rank (world_size=1): creates snapshot, saves tensors, finalizes.
    /// With async_save (default), the heavy work (hashing, delta detection,
    /// compression, disk write) runs on a background thread and this call
    /// returns as soon as the previous save has drained.
    ///
    /// For multi-rank: rank 0 must call create_snapshot first, then all ranks
    /// call save_rank, then rank 0 calls finalize.
    ///
    /// `tensors` is a list of TensorData (name + bytes + shape + dtype).
    pub fn save(
        &self,
        step: u64,
        tensors: Vec<TensorData>,
        metadata: HashMap<String, String>,
    ) -> Result<Uuid> {
        self.save_as(step, tensors, metadata, false)
    }

    /// [`save`](Self::save), written as a full whatever the cadence and the
    /// retention say when `full` is set (GPU-597). For a run's last save: it
    /// is the one a resume or a fork starts from, and as a delta it would
    /// need its base downloaded too. The state is in memory either way, and a
    /// full writes faster than a delta, which has its base to read and XOR.
    pub fn save_as(
        &self,
        step: u64,
        tensors: Vec<TensorData>,
        metadata: HashMap<String, String>,
        full: bool,
    ) -> Result<Uuid> {
        if self.core.config.world_size != 1 {
            return Err(MoonclipError::Config(
                "Multi-rank save requires explicit create_snapshot/save_rank/finalize flow. \
                 Use save_rank() instead."
                    .into(),
            ));
        }

        let snap_id = Uuid::new_v4();
        if let Some(ref saver) = self.saver {
            saver.submit(SaveJob {
                snap_id,
                step,
                tensors,
                metadata,
                full,
            })?;
        } else {
            self.core.save_sync(snap_id, step, tensors, metadata, full)?;
        }
        Ok(snap_id)
    }

    /// How long the last save spent waiting for the previous one to drain.
    ///
    /// One save is allowed in flight, so a writer that has not finished stops
    /// the next `save` before any of its work begins. From outside Moonclip
    /// that wait is indistinguishable from a slow shadow copy — the caller
    /// sees one call that took longer — and the two have nothing in common:
    /// the copy is memory bandwidth and scales with the model, this is
    /// backpressure and scales with the cadence and the storage. A caller that
    /// reports its own phase timings needs them apart to name the right one.
    ///
    /// Read it on the thread that just called `save`, where it describes that
    /// save. It is one value, overwritten by each submission, and Moonclip
    /// takes one save at a time from one thread; nothing here makes it a
    /// meaningful answer to a thread that did not ask.
    ///
    /// Zero when there is nothing to wait for: with `async_save` off the write
    /// happens on the calling thread, and that is the write, not a queue.
    /// The newest step the remote holds a whole checkpoint of, as this
    /// process last put it up; `None` with no remote, or before the first
    /// sync (GPU-418). See [`RemoteSyncer::remote_step`].
    pub fn remote_step(&self) -> Option<u64> {
        self.core.syncer.as_ref().and_then(|syncer| syncer.remote_step())
    }

    /// Every step the remote holds a whole checkpoint of, as this process
    /// last put them up; `None` with no remote, or before the first sync
    /// (GPU-422). See [`RemoteSyncer::remote_steps`].
    pub fn remote_steps(&self) -> Option<Vec<u64>> {
        self.core.syncer.as_ref().and_then(|syncer| syncer.remote_steps())
    }

    /// Whether to save `step`, with [`RetentionPolicy::window_steps`] set
    /// (GPU-517): ask for every step, checkpoints included, and save the ones
    /// it says yes to. Always yes without a window, where the caller decides.
    /// See [`crate::cadence`].
    pub fn wants(&self, step: u64) -> bool {
        match self.core.cadence {
            Some(ref cadence) => {
                let upload = self.core.syncer.as_ref().and_then(|s| s.upload_time());
                // The cadence is told of the step whatever comes of it.
                let wanted = cadence.wants(step, upload);
                wanted || self.core.config.keep_every.is_some_and(|n| step > 0 && step.is_multiple_of(n))
            }
            None => true,
        }
    }

    /// The caller spent `took` copying the state it is about to hand to
    /// [`save`](Self::save); counted by the cadence with the write (GPU-517).
    /// Nothing without a window.
    pub fn spent_copying(&self, took: Duration) {
        if let Some(ref cadence) = self.core.cadence {
            cadence.copied(took);
        }
    }

    /// Steps between two saves inside a window as the cadence stands, or
    /// `None` without a window (GPU-517).
    pub fn cadence(&self) -> Option<u64> {
        self.core.cadence.as_ref().map(|c| c.every())
    }

    pub fn last_queue_wait(&self) -> Duration {
        match self.saver {
            Some(ref saver) => Duration::from_nanos(saver.last_wait.load(Ordering::Relaxed)),
            None => Duration::ZERO,
        }
    }

    /// Block until any in-flight background save completes and surface
    /// its error, if any — and report a background thread that has died.
    ///
    /// The saver's error is taken once and consumed; a dead merger or syncer
    /// is reported **every time**, because it is not an event that happened
    /// but a state that will not improve. Nothing restarts those threads, so a
    /// one-shot report would be one message a caller could miss on its way to
    /// discovering, at resume time, that half a run's deltas were never folded
    /// or never left the machine.
    ///
    /// The saved data is still on local disk in both cases, and still
    /// readable. What has stopped is the consolidating and the uploading.
    pub fn flush(&self) -> Result<()> {
        if let Some(ref s) = self.saver {
            s.flush()?;
        }
        self.core.check_background_threads()
    }

    /// Wait for the previous background save to drain. Call it before taking
    /// the copy of the tensors that the next [`save`](Self::save) will be
    /// handed, and only one copy of the state is ever in flight.
    ///
    /// `save` waits on its own, but by then its argument already exists: a
    /// caller that copies its live state and then calls `save` while a save
    /// is still being written holds two copies of the state besides its own,
    /// which on a 1B-parameter run with its Adam state was the difference
    /// between fitting in memory and being killed (GPU-443). The Python
    /// binding calls this before its shadow copy. The time spent here is
    /// reported by [`last_queue_wait`](Self::last_queue_wait) with the next
    /// save's, since it is the same backpressure. Never blocks with
    /// `async_save` off: there is nothing in flight.
    pub fn wait_for_previous_save(&self) {
        if let Some(ref s) = self.saver {
            s.wait_for_slot();
        }
    }

    fn wait_idle(&self) {
        if let Some(ref s) = self.saver {
            s.wait_idle();
        }
    }

    /// Create a new snapshot entry (rank 0 only in multi-rank).
    /// Returns the snapshot ID that all ranks should use.
    pub fn create_snapshot(&self, step: u64, metadata: HashMap<String, String>) -> Result<Uuid> {
        self.flush()?;
        self.core.create_snapshot(step, metadata)
    }

    /// Save this rank's tensors into an existing snapshot.
    /// Called by each rank independently.
    pub fn save_rank(&self, snap_id: Uuid, tensors: Vec<TensorData>) -> Result<()> {
        self.flush()?;
        self.core.save_rank(snap_id, tensors)
    }

    /// Finalize a snapshot (rank 0 only in multi-rank).
    /// Marks it as complete and triggers retention/merging.
    pub fn finalize_snapshot(&self, snap_id: Uuid) -> Result<()> {
        self.flush()?;
        self.core.finalize_snapshot(snap_id)
    }

    /// Load a snapshot for this rank. Returns tensor name → raw bytes.
    pub fn load(&self, snap_id: Uuid) -> Result<HashMap<String, Vec<u8>>> {
        self.flush()?;
        self.core.load(snap_id)
    }

    /// Load the latest finalized snapshot.
    pub fn load_latest(&self) -> Result<(Uuid, HashMap<String, Vec<u8>>)> {
        self.flush()?;
        self.core.load_latest()
    }

    /// What a snapshot holds, without reading a byte of it.
    ///
    /// Name, shape, dtype and how each tensor is stored, for this rank, read
    /// off the manifest already in memory. No storage access at all — see
    /// [`Core::describe`] for why that is worth its own call.
    pub fn describe(&self, snap_id: Uuid) -> Result<SnapshotDescription> {
        self.wait_idle();
        self.core.describe(snap_id)
    }

    /// The newest finalized snapshot's description.
    pub fn describe_latest(&self) -> Result<SnapshotDescription> {
        self.wait_idle();
        self.core.describe_latest()
    }

    /// Load the named tensors and nothing else.
    ///
    /// [`Self::load`] reads the rank's whole pack in one go and decompresses
    /// every tensor in it, which is right when every tensor is wanted. This
    /// reads only the spans the named tensors occupy. See
    /// [`Core::load_tensors`].
    pub fn load_tensors(
        &self,
        snap_id: Uuid,
        names: &[String],
    ) -> Result<HashMap<String, Vec<u8>>> {
        self.flush()?;
        self.core.load_tensors(snap_id, names)
    }

    /// List the snapshots written so far, without waiting for the one in flight.
    ///
    /// A snapshot enters the manifest only once all of it is on disk, so the
    /// list never names one half written; a save still going is simply not in
    /// it yet, and will be in the next. It used to wait for that save first,
    /// and a caller listing at a checkpoint - Ravex, sending the platform its
    /// list - waited for the checkpoint's own write: on deepseek-1b the 80 s of
    /// a 9.5 GB full, with the training loop stopped behind it (GPU-517). A
    /// caller that needs the save it just made in the list calls
    /// [`flush`](Self::flush) first.
    pub fn list_snapshots(&self) -> Vec<SnapshotInfo> {
        self.core.list_snapshots()
    }

    /// Force merge all pending deltas into a full checkpoint.
    /// Fold every pending delta into one full snapshot, and wait for it.
    ///
    /// Returns when the merge is done rather than when it is queued: the
    /// caller that matters is `save_final`, which merges and then uploads, and
    /// an upload that starts while the merge is still running leaves the run's
    /// last checkpoint — the one everything was folded into — on the machine.
    pub fn merge_now(&self) -> Result<()> {
        self.wait_idle();
        self.core.merge_now()
    }

    /// Force sync all local data to remote storage immediately.
    /// Push everything to remote storage and wait for it.
    ///
    /// Returns the outcome rather than swallowing it: a run that cannot learn
    /// its checkpoints never left the machine has no way to react.
    pub fn sync_now(&self) -> Result<()> {
        self.wait_idle();
        self.core.sync_now()
    }

    /// Queue the upload of what is under `prefix`, without waiting.
    ///
    /// For files written into the store beside the checkpoints; see
    /// [`RemoteSyncer::sync_prefix`] for which paths make this cheap. Not
    /// behind `wait_idle`: it does not touch a snapshot, so there is nothing a
    /// save in progress could change under it. A no-op without a remote.
    pub fn sync_prefix(&self, prefix: &str) -> Result<()> {
        self.core.sync_prefix(prefix)
    }

    /// Keep the snapshot at `step` whatever retention says, until it is unpinned.
    ///
    /// For the checkpoint a fork starts from, and for the one somebody asked to
    /// come back to: retention counts, it does not ask why a snapshot matters,
    /// and the one that matters most is exactly the one a long run's cap is
    /// about to reach. Rollback protection does not cover this - it is
    /// periodic, and a fork's step lands where it lands.
    ///
    /// Returns whether that step is in this store. Pinning a step that is not
    /// there is `false`, not an error: the caller usually wants to know in
    /// order to say so, not to stop.
    ///
    /// Not behind `wait_idle`: it takes the manifest lock like any save does.
    pub fn pin(&self, step: u64) -> Result<bool> {
        self.core.set_pinned(step, true)
    }

    /// Let retention have the snapshot at `step` back.
    pub fn unpin(&self, step: u64) -> Result<bool> {
        self.core.set_pinned(step, false)
    }

    /// Every pinned step in this store, oldest first.
    pub fn pinned_steps(&self) -> Vec<u64> {
        self.core.pinned_steps()
    }

    /// Reduce a store nobody will save to again to its newest snapshot
    /// (GPU-644), and return the steps dropped, oldest first.
    ///
    /// What stays: the newest snapshot, the pinned ones, those at the steps of
    /// `keep`, and the full any of them is computed against. A window is worth
    /// its bytes while a run goes on; once it is over it is several fulls of
    /// nearly the same state, held for as long as the bucket.
    ///
    /// **The newest is read back whole first**, checksums included, and put on
    /// the remote: it becomes the only way back into the run, and retention's
    /// second full (GPU-241) goes with the rest. Whatever fails before that
    /// leaves the store as it was. After it the order is that of any eviction,
    /// the manifest before the files, here and on the remote.
    pub fn compact(&self, keep: &[u64]) -> Result<Vec<u64>> {
        self.flush()?;
        self.core.compact(keep)
    }

    /// Pull this store back from the remote, for a machine that has none.
    ///
    /// Returns whether anything was restored. The caller decides when: only it
    /// knows whether this run means to resume, and a whole checkpoint coming
    /// down the wire is not something to discover by having built a manager.
    ///
    /// What comes down is the manifest, every file beside the snapshots, and
    /// the newest snapshot with its base: what a resume loads (GPU-239). Every
    /// other snapshot the manifest names stays in the bucket, still named, and
    /// [`Self::load`] or [`Self::load_tensors`] fetches it when asked. A store
    /// with a merger gets everything, since a merge reads from this disk.
    ///
    /// See [`crate::remote_sync::restore_from_remote`] for what the gap cost
    /// before this existed.
    pub fn restore_from_remote(&self) -> Result<bool> {
        self.wait_idle();
        self.core.restore_from_remote()
    }
}

impl Core {
    /// Report a background thread that is gone while it was still meant to be
    /// running. See [`Coordinator::flush`].
    ///
    /// Both are named in one error when both are gone, so a caller reading a
    /// log does not fix one and rediscover the other.
    fn check_background_threads(&self) -> Result<()> {
        let mut gone: Vec<&str> = Vec::new();
        if self.merger.as_ref().is_some_and(|m| m.is_dead()) {
            gone.push("merger (delta chains are no longer being consolidated)");
        }
        if self.syncer.as_ref().is_some_and(|s| s.is_dead()) {
            gone.push("remote syncer (nothing is reaching the remote store)");
        }
        if gone.is_empty() {
            return Ok(());
        }
        Err(MoonclipError::Storage(format!(
            "Background thread gone: {}. Checkpoints are still being written \
             locally and are still readable.",
            gone.join("; ")
        )))
    }

    /// Take the manifest lock, surviving a panic that poisoned it.
    ///
    /// Every access to `self.manifest` goes through here rather than
    /// `.lock().unwrap()`. See [`crate::manifest::lock_manifest`] for why
    /// recovering beats walling the coordinator off; what this adds on top is
    /// remembering that it happened, so the in-memory copy can be replaced
    /// with the one on disk before anybody writes it back out.
    fn lock_manifest(&self) -> std::sync::MutexGuard<'_, Manifest> {
        if self.manifest.is_poisoned() {
            self.manifest_stale.store(true, Ordering::Relaxed);
        }
        crate::manifest::lock_manifest(&self.manifest)
    }

    /// Replace a possibly half-updated in-memory manifest with the one on
    /// storage. A no-op unless a panic actually poisoned the lock.
    ///
    /// Called at the top of the two write paths that do **not** already
    /// re-read — `save_sync_in_pool` and `create_snapshot`. The multi-rank
    /// paths (`save_rank_in_pool`, `finalize_snapshot`) open with a
    /// `reload_manifest` of their own for a different reason and get this for
    /// free, which is why `reload_manifest` is where the flag is cleared.
    ///
    /// The read paths deliberately skip it. A stale manifest costs a reader a
    /// `NotFound` or a snapshot it cannot see yet, both of which are ordinary
    /// errors it already handles; a writer persisting one costs the entries
    /// that went missing. Only the second is worth an extra round trip to
    /// storage on a path that has none.
    ///
    /// On a failed re-read the flag goes back up, so the next writer retries
    /// rather than quietly proceeding on the copy this was called to distrust.
    fn heal_manifest(&self) -> Result<()> {
        // Both questions, and the first is the one that catches the common
        // case: nothing has taken the lock since the panic, so the poison flag
        // is still standing and `lock_manifest` has had no chance to notice.
        // Asking only `manifest_stale` here re-read one save too late — the
        // save that should have been healed took the lock, raised the flag,
        // and persisted the copy it had.
        //
        // The flag still earns its place for the other order: a `load` or a
        // `list_snapshots` between the panic and the next write clears the
        // poison as it recovers, and by the time a writer arrives
        // `is_poisoned` is false while the copy in memory is no less suspect.
        if self.manifest.is_poisoned() {
            self.manifest_stale.store(true, Ordering::Relaxed);
        }
        if !self.manifest_stale.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.reload_manifest().inspect_err(|_| {
            self.manifest_stale.store(true, Ordering::Relaxed);
        })
    }

    /// Full single-rank save pipeline (runs on the caller thread or the
    /// background save thread).
    ///
    /// The pipeline is a handful of parallel passes over several gigabytes, and
    /// they run in Moonclip's own rayon pool rather than the global one — see
    /// [`crate::pool`]. Installing it here rather than at the callers covers
    /// both entry points, this being the one place both go through.
    pub(super) fn save_sync(
        &self,
        snap_id: Uuid,
        step: u64,
        tensors: Vec<TensorData>,
        metadata: HashMap<String, String>,
        full: bool,
    ) -> Result<()> {
        crate::pool::install(move || self.save_sync_in_pool(snap_id, step, tensors, metadata, full))
    }

    fn save_sync_in_pool(
        &self,
        snap_id: Uuid,
        step: u64,
        tensors: Vec<TensorData>,
        metadata: HashMap<String, String>,
        full: bool,
    ) -> Result<()> {
        // Before anything reads the manifest: if a previous panic poisoned the
        // lock, this save would otherwise diff against a half-updated copy and
        // then persist it. See `heal_manifest`.
        self.heal_manifest()?;

        let snap_dir = format!("snapshots/{}", snap_id);
        let save_started = Instant::now();
        let raw_bytes: u64 = tensors.iter().map(|t| t.data.len() as u64).sum();

        // The base, and a pin on it that lasts until this save is recorded.
        //
        // Both decisions are made under the manifest lock, together: picking a
        // base and then pinning it in two steps is the race itself. A base a
        // merge has already claimed is not picked up at all — this save writes
        // a full snapshot instead, which costs bytes for one step and cannot
        // end up as a delta against something that no longer exists.
        // Busy until this function returns, by any road: the manifest's record,
        // retention and the unlinks after the pack are what the next save
        // waits for too. Stopped at the pack's last byte, a small state on a
        // disk slow to sync read as a third of what it cost, and the cadence
        // came down to a save at every step with the loop blocked on it
        // (GPU-568).
        let _busy = self.cadence.as_ref().map(|cadence| cadence.busy_from(save_started));
        let mut manifest = self.lock_manifest();
        // Before the base is chosen: a base from the history this save leaves
        // behind would be dropped with it.
        let abandoned = self.drop_abandoned(&mut manifest, step)?;
        // The first save past a multiple, not the save at it: a caller that
        // saves on its own cadence may never save at one.
        let kept_for_good = self.config.keep_every.is_some_and(|n| {
            let before = manifest.snapshots.iter().filter(|s| s.finalized && s.step < step).map(|s| s.step).max();
            step / n > before.unwrap_or(0) / n
        });
        let force_full = full
            || kept_for_good
            || manifest.should_force_full(step)
            || self.cadence.as_ref().is_some_and(|c| c.wants_full());
        let base_snap = if force_full {
            None
        } else {
            manifest
                .last_full_snapshot()
                .filter(|b| !self.in_flight.is_doomed(b.id))
                .cloned()
        };
        let base_pin = base_snap
            .as_ref()
            .map(|b| self.in_flight.pin(std::slice::from_ref(&b.id)));
        drop(manifest);
        crate::merger::unlink_snapshots(
            &self.storage,
            &self.pending_deletes,
            &self.in_flight,
            &abandoned,
            crate::inflight::RETENTION_UNLINK_WAIT,
        );

        let created_at = Utc::now();
        let context = SnapshotContext {
            step,
            created_at,
            metadata: metadata.clone(),
        };
        // The first delta a cadence weighs keeps the state it was made from:
        // if it weighs a full's worth, the step is written again as a full and
        // the delta thrown away, rather than left in the store holding its
        // base on disk for nothing (GPU-583). The caller handed over the whole
        // state, so keeping it costs no memory beyond what this save began
        // with; it only stops it shrinking batch by batch.
        let trial = base_snap.is_some() && self.cadence.as_ref().is_some_and(|c| c.weighs_next_delta());
        let (mut rank_entry, kept) =
            self.save_rank_tensors(snap_id, &snap_dir, &base_snap, tensors, trial, &context)?;
        let mut base_snap = base_snap;
        if let Some(ref cadence) = self.cadence {
            match base_snap.as_ref().and_then(|b| b.ranks.get(&self.config.rank)) {
                Some(base) => {
                    let delta = rank_entry.total_compressed;
                    if cadence.delta_written(delta, base.total_compressed) {
                        let tensors = kept.expect("a weighed delta keeps its state");
                        base_snap = None;
                        rank_entry = self
                            .save_rank_tensors(snap_id, &snap_dir, &None, tensors, false, &context)?
                            .0;
                        cadence.delta_replaced(rank_entry.total_compressed);
                    }
                }
                None => cadence.full_written(rank_entry.total_compressed),
            }
        }
        if full {
            // Said once, at the save the caller marked as its last: the stop
            // that follows waits on this full's upload, and the log should
            // say what it is waiting for (GPU-597).
            eprintln!(
                "[Moonclip] Step {step} written as a full ({}), so a resume or a fork from it \
                 needs no other snapshot.",
                crate::cadence::human(rank_entry.total_compressed)
            );
        }

        let snapshot = Snapshot {
            pinned: false,
            id: snap_id,
            step,
            created_at,
            ranks: {
                let mut m = HashMap::new();
                m.insert(self.config.rank, rank_entry);
                m
            },
            base_snapshot_id: base_snap.as_ref().map(|s| s.id),
            metadata,
            compression: self.config.compression.clone(),
            finalized: true,
        };

        let mut manifest = self.lock_manifest();
        manifest.snapshots.push(snapshot);
        // apply_retention persists the manifest when done.
        let evicted = self.apply_retention(&mut manifest)?;
        drop(manifest);
        // Released here, and not before: the pin has to cover the push above,
        // or a merge is free to fold the base away in the window between the
        // last byte of this pack and the snapshot appearing in the manifest —
        // which is the window `crate::inflight` exists to close, and it leaves
        // a delta naming a base that is no longer on disk.
        //
        // It cannot be held past this point either. The unlink below waits for
        // readers, so a pin still held there is one this thread would wait on
        // itself, and it takes only the right arrangement of rollback
        // protection for retention to choose the very snapshot this save
        // pinned. Between the two, so neither can happen.
        drop(base_pin);
        // Unlinked after the lock is released, never under it: the unlink
        // waits for readers, and a reader reacquires the manifest lock while
        // pinned. See `Core::remove_snapshots`.
        crate::merger::unlink_snapshots(
            &self.storage,
            &self.pending_deletes,
            &self.in_flight,
            &evicted,
            crate::inflight::RETENTION_UNLINK_WAIT,
        );

        if kept_for_good {
            self.set_pinned(step, true)?;
        }

        // Notify merger
        if let Some(ref merger) = self.merger {
            merger.notify();
        }

        // Notify remote syncer. With a window, at each checkpoint instead
        // (GPU-517): how many saves a window holds is the cadence's to change.
        if let Some(ref syncer) = self.syncer {
            match self.config.retention.window_steps {
                Some(window) if step.is_multiple_of(window) => syncer.checkpoint(),
                Some(_) => {}
                None => syncer.notify_save(),
            }
        }

        crate::profile::report(
            &format!("step {step}"),
            save_started.elapsed(),
            raw_bytes,
        );

        Ok(())
    }

    fn create_snapshot(&self, step: u64, metadata: HashMap<String, String>) -> Result<Uuid> {
        // See `save_sync_in_pool`: the other write path that does not already
        // open with a re-read.
        self.heal_manifest()?;

        let snap_id = Uuid::new_v4();

        // A base a merge has already claimed is not picked up, exactly as in
        // the single-rank path: it will not exist by the time anyone loads the
        // delta written against it. Rank 0 chooses for every rank here, so
        // getting it wrong costs the whole snapshot rather than one shard.
        let mut manifest = self.lock_manifest();
        // Rank 0 alone, when the step begins, so that every rank's shard is
        // written against the history this step continues (GPU-530).
        let abandoned = self.drop_abandoned(&mut manifest, step)?;
        let force_full = manifest.should_force_full(step);
        let base_id = if force_full {
            None
        } else {
            manifest
                .last_full_snapshot()
                .filter(|b| !self.in_flight.is_doomed(b.id))
                .map(|s| s.id)
        };
        drop(manifest);
        crate::merger::unlink_snapshots(
            &self.storage,
            &self.pending_deletes,
            &self.in_flight,
            &abandoned,
            crate::inflight::RETENTION_UNLINK_WAIT,
        );

        let snapshot = Snapshot {
            pinned: false,
            id: snap_id,
            step,
            created_at: Utc::now(),
            ranks: HashMap::new(),
            base_snapshot_id: base_id,
            metadata,
            compression: self.config.compression.clone(),
            finalized: false, // Not yet finalized
        };

        let mut manifest = self.lock_manifest();
        manifest.snapshots.push(snapshot);
        self.persist_manifest(&mut manifest)?;
        drop(manifest);

        Ok(snap_id)
    }

    fn save_rank(&self, snap_id: Uuid, tensors: Vec<TensorData>) -> Result<()> {
        crate::pool::install(move || self.save_rank_in_pool(snap_id, tensors))
    }

    fn save_rank_in_pool(&self, snap_id: Uuid, tensors: Vec<TensorData>) -> Result<()> {
        // Re-read manifest from storage for multi-rank correctness
        // (another rank may have created the snapshot)
        self.reload_manifest()?;

        let manifest = self.lock_manifest();
        let snap = manifest
            .find_snapshot(snap_id)
            .ok_or_else(|| MoonclipError::NotFound(format!("Snapshot {snap_id}")))?
            .clone();

        let base_snap = snap
            .base_snapshot_id
            .and_then(|id| manifest.find_snapshot(id).cloned());
        // Pinned in the same critical section that read it, and held until
        // this rank's pack is written. `save_rank_tensors` reads the base off
        // storage after the lock is gone — without this, rank 0's own merger
        // could unlink those packs mid-read, which is the same race the
        // single-rank path guards. Rank 0 already refused a doomed base in
        // `create_snapshot`; this covers a merge that starts afterwards.
        let _base_pin = base_snap
            .as_ref()
            .map(|b| self.in_flight.pin(std::slice::from_ref(&b.id)));
        drop(manifest);

        let snap_dir = format!("snapshots/{}", snap_id);
        let context = SnapshotContext {
            step: snap.step,
            created_at: snap.created_at,
            metadata: snap.metadata.clone(),
        };
        let (rank_entry, _) =
            self.save_rank_tensors(snap_id, &snap_dir, &base_snap, tensors, false, &context)?;

        // **This rank writes its pack and stops there.**
        //
        // It used to reload the manifest, insert its own entry and write the
        // whole file back. Every rank is a separate process sharing one
        // storage root, so that sequence is read-modify-write with no lock
        // around it: two ranks that reload before either persists each write
        // back a manifest containing only their own entry, and the loser's
        // shard is referenced by nothing. The Python layer worked around it by
        // putting a barrier between the ranks and saving them one at a time —
        // which made the README's "each rank saves its own shard
        // independently" false, and a multi-GPU save serial.
        //
        // Nothing needs writing here anyway: the pack already carries a
        // descriptor holding exactly this `RankEntry` (see `crate::pack`), and
        // `finalize_snapshot` reads them back to assemble the snapshot. One
        // writer, no lock, and the shards go in parallel.
        let _ = rank_entry;
        Ok(())
    }

    /// Every rank's entry for `snap_id`, read back from the packs themselves.
    ///
    /// A rank that has not written yet is simply absent, which is what the
    /// caller counts against `world_size`. A pack that is present but
    /// unreadable is an error rather than an absence: silently finalizing a
    /// snapshot one rank short produces a checkpoint that cannot be restored,
    /// and does it at the only moment anyone was watching.
    fn collect_rank_shards(&self, snap_id: Uuid) -> Result<HashMap<u32, RankEntry>> {
        let prefix = format!("snapshots/{snap_id}");
        let files = match self.storage.list(&prefix) {
            Ok(f) => f,
            Err(MoonclipError::NotFound(_)) => Vec::new(),
            Err(e) => return Err(e),
        };

        let mut shards = HashMap::new();
        for file in files.iter().filter(|f| f.ends_with(".pack")) {
            let header = self.storage.get_range(file, 0, pack::HEADER_LEN as usize)?;
            let (offset, length) = pack::decode_header(&header).ok_or_else(|| {
                MoonclipError::Storage(format!("{file} has no pack header"))
            })?;
            let encoded = self.storage.get_range(file, offset, length as usize)?;
            if encoded.len() != length as usize {
                return Err(MoonclipError::Storage(format!(
                    "{file} is truncated: the rank that wrote it did not finish"
                )));
            }
            let descriptor: pack::PackDescriptor = serde_json::from_slice(&encoded)
                .map_err(|e| MoonclipError::Serialization(format!("{file}: {e}")))?;
            if descriptor.snapshot_id != snap_id {
                return Err(MoonclipError::Storage(format!(
                    "{file} belongs to snapshot {}, not {snap_id}",
                    descriptor.snapshot_id
                )));
            }
            shards.insert(descriptor.rank.rank, descriptor.rank);
        }

        Ok(shards)
    }

    fn finalize_snapshot(&self, snap_id: Uuid) -> Result<()> {
        // Re-read from storage to see all ranks' contributions
        self.reload_manifest()?;

        // The ranks are collected from the packs they wrote, not from what
        // they managed to get into the manifest — see `save_rank_in_pool`.
        // Every rank's `RankEntry` is inside its own pack's descriptor, so
        // this is the same data by a route that has one writer.
        let shards = self.collect_rank_shards(snap_id)?;

        let mut manifest = self.lock_manifest();
        if let Some(snap) = manifest.snapshots.iter_mut().find(|s| s.id == snap_id) {
            // Verify all ranks have reported
            let expected = self.config.world_size;
            let actual = shards.len() as u32;
            if actual < expected {
                return Err(MoonclipError::Config(format!(
                    "Cannot finalize: only {actual}/{expected} ranks have saved"
                )));
            }
            snap.ranks = shards;
            snap.finalized = true;
        } else {
            return Err(MoonclipError::NotFound(format!("Snapshot {snap_id}")));
        }

        let evicted = self.apply_retention(&mut manifest)?;
        drop(manifest);
        // Unlinked after the lock is released, never under it: the unlink
        // waits for readers, and a reader reacquires the manifest lock while
        // pinned. See `Core::remove_snapshots`.
        crate::merger::unlink_snapshots(
            &self.storage,
            &self.pending_deletes,
            &self.in_flight,
            &evicted,
            crate::inflight::RETENTION_UNLINK_WAIT,
        );

        if let Some(ref merger) = self.merger {
            merger.notify();
        }

        if let Some(ref syncer) = self.syncer {
            syncer.notify_save();
        }

        Ok(())
    }

    /// Re-read the manifest when it cannot answer for `snap_id` on this
    /// rank: the snapshot is missing, unfinished, or has no entry for it
    /// (GPU-316).
    ///
    /// In a multi-rank store rank 0 finalizes a snapshot, and the other
    /// ranks hold the manifest they read before it did. The read paths do
    /// not re-read on their own (see `heal_manifest`), so the manager that
    /// had just saved could not load its own snapshot on any rank but 0:
    /// "Rank 1 not found in snapshot". Asked only when the copy in memory
    /// cannot answer, so a load it can answer costs nothing more, and a
    /// single-rank store, whose one process wrote everything, never asks.
    fn knows_or_reload(&self, snap_id: Uuid) -> Result<()> {
        if self.config.world_size <= 1 {
            return Ok(());
        }
        let known = self
            .lock_manifest()
            .find_snapshot(snap_id)
            .is_some_and(|s| s.finalized && s.ranks.contains_key(&self.config.rank));
        if !known {
            self.reload_manifest()?;
        }
        Ok(())
    }

    fn load(&self, snap_id: Uuid) -> Result<HashMap<String, Vec<u8>>> {
        self.knows_or_reload(snap_id)?;
        // Fetched here, outside the pool: a rayon worker waiting on the
        // network holds a thread the load's own tensors need. The pin taken
        // for the fetch outlives it, and `load_in_pool` nests its own inside.
        let _pin = self.pin_and_fetch(snap_id)?;
        crate::pool::install(move || self.load_in_pool(snap_id))
    }

    /// Pin `snap_id` and its base, and bring down whatever of their files for
    /// this rank is not on this disk. The guard holds the pin.
    ///
    /// GPU-239: a restore brings down only the newest snapshot and its base,
    /// so an older one, a fork's step, say, is in the bucket and not here.
    /// Pinned before the fetch, so retention cannot drop it from the manifest
    /// and unlink it under the download.
    fn pin_and_fetch(&self, snap_id: Uuid) -> Result<crate::inflight::PinGuard> {
        let manifest = self.lock_manifest();
        let snap = manifest
            .find_snapshot(snap_id)
            .ok_or_else(|| MoonclipError::NotFound(format!("Snapshot {snap_id}")))?
            .clone();
        let base = snap
            .base_snapshot_id
            .and_then(|id| manifest.find_snapshot(id).cloned());
        let mut pinned = vec![snap.id];
        pinned.extend(snap.base_snapshot_id);
        let pin = self.in_flight.pin(&pinned);
        drop(manifest);

        let mut wanted = vec![snap];
        wanted.extend(base);
        self.fetch_absent(&wanted)?;
        Ok(pin)
    }

    /// Bring down from the remote the files of `snapshots` this rank reads
    /// and this disk does not have (GPU-239).
    ///
    /// With no remote there is nowhere to fetch from, and a missing file is
    /// the `NotFound` the read will raise, as it always was. A file the
    /// remote does not have either is left to the same read, which says
    /// which one.
    fn fetch_absent(&self, snapshots: &[Snapshot]) -> Result<()> {
        let Some(remote) = self.config.remote_storage.as_ref() else {
            return Ok(());
        };
        let absent: Vec<(String, Option<u64>)> = snapshots
            .iter()
            .flat_map(|snap| files_of(snap, Some(self.config.rank)))
            .filter(|file| !self.storage.exists(file).unwrap_or(false))
            .map(|file| (file, None))
            .collect();
        if absent.is_empty() {
            return Ok(());
        }
        crate::remote_sync::copy_files(
            remote,
            &self.storage,
            &absent,
            crate::remote_sync::TRANSFERS,
            crate::remote_sync::IN_FLIGHT_BYTES,
        )?;
        Ok(())
    }

    fn load_in_pool(&self, snap_id: Uuid) -> Result<HashMap<String, Vec<u8>>> {
        use rayon::prelude::*;

        // Pinned for the duration, base included: a merge running beside this
        // load would otherwise delete the packs it is reading. The pin is what
        // holds off the unlink — a merge that has already claimed these blocks
        // in `unlink_snapshots` until this guard drops. Checking `is_doomed`
        // here instead would not do: it can be overtaken between the manifest
        // read and the first byte read. See `crate::inflight`.
        //
        // Note the lock discipline this depends on: the base entries are read
        // under the manifest lock *below*, while this pin is held. That is
        // only safe because nothing waits on a pin while holding the manifest
        // lock.
        let manifest = self.lock_manifest();
        let snap = manifest
            .find_snapshot(snap_id)
            .ok_or_else(|| MoonclipError::NotFound(format!("Snapshot {snap_id}")))?
            .clone();
        let mut pinned = vec![snap.id];
        pinned.extend(snap.base_snapshot_id);
        let _pin = self.in_flight.pin(&pinned);
        drop(manifest);

        let rank_entry = snap.ranks.get(&self.config.rank).ok_or_else(|| {
            MoonclipError::NotFound(format!(
                "Rank {} not found in snapshot {snap_id}",
                self.config.rank
            ))
        })?;

        // A small pack is read in one go and sliced; a large one tensor by
        // tensor, each a ranged read. Reading a large pack whole held the
        // entire compressed snapshot, and for a delta its base's as well,
        // beside every tensor decompressed out of them: two to three copies
        // of the state for a load that hands back one (GPU-443). Ranged, what
        // is held besides the result is one compressed tensor per thread.
        let pack_data = match rank_entry.pack_file {
            Some(ref pack_file) if rank_entry.total_compressed <= WHOLE_PACK_READ_LIMIT => {
                Some(self.storage.get(pack_file)?)
            }
            _ => None,
        };
        // Larger, it is read by range, through one handle for every tensor
        // in it rather than an open per tensor (GPU-608).
        let reader = match (&pack_data, &rank_entry.pack_file) {
            (None, Some(path)) => self.storage.open_ranged(path)?,
            _ => None,
        };

        // Prefetch the base snapshot's entries + pack once, shared across
        // all tensors (instead of re-reading per delta/skipped tensor).
        type BaseCtx = (
            Uuid,
            HashMap<String, TensorEntry>,
            CompressionAlgo,
            tensor::OwnedPack,
        );
        let needs_base = rank_entry
            .tensors
            .iter()
            .any(|t| t.storage != TensorStorage::Full);
        let base_ctx: Option<BaseCtx> = match (needs_base, snap.base_snapshot_id) {
            (true, Some(base_id)) => {
                let manifest = self.lock_manifest();
                let base_snap = manifest.find_snapshot(base_id).cloned();
                drop(manifest);
                match base_snap {
                    Some(bs) => match bs.ranks.get(&self.config.rank) {
                        Some(re) => {
                            // The same rule as the snapshot's own pack.
                            let pack = match re.pack_file {
                                Some(ref p) if re.total_compressed <= WHOLE_PACK_READ_LIMIT => {
                                    tensor::OwnedPack::Whole(Arc::new(self.storage.get(p)?))
                                }
                                // Opened once, for every tensor read out of it.
                                Some(ref p) => tensor::OwnedPack::Ranged(
                                    p.as_str().into(),
                                    self.storage.open_ranged(p)?.map(Arc::from),
                                ),
                                None => tensor::OwnedPack::PerFile,
                            };
                            let entries = re
                                .tensors
                                .iter()
                                .map(|t| (t.name.clone(), t.clone()))
                                .collect();
                            Some((base_id, entries, bs.compression.clone(), pack))
                        }
                        None => None,
                    },
                    None => None,
                }
            }
            _ => None,
        };

        let resolver = |base_id: Uuid,
                        tensor_name: &str|
         -> Result<crate::tensor::BaseEntry> {
            if let Some((cached_id, entries, comp, pack)) = &base_ctx {
                if *cached_id == base_id {
                    let entry = entries.get(tensor_name).cloned().ok_or_else(|| {
                        MoonclipError::NotFound(format!(
                            "Tensor '{}' not in base snapshot {base_id}",
                            tensor_name
                        ))
                    })?;
                    return Ok((entry, comp.clone(), pack.clone()));
                }
            }
            self.find_base_tensor_entry_with_pack(base_id, tensor_name, true)
        };

        // In batches of at most `SAVE_BATCH_BYTES` raw, for the reason the
        // save is: every tensor in flight has its compressed bytes and, for a
        // delta, its base and its delta beside it, and with all of them in
        // flight at once that was a thread per core times several tensors -
        // more than the snapshot itself on a many-core node (GPU-443). A
        // large tensor still decompresses in parallel, frame by frame.
        let stored: Vec<&TensorEntry> = rank_entry
            .tensors
            .iter()
            .filter(|entry| entry.storage != TensorStorage::Alias)
            .collect();
        let mut out: HashMap<String, Vec<u8>> = HashMap::with_capacity(rank_entry.tensors.len());
        let mut start = 0;
        while start < stored.len() {
            let mut end = start + 1;
            let mut bytes = stored[start].raw_size;
            while end < stored.len() && bytes + stored[end].raw_size <= SAVE_BATCH_BYTES as u64 {
                bytes += stored[end].raw_size;
                end += 1;
            }
            let pairs: Result<Vec<(String, Vec<u8>)>> = stored[start..end]
                .par_iter()
                .map(|entry| {
                    tensor::load_tensor(
                        entry,
                        snap.base_snapshot_id,
                        self.storage.as_ref(),
                        &snap.compression,
                        match (&pack_data, &rank_entry.pack_file) {
                            (Some(bytes), _) => tensor::PackSource::Whole(bytes),
                            (None, Some(path)) => tensor::PackSource::Ranged(path, reader.as_deref()),
                            (None, None) => tensor::PackSource::PerFile,
                        },
                        &resolver,
                    )
                    .map(|data| (entry.name.clone(), data))
                })
                .collect();
            out.extend(pairs?);
            start = end;
        }

        // Second pass: aliases share bytes with a tensor already loaded above.
        for entry in &rank_entry.tensors {
            if entry.storage != TensorStorage::Alias {
                continue;
            }
            let target = entry.alias_of.as_deref().ok_or_else(|| {
                MoonclipError::NotFound(format!("Alias '{}' has no target", entry.name))
            })?;
            let data = out.get(target).cloned().ok_or_else(|| {
                MoonclipError::NotFound(format!(
                    "Alias '{}' points at '{}', which is not in this snapshot",
                    entry.name, target
                ))
            })?;
            out.insert(entry.name.clone(), data);
        }

        Ok(out)
    }

    fn load_latest(&self) -> Result<(Uuid, HashMap<String, Vec<u8>>)> {
        // Which snapshot is the newest is the question a stale copy answers
        // wrong without an error: in a multi-rank store it is asked of the
        // manifest as it is now (GPU-316).
        if self.config.world_size > 1 {
            self.reload_manifest()?;
        }
        // The newest is chosen under the lock and loaded after it, and a full
        // merge finishing in between publishes it under a new id: the one
        // chosen is then gone from the manifest, and the load a NotFound. So
        // a choice the merger took away is made again; any other error stands.
        loop {
            let manifest = self.lock_manifest();
            let id = manifest
                .snapshots
                .iter()
                .rev()
                .find(|s| s.finalized)
                .ok_or_else(|| MoonclipError::NotFound("No finalized snapshots".into()))?
                .id;
            drop(manifest);

            match self.load(id) {
                Err(MoonclipError::NotFound(_))
                    if !self.lock_manifest().snapshots.iter().any(|s| s.id == id) => {}
                result => return result.map(|data| (id, data)),
            }
        }
    }

    /// What a snapshot holds, with none of its bytes.
    ///
    /// Everything here is already in the manifest — shape, dtype, how the
    /// tensor is stored, how many bytes it takes — so this touches no storage
    /// and costs a clone. It exists because there was no way to ask: `load`
    /// materialized the whole snapshot, and a caller that only wanted to know
    /// *how long* a shard was had to read the shard to find out.
    ///
    /// Resharding is the caller that pays for that. Planning how N old shards
    /// map onto M new ones needs every old length before it can cut the first
    /// slice, so a reshard read every old checkpoint in full, measured it, and
    /// threw it away — N complete reads of data it did not want.
    ///
    /// This rank's tensors, the same set [`Core::load`] returns. A snapshot
    /// this rank did not write is a `NotFound` rather than an empty list: the
    /// two mean different things and only one of them is a checkpoint.
    fn describe(&self, snap_id: Uuid) -> Result<SnapshotDescription> {
        let manifest = self.lock_manifest();
        let snap = manifest
            .find_snapshot(snap_id)
            .ok_or_else(|| MoonclipError::NotFound(format!("Snapshot {snap_id}")))?;
        Self::describe_snapshot(snap, self.config.rank)
    }

    fn describe_latest(&self) -> Result<SnapshotDescription> {
        let manifest = self.lock_manifest();
        let snap = manifest
            .snapshots
            .iter()
            .rev()
            .find(|s| s.finalized)
            .ok_or_else(|| MoonclipError::NotFound("No finalized snapshots".into()))?;
        Self::describe_snapshot(snap, self.config.rank)
    }

    fn describe_snapshot(snap: &Snapshot, rank: u32) -> Result<SnapshotDescription> {
        let rank_entry = snap.ranks.get(&rank).ok_or_else(|| {
            MoonclipError::NotFound(format!("Rank {rank} not found in snapshot {}", snap.id))
        })?;

        let tensors = rank_entry
            .tensors
            .iter()
            .map(|t| TensorDescription {
                name: t.name.clone(),
                shape: t.shape.clone(),
                // What a load hands back, which is the question a caller
                // sizing a buffer is asking. `stored_dtype` is the other one —
                // what is on disk — and the two differ exactly when
                // `save_dtype` cast the tensor on the way down.
                dtype: t.original_dtype.clone().unwrap_or_else(|| t.dtype.clone()),
                stored_dtype: t.dtype.clone(),
                storage: t.storage.clone(),
                alias_of: t.alias_of.clone(),
                raw_size: t.raw_size,
                compressed_size: t.compressed_size,
                hash_raw: t.hash_raw.clone(),
            })
            .collect();

        Ok(SnapshotDescription {
            id: snap.id,
            step: snap.step,
            created_at: snap.created_at,
            is_delta: snap.base_snapshot_id.is_some(),
            base_snapshot_id: snap.base_snapshot_id,
            metadata: snap.metadata.clone(),
            rank,
            ranks: snap.ranks.len() as u32,
            tensors,
        })
    }

    /// Load the named tensors and nothing else.
    ///
    /// [`Core::load`] reads the rank's pack with a single `get` and slices
    /// every tensor out of it, which is the right shape when every tensor is
    /// wanted. Asking for a handful that way costs the whole checkpoint — over
    /// a network, the whole checkpoint over the wire — so this reads each
    /// wanted tensor's span on its own instead, and resolves deltas and skips
    /// against a base it also refuses to read whole.
    ///
    /// Sequential rather than parallel, deliberately: the callers are asking
    /// for a few small tensors, and a rayon pass over three of them buys
    /// nothing worth the coordination.
    ///
    /// A name that is not in the snapshot is an error naming it, not a gap in
    /// the returned map. Answering a typo with silence is how a caller ends up
    /// reasoning about a checkpoint it never read.
    fn load_tensors(&self, snap_id: Uuid, names: &[String]) -> Result<HashMap<String, Vec<u8>>> {
        self.knows_or_reload(snap_id)?;
        let manifest = self.lock_manifest();
        let snap = manifest
            .find_snapshot(snap_id)
            .ok_or_else(|| MoonclipError::NotFound(format!("Snapshot {snap_id}")))?
            .clone();
        // Pinned for the same reason a full load pins: a merge running beside
        // this would otherwise unlink the packs being read. The base too,
        // since a skipped tensor is read from it. See `crate::inflight`.
        let mut pinned = vec![snap.id];
        pinned.extend(snap.base_snapshot_id);
        let _pin = self.in_flight.pin(&pinned);
        let base = snap
            .base_snapshot_id
            .and_then(|id| manifest.find_snapshot(id).cloned());
        drop(manifest);
        // The whole pack, not the spans: a ranged read from the bucket would
        // need a reader that knows two places, and the pack is wanted again
        // by whatever reads this step next (GPU-239).
        let mut wanted = vec![snap.clone()];
        wanted.extend(base);
        self.fetch_absent(&wanted)?;

        let rank_entry = snap.ranks.get(&self.config.rank).ok_or_else(|| {
            MoonclipError::NotFound(format!(
                "Rank {} not found in snapshot {snap_id}",
                self.config.rank
            ))
        })?;

        let reader = match rank_entry.pack_file {
            Some(ref path) if names.len() > 1 => self.storage.open_ranged(path)?,
            _ => None,
        };
        let pack = match rank_entry.pack_file {
            Some(ref path) => tensor::PackSource::Ranged(path, reader.as_deref()),
            None => tensor::PackSource::PerFile,
        };
        // `false`: one tensor's worth of base, not the base checkpoint. That
        // is the whole point of this call, and it is the path a skipped tensor
        // takes — which for something small and unchanging, a state template
        // among them, is nearly every step.
        let resolver = |base_id: Uuid, tensor_name: &str| -> Result<crate::tensor::BaseEntry> {
            self.find_base_tensor_entry_with_pack(base_id, tensor_name, false)
        };

        let mut out = HashMap::with_capacity(names.len());
        for name in names {
            let entry = rank_entry
                .tensors
                .iter()
                .find(|t| &t.name == name)
                .ok_or_else(|| {
                    MoonclipError::NotFound(format!("Tensor '{name}' not in snapshot {snap_id}"))
                })?;

            // An alias holds no bytes of its own; they are under another name
            // in this same rank entry. A full load resolves these in a second
            // pass over everything it read, which is not available here — the
            // target may well not be among the names asked for.
            let entry = if entry.storage == TensorStorage::Alias {
                let target = entry.alias_of.as_deref().ok_or_else(|| {
                    MoonclipError::NotFound(format!("Alias '{name}' has no target"))
                })?;
                rank_entry
                    .tensors
                    .iter()
                    .find(|t| t.name == target)
                    .ok_or_else(|| {
                        MoonclipError::NotFound(format!(
                            "Alias '{name}' points at '{target}', which is not in this snapshot"
                        ))
                    })?
            } else {
                entry
            };

            let data = tensor::load_tensor(
                entry,
                snap.base_snapshot_id,
                self.storage.as_ref(),
                &snap.compression,
                pack,
                &resolver,
            )?;
            out.insert(name.clone(), data);
        }

        Ok(out)
    }

    /// Keep - or stop keeping - the snapshot at `step`, whatever retention says.
    ///
    /// Returns whether a snapshot at `step` was found. A step can appear twice
    /// if a run was rewound and rewrote it: a pinned snapshot outlives the
    /// rewind, so the old write stays beside the new. Pinning takes the newest,
    /// the one a resume reads; unpinning releases every snapshot at `step`,
    /// since a pin made before the rewind is held no less and only the step
    /// can still name it (GPU-602).
    /// See [`Coordinator::compact`].
    fn compact(&self, keep: &[u64]) -> Result<Vec<u64>> {
        self.heal_manifest()?;
        let newest = self.describe_latest()?;
        // A few tensors at a time: whole, the state would be held in memory
        // raw, beside whatever the machine is still doing.
        let mut batch: Vec<String> = Vec::new();
        let mut held = 0u64;
        for tensor in &newest.tensors {
            if held > 0 && held + tensor.raw_size > COMPACT_READ_BYTES {
                self.load_tensors(newest.id, &std::mem::take(&mut batch))?;
                held = 0;
            }
            held += tensor.raw_size;
            batch.push(tensor.name.clone());
        }
        self.load_tensors(newest.id, &batch)?;
        self.sync_now()?;

        let mut manifest = self.lock_manifest();
        self.sync_pins(&mut manifest)?;
        // A merge or a save that got in between made another snapshot the
        // newest, and that one was not read back.
        if manifest.snapshots.iter().rev().find(|s| s.finalized).map(|s| s.id) != Some(newest.id) {
            return Err(MoonclipError::Storage(
                "the store changed while it was being compacted; nothing was dropped".into(),
            ));
        }
        let mut kept: Vec<Uuid> = manifest
            .snapshots
            .iter()
            // Not finalised is not judged here: another rank may be writing it.
            .filter(|s| !s.finalized || s.pinned || s.id == newest.id || keep.contains(&s.step))
            .map(|s| s.id)
            .collect();
        let bases: Vec<Uuid> = manifest
            .snapshots
            .iter()
            .filter(|s| kept.contains(&s.id))
            .filter_map(|s| s.base_snapshot_id)
            .collect();
        kept.extend(bases);
        let doomed: Vec<Uuid> =
            manifest.snapshots.iter().map(|s| s.id).filter(|id| !kept.contains(id)).collect();
        if doomed.is_empty() {
            return Ok(Vec::new());
        }
        // As in `drop_abandoned`: published before anything is unlinked, and
        // the old list put back if that fails.
        let previous = manifest.snapshots.clone();
        let dropped = self.remove_snapshots(&mut manifest, &doomed)?;
        if let Err(e) = self.persist_manifest(&mut manifest) {
            manifest.snapshots = previous;
            return Err(e);
        }
        drop(manifest);
        crate::merger::unlink_snapshots(
            &self.storage,
            &self.pending_deletes,
            &self.in_flight,
            &dropped,
            crate::inflight::RETENTION_UNLINK_WAIT,
        );
        self.sync_now()?;
        Ok(dropped.iter().map(|s| s.step).collect())
    }

    fn set_pinned(&self, step: u64, pinned: bool) -> Result<bool> {
        let mut manifest = self.lock_manifest();
        let mut at_step = manifest.snapshots.iter().filter(|s| s.step == step && s.finalized);
        let targets: Vec<Uuid> = if pinned {
            at_step.next_back().map(|s| s.id).into_iter().collect()
        } else {
            at_step.map(|s| s.id).collect()
        };
        if targets.is_empty() {
            return Ok(false);
        }
        let mut changed = false;
        for snapshot in manifest.snapshots.iter_mut() {
            if targets.contains(&snapshot.id) && snapshot.pinned != pinned {
                snapshot.pinned = pinned;
                changed = true;
            }
        }
        if changed {
            // Written now, not at the next save: a pin exists to survive this
            // process, and a fork can be created by something that then exits.
            self.persist_manifest(&mut manifest)?;
        }
        // And in the pins file, whatever the manifest said: that is what
        // another process with this store open reads, and its own manifest -
        // held in memory, written whole at its next save - would otherwise
        // erase the pin without ever having seen it.
        let mut ids = match read_pins(self.storage.as_ref(), &manifest)? {
            Some(ids) => ids,
            None => manifest.snapshots.iter().filter(|s| s.pinned && s.finalized).map(|s| s.id).collect(),
        };
        ids.retain(|id| !targets.contains(id));
        if pinned {
            ids.extend(&targets);
        }
        ids.sort_unstable();
        ids.dedup();
        self.write_pins(&ids)?;
        Ok(true)
    }

    fn write_pins(&self, ids: &[Uuid]) -> Result<()> {
        let json = serde_json::to_vec(ids).map_err(|e| MoonclipError::Serialization(e.to_string()))?;
        self.storage.put(PINS_FILE, &crate::manifest_io::seal(json))
    }

    fn sync_pins(&self, manifest: &mut Manifest) -> Result<()> {
        sync_pins(self.storage.as_ref(), manifest)
    }

    fn pinned_steps(&self) -> Vec<u64> {
        let mut manifest = self.lock_manifest();
        // What another process pinned counts: the file first, then the flags.
        let _ = self.sync_pins(&mut manifest);
        let mut steps: Vec<u64> = manifest
            .snapshots
            .iter()
            .filter(|s| s.pinned && s.finalized)
            .map(|s| s.step)
            .collect();
        steps.sort_unstable();
        steps.dedup();
        steps
    }

    fn list_snapshots(&self) -> Vec<SnapshotInfo> {
        let manifest = self.lock_manifest();
        manifest
            .snapshots
            .iter()
            .filter(|s| s.finalized)
            .map(|s| {
                let mut total_compressed = 0u64;
                let mut total_raw = 0u64;
                let mut total_skipped = 0usize;
                let mut total_delta = 0usize;
                let mut total_full = 0usize;
                for re in s.ranks.values() {
                    total_compressed += re.total_compressed;
                    total_raw += re.total_raw;
                    total_skipped += re.skipped_count;
                    total_delta += re.delta_count;
                    total_full += re.full_count;
                }
                SnapshotInfo {
                    id: s.id,
                    step: s.step,
                    is_delta: s.base_snapshot_id.is_some(),
                    metadata: s.metadata.clone(),
                    total_compressed,
                    total_raw,
                    skipped_tensors: total_skipped,
                    delta_tensors: total_delta,
                    full_tensors: total_full,
                    ranks: s.ranks.len() as u32,
                }
            })
            .collect()
    }

    fn merge_now(&self) -> Result<()> {
        match self.merger {
            Some(ref merger) => merger.force_full_merge(),
            None => Ok(()),
        }
    }

    fn sync_now(&self) -> Result<()> {
        match self.syncer {
            Some(ref syncer) => syncer.sync_now(),
            None => Ok(()),
        }
    }

    fn sync_prefix(&self, prefix: &str) -> Result<()> {
        match self.syncer {
            Some(ref syncer) => syncer.sync_prefix(prefix),
            None => Ok(()),
        }
    }

    fn restore_from_remote(&self) -> Result<bool> {
        let Some(remote) = self.config.remote_storage.as_ref() else {
            return Ok(false);
        };
        if !crate::remote_sync::restore_manifest(&self.storage, remote)? {
            return Ok(false);
        }
        // One listing of the bucket answers every question below - what is
        // reachable, and what to bring down - and is the list the copies work
        // from, so none of it is asked twice.
        let listing = remote.list_sized("")?;

        // Every snapshot's own file before the index is read: the index names
        // them, and a manifest is not whole without them (GPU-261). They are
        // the small part of a snapshot, so all of them, where the packs below
        // are only what a resume loads.
        let described: Vec<(String, Option<u64>)> = listing
            .iter()
            .filter(|(key, _)| {
                key.starts_with("snapshots/")
                    && key.ends_with(&format!("/{}", crate::manifest_io::RANKS_FILE))
            })
            .cloned()
            .collect();
        crate::remote_sync::copy_absent(remote, &self.storage, "", described)?.log("");

        // The manifest in memory was read at construction, when the store was
        // empty. Everything downstream asks it, not the disk.
        let mut fresh = load_manifest(self.storage.as_ref(), &self.config)?;
        let in_bucket: std::collections::HashSet<&str> =
            listing.iter().map(|(key, _)| key.as_str()).collect();

        // And it is not to be trusted as it stands. `manifest.json` is
        // rewritten and re-uploaded on its own, while snapshot data goes up
        // separately, so a bucket can hold a manifest naming snapshots whose
        // packs never made it. Seen on a six-node bench on 2026-08-19: the
        // restore succeeded and the first `load` then failed on a pack that
        // was in no bucket at all.
        //
        // Dropping the entries whose files are in neither place turns that
        // into a resume from an older step, which is the difference between
        // losing some progress and losing the run.
        let before = fresh.snapshots.len();
        let storage = Arc::clone(&self.storage);
        fresh
            .snapshots
            .retain(|snapshot| snapshot_is_reachable(storage.as_ref(), &in_bucket, snapshot));
        // A delta is only as whole as its base. Its own pack can arrive while
        // the base's did not, and then it is listed, chosen as the newest step
        // and fails at the first load, which is the failure the filter above
        // exists to prevent. Bases are fulls, never deltas, so one pass sees
        // every base that survived.
        let kept: std::collections::HashSet<Uuid> =
            fresh.snapshots.iter().map(|s| s.id).collect();
        fresh.snapshots.retain(|snapshot| {
            snapshot.base_snapshot_id.is_none_or(|base| kept.contains(&base))
        });
        let dropped = before - fresh.snapshots.len();
        if dropped > 0 {
            eprintln!(
                "[Moonclip] {dropped} snapshot(s) named by the remote manifest are in \
                 neither the bucket nor here and were left out; resuming from what is."
            );
            let _ = crate::manifest_io::persist(self.storage.as_ref(), &mut fresh);
        }

        // What comes down now (GPU-239): every file beside the snapshots - a
        // caller's own, Ravex's run record and metrics among them - and, of
        // the snapshots, only the newest and the base it is computed against,
        // which is what a resume loads. The rest stay in the bucket and a
        // load fetches them when asked (`Core::fetch_absent`). With a delta
        // per step that is 2 snapshots of 101: 5.8 MB of 290 on the bench of
        // 2026-10-18. A merger folds snapshots it reads from this disk, so a
        // store with one gets everything, as every store did before.
        let wanted: Option<Vec<String>> = if self.merger.is_some() {
            None
        } else {
            let newest = fresh.snapshots.iter().rev().find(|s| s.finalized);
            Some(
                newest
                    .into_iter()
                    .flat_map(|s| std::iter::once(s.id).chain(s.base_snapshot_id))
                    .map(|id| format!("snapshots/{id}/"))
                    .collect(),
            )
        };
        let files: Vec<(String, Option<u64>)> = listing
            .into_iter()
            .filter(|(key, _)| key != "manifest.json")
            .filter(|(key, _)| match &wanted {
                None => true,
                Some(dirs) => {
                    !key.starts_with("snapshots/") || dirs.iter().any(|dir| key.starts_with(dir))
                }
            })
            .collect();
        crate::remote_sync::copy_absent(remote, &self.storage, "", files)?.log("");

        let usable = !fresh.snapshots.is_empty();
        *self.lock_manifest() = fresh;
        Ok(usable)
    }

    // ── Internal ─────────────────────────────────────────────────────

    fn save_rank_tensors(
        &self,
        snap_id: Uuid,
        snap_dir: &str,
        base_snap: &Option<Snapshot>,
        tensors: Vec<TensorData>,
        keep: bool,
        context: &SnapshotContext,
    ) -> Result<(RankEntry, Option<Vec<TensorData>>)> {
        // ── 1. Build lazy base cache (no upfront disk read) ──────────
        let base_cache = self.build_base_cache(base_snap);

        // A full save diffs against nothing, so the base kept for the last
        // one is dead weight from here on: this save is about to become the
        // base. Letting it live until the new one replaced it, at the end,
        // held two whole copies of the state at once (GPU-443). If this save
        // fails, the next delta reads its base off storage, which is the same
        // bytes, only slower.
        if base_snap.is_none() {
            *self.retained_base.lock().unwrap() = None;
        }
        // Kept only when a delta can ever follow: under a full at every step
        // the copy would be held after every save and read by nothing.
        // With a cadence, only once a delta has been found to pay: before,
        // the copy may be held for deltas that never come (GPU-517).
        let retain = base_snap.is_none()
            && self.config.keep_base_in_memory
            && self.lock_manifest().retention.allows_deltas()
            && self.cadence.as_ref().is_none_or(|c| c.keeps_base());

        let mut tensors = tensors;
        self.check_dtype_patterns(&tensors);

        // ── 2. Deduplicate ──────────────────────────────────────────
        // Tied embeddings and repeated buffers hold identical bytes under
        // several names; store them once and point the rest at the copy.
        let (dedup, hashes) = tensor::dedup_plan(&tensors);
        // An alias's bytes are never read again: its entry takes everything
        // from the tensor that is stored. Freed now rather than at the end,
        // unless the state is kept to be written again as a full.
        for (t, alias) in tensors.iter_mut().zip(&dedup) {
            if alias.is_some() && !keep {
                t.data = Vec::new();
            }
        }
        let unique: Vec<usize> = (0..tensors.len()).filter(|&i| dedup[i].is_none()).collect();

        // ── 3. Process in bounded batches, writing each as it is done ─
        //
        // The pack is header, blobs, descriptor, and the blobs used to be
        // produced all at once and written all at once: the whole state
        // compressed, held beside the whole state raw. Weights and Adam
        // moments barely compress, so that was a second copy of the state on
        // top of the shadow copy, and on a 1B-parameter run it is what the
        // kernel killed the node for (GPU-443). Now a batch of tensors is
        // compressed in parallel, its blobs are appended to the file and
        // freed, and so is each tensor's raw copy unless it is being kept as
        // the next base. What is in memory beyond the shadow copy is one
        // batch's blobs. The bytes on disk are the same, in the same order.
        //
        // The header goes in first as zeros and is filled in at the end,
        // when where the descriptor starts and how long it is are known.
        let pack_file = format!("{}/rank_{}.pack", snap_dir, self.config.rank);
        let batches = save_batches(&tensors, &unique, SAVE_BATCH_BYTES);
        let mut retained: HashMap<String, Vec<u8>> = HashMap::new();
        let mut rank_entry: Option<RankEntry> = None;

        self.storage.put_streamed(&pack_file, &mut |sink| {
            sink.append(&[0u8; pack::HEADER_LEN as usize])?;
            let mut offset = pack::HEADER_LEN;
            let mut processed: Vec<tensor::ProcessedTensor> = Vec::with_capacity(tensors.len());

            for batch in &batches {
                let refs: Vec<(&TensorData, &str)> = batch.iter().map(|&i| (&tensors[i], hashes[i].as_str())).collect();
                let results = tensor::process_tensors_parallel(
                    &refs,
                    base_cache.as_ref(),
                    &self.config.compression,
                    self.config.delta_max_ratio,
                    &self.config.save_dtype,
                )?;
                drop(refs);

                for (&i, mut pt) in batch.iter().zip(results) {
                    if let Some(blob) = pt.write_data.take() {
                        pt.entry.offset = offset;
                        offset += blob.len() as u64;
                        crate::profile::time(crate::profile::Phase::PackWrite, || {
                            sink.append(&blob)
                        })?;
                    }
                    // A full snapshot's bytes are exactly what the next delta
                    // needs as a base, so those are moved, not freed; see
                    // `retainable` for which ones qualify.
                    if !keep {
                        let bytes = std::mem::take(&mut tensors[i].data);
                        if retain && retainable(&pt.entry) {
                            retained.insert(pt.entry.name.clone(), bytes);
                        }
                    }
                    processed.push(pt);
                }
            }
            let blobs_end = offset;

            // Alias entries inherit dtype/cast/hash from the stored tensor,
            // so they are built after processing. They carry no data and take
            // no room in the pack.
            let stored: HashMap<&str, &TensorEntry> = processed
                .iter()
                .map(|pt| (pt.entry.name.as_str(), &pt.entry))
                .collect();
            let alias_entries: Vec<TensorEntry> = tensors
                .iter()
                .zip(&dedup)
                .filter_map(|(t, alias)| {
                    let target = stored.get(alias.as_deref()?)?;
                    Some(tensor::make_alias_entry(t, target))
                })
                .collect();
            drop(stored);

            // ── 4. Build the rank entry, which the descriptor carries ───
            //
            // Always a pack, even when this rank has no bytes to write.
            //
            // A step where nothing changed is the ordinary case in fine-tuning:
            // whole stretches of the model do not move, every tensor comes out
            // `Skipped`, and there is not a single blob to store. Skipping the
            // pack then saved one small file and cost the checkpoint its
            // description — `recover_or_reclaim_orphans` rebuilds a snapshot the
            // manifest lost from the descriptors in its packs, so a snapshot with
            // no pack is not merely unrecovered, there is nothing for recovery to
            // read. A process killed between the save and the manifest write left
            // it unrecoverable, and `crate::pack` claimed that state was
            // impossible.
            //
            // What it costs: a header plus a JSON descriptor per rank per empty
            // snapshot, a few hundred bytes, against a checkpoint that can be
            // brought back.
            let mut entries: Vec<TensorEntry> = processed.into_iter().map(|pt| pt.entry).collect();
            entries.extend(alias_entries);

            let mut total_compressed = 0u64;
            let mut total_raw = 0u64;
            let mut skipped = 0usize;
            let mut delta = 0usize;
            let mut full = 0usize;
            for entry in &entries {
                total_compressed += entry.compressed_size;
                total_raw += entry.raw_size;
                match entry.storage {
                    // Aliases write no bytes, same as a skipped tensor.
                    TensorStorage::Skipped | TensorStorage::Alias => skipped += 1,
                    TensorStorage::DeltaXor => delta += 1,
                    TensorStorage::Full => full += 1,
                }
            }

            let entry = RankEntry {
                rank: self.config.rank,
                tensors: entries,
                pack_file: Some(pack_file.clone()),
                total_compressed,
                total_raw,
                skipped_count: skipped,
                delta_count: delta,
                full_count: full,
            };

            // ── 5. Descriptor after the blobs, then the header ──────────
            let descriptor = pack::PackDescriptor {
                snapshot_id: snap_id,
                step: context.step,
                created_at: context.created_at,
                base_snapshot_id: base_snap.as_ref().map(|s| s.id),
                metadata: context.metadata.clone(),
                compression: self.config.compression.clone(),
                world_size: self.config.world_size,
                rank: entry.clone(),
            };
            let encoded = serde_json::to_vec(&descriptor)
                .map_err(|e| MoonclipError::Serialization(e.to_string()))?;
            sink.append(&encoded)?;
            sink.overwrite(0, &pack::encode_header(blobs_end, encoded.len() as u64))?;
            rank_entry = Some(entry);
            Ok(())
        })?;

        if retain {
            self.retain_base(snap_id, retained);
        }
        let entry = rank_entry.expect("set by the pack write, which succeeded");
        Ok((entry, keep.then_some(tensors)))
    }

    /// Build a lazy BaseCache referring to the base snapshot.
    /// Tensor data is read on demand during processing.
    fn build_base_cache(&self, base_snap: &Option<Snapshot>) -> Option<BaseCache> {
        let base = base_snap.as_ref()?;
        let rank_entry = base.ranks.get(&self.config.rank)?;

        let entries: HashMap<String, TensorEntry> = rank_entry
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.clone()))
            .collect();

        // Only for the snapshot the bytes were taken from. After a restart
        // there is nothing retained and this is None, which is correct rather
        // than merely safe: the disk copy is the same data.
        let raw = self
            .retained_base
            .lock()
            .unwrap()
            .as_ref()
            .filter(|r| r.snap_id == base.id)
            .map(|r| Arc::clone(&r.tensors));

        // Held open for the save's reads of the base, unless its bytes are
        // in memory; a base that cannot be opened is read as before, and a
        // tensor whose bytes are not there is saved as a full.
        let reader = match (&raw, &rank_entry.pack_file) {
            (None, Some(path)) => self.storage.open_ranged(path).ok().flatten(),
            _ => None,
        };

        Some(BaseCache {
            storage: Arc::clone(&self.storage),
            pack_file: rank_entry.pack_file.clone(),
            reader,
            entries,
            compression: base.compression.clone(),
            raw,
        })
    }

    /// Report `save_dtype` patterns that match none of this rank's tensors.
    ///
    /// A pattern that fires on nothing is this feature's quiet failure:
    /// `{"weight": "bf16"}` reads as if it did something, matches no tensor —
    /// the names arrive with their prefix, `model/weight` — and writes a full-precision
    /// checkpoint without a word. It is the same shape as the `save_dtype`
    /// typo that [`crate::cast::DType::parse`] refuses, and it gets the same
    /// treatment rather than a different one because it is harder to catch.
    ///
    /// A complaint, not a refusal: on a sharded save a pattern that matches
    /// nothing *on this rank* is legitimate, and a rank that stops the run
    /// over it would be worse than the checkpoint it was trying to protect.
    fn check_dtype_patterns(&self, tensors: &[TensorData]) {
        if self.dtype_patterns_checked.swap(true, Ordering::Relaxed) {
            return;
        }
        let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
        let dead = self.config.save_dtype.dead_patterns(&names);
        if dead.is_empty() {
            return;
        }
        eprintln!(
            "[Moonclip] save_dtype pattern(s) {} matched none of this rank's \
             {} tensors, so they cast nothing. Patterns are globs over the \
             full tensor name (e.g. '{}'); '*' matches any run of characters.",
            dead.join(", "),
            names.len(),
            names.first().copied().unwrap_or("model/weight"),
        );
    }

    /// Keep this snapshot's bytes as the base for the next delta.
    ///
    /// Called only for full snapshots, with buffers *moved* out of the
    /// incoming data as each tensor was written — they are the ones that
    /// would otherwise be dropped, so retaining them allocates nothing.
    /// Which tensors are in `tensors` is decided by [`retainable`].
    fn retain_base(&self, snap_id: Uuid, tensors: HashMap<String, Vec<u8>>) {
        *self.retained_base.lock().unwrap() = Some(RetainedBase {
            snap_id,
            tensors: Arc::new(tensors),
        });
    }

    /// Find base tensor entry + where its bytes are (fallback path for base
    /// snapshots not covered by the per-load prefetch).
    ///
    /// `whole_pack` says whether to read the base pack now or leave each
    /// tensor to a ranged read. Reading it whole is right when the caller is
    /// resolving many tensors against this base, and wrong when it wants one:
    /// `load_tensors` asks for a handful and would otherwise pull the entire
    /// base checkpoint to reconstruct a few kilobytes of it.
    fn find_base_tensor_entry_with_pack(
        &self,
        base_id: Uuid,
        tensor_name: &str,
        whole_pack: bool,
    ) -> Result<crate::tensor::BaseEntry> {
        let manifest = self.lock_manifest();
        let base_snap = manifest
            .find_snapshot(base_id)
            .ok_or_else(|| MoonclipError::NotFound(format!("Base snapshot {base_id}")))?;

        let rank_entry = base_snap.ranks.get(&self.config.rank).ok_or_else(|| {
            MoonclipError::NotFound(format!(
                "Rank {} not in base snapshot {base_id}",
                self.config.rank
            ))
        })?;

        let entry = rank_entry
            .tensors
            .iter()
            .find(|t| t.name == tensor_name)
            .ok_or_else(|| {
                MoonclipError::NotFound(format!(
                    "Tensor '{}' not in base snapshot {base_id}",
                    tensor_name
                ))
            })?
            .clone();

        let compression = base_snap.compression.clone();
        let pack_file = rank_entry.pack_file.clone();
        drop(manifest);

        let pack = match pack_file {
            Some(ref path) if whole_pack => {
                tensor::OwnedPack::Whole(Arc::new(self.storage.get(path)?))
            }
            // One tensor is read from it: a handle would be one open anyway.
            Some(path) => tensor::OwnedPack::Ranged(path.into(), None),
            None => tensor::OwnedPack::PerFile,
        };

        Ok((entry, compression, pack))
    }

    /// Re-read manifest from storage (for multi-rank sync).
    fn reload_manifest(&self) -> Result<()> {
        // The copy in memory lends its snapshots' ranks to the re-read - they
        // cannot have changed once in their own file, and a multi-rank save
        // re-reads at every step (GPU-261) - unless it is the copy a panic
        // may have left half-written, which is read whole instead. See
        // `heal_manifest`.
        let trusted = !self.manifest_stale.load(Ordering::Relaxed) && !self.manifest.is_poisoned();
        let mut m = self.lock_manifest();
        let read = crate::manifest_io::load(
            self.storage.as_ref(),
            if trusted { Some(&mut *m) } else { None },
        )?;
        // With nothing on storage to re-read, the copy in memory is all there
        // is and distrusting it further buys nothing.
        if let Some(mut read) = read {
            // The opener's policy, as at construction (`load_manifest`): the
            // re-read brings back whatever retention was last written.
            read.retention = self.config.retention.clone();
            read.lineage = self.config.lineage.clone();
            *m = read;
        }
        self.manifest_stale.store(false, Ordering::Relaxed);
        Ok(())
    }

    fn persist_manifest(&self, manifest: &mut Manifest) -> Result<()> {
        crate::manifest_io::persist(self.storage.as_ref(), manifest)
    }

    /// Apply retention policy: cap full snapshots, then cap total snapshots.
    ///
    /// Returns the snapshots it evicted. Their files are still on disk: the
    /// caller unlinks them after dropping the manifest lock, because the
    /// unlink waits for readers and that wait deadlocks under this lock. See
    /// [`Core::remove_snapshots`].
    fn apply_retention(&self, manifest: &mut Manifest) -> Result<Vec<Snapshot>> {
        // Pins set by another process with this store open, before anything
        // is chosen for removal - see `Core::sync_pins`.
        self.sync_pins(manifest)?;
        let max_full = manifest.retention.max_full_snapshots;
        let max_total = manifest.retention.effective_total_cap();
        // Pinned snapshots join the rollback-protected ones: same exemption,
        // different question - see `Manifest::protected_snapshot_ids`.
        let rollback_ids = manifest.protected_snapshot_ids();
        let mut evicted: Vec<Snapshot> = Vec::new();

        // ── With a window: by age, not by count (GPU-517) ────────────
        //
        // Everything from `window` steps before the newest on, and what it
        // needs: the oldest step older than that goes first, as in pass 2,
        // and only once nothing points at it. The counts do not apply: how
        // many saves a window holds is the cadence's, and changes.
        //
        // And the two newest fulls, wherever they are. Every newer delta is
        // read through the newest, so if it will not read the one before is
        // the only way back short of starting over (GPU-241); by age alone a
        // window with one full in it dropped the other.
        if let Some(window) = manifest.retention.window_steps {
            // The newest is never a candidate, so it holds through the loop.
            // The newest save, last in the manifest, not the largest step: a
            // rewind leaves larger steps behind - a pin, or a full a kept
            // delta is computed against (see `Core::drop_abandoned`) - and
            // measured from one of them the window evicted every step the
            // resumed run saved (GPU-530), the pinned one until it was
            // unpinned, the base for good.
            let newest = manifest
                .snapshots
                .iter()
                .rev()
                .find(|s| s.finalized)
                .map(|s| s.step);
            let oldest_kept = newest.unwrap_or(0).saturating_sub(window);
            let fallback: Vec<Uuid> = manifest
                .snapshots
                .iter()
                .rev()
                .filter(|s| s.finalized && s.base_snapshot_id.is_none())
                .take(2)
                .map(|s| s.id)
                .collect();
            let removable = |manifest: &Manifest| {
                manifest
                    .snapshots
                    .iter()
                    .find(|s| {
                        s.finalized
                            && s.step < oldest_kept
                            && !fallback.contains(&s.id)
                            && !rollback_ids.contains(&s.id)
                            && (s.base_snapshot_id.is_some()
                                || !manifest
                                    .snapshots
                                    .iter()
                                    .any(|d| d.base_snapshot_id == Some(s.id)))
                    })
                    .map(|s| s.id)
            };
            while let Some(id) = removable(manifest) {
                evicted.extend(self.remove_snapshots(manifest, &[id])?);
            }
            self.persist_manifest(manifest)?;
            return Ok(evicted);
        }

        // ── Pass 1: Cap full snapshot count ──────────────────────────
        // Loop until we're within the full-snapshot limit.
        loop {
            let full_count = manifest
                .snapshots
                .iter()
                .filter(|s| s.base_snapshot_id.is_none() && s.finalized)
                .count();

            if full_count <= max_full {
                break;
            }

            // Find oldest removable full snapshot: not a rollback, and not the
            // newest step's group. With the older fulls pinned, the oldest
            // unprotected full was the one just saved, and a pin cost the run
            // its newest checkpoint; pass 2 never takes the newest either.
            let newest = manifest.snapshots.iter().rev().find(|s| s.finalized);
            let newest_group = newest.map(|s| s.base_snapshot_id.unwrap_or(s.id));
            let oldest_removable = manifest
                .snapshots
                .iter()
                .find(|s| {
                    s.base_snapshot_id.is_none()
                        && s.finalized
                        && !rollback_ids.contains(&s.id)
                        && Some(s.id) != newest_group
                })
                .map(|s| s.id);

            match oldest_removable {
                Some(oldest_id) => {
                    evicted.extend(self.remove_snapshot_group(manifest, oldest_id)?)
                }
                None => break, // All remaining are rollback-protected
            }
        }

        // ── Pass 2: Cap total snapshot count ─────────────────────────
        //
        // Oldest *removable* snapshot first, one at a time, where removable
        // means nothing is left pointing at it: a delta is always a leaf, a
        // full only once its deltas are gone.
        //
        // Removing whole groups here is what the cap used to do, and it is
        // catastrophic in the configuration that matters: every delta is
        // computed against the last full, so an ordinary run is a single group
        // thousands of steps long. Dropping "the oldest group" to get under the
        // cap then deletes the base and every delta hanging off it - the entire
        // history, not its oldest slice. Measured: three snapshots with
        // `max_total_snapshots: 2` left **zero**, and `keep_last` is exactly
        // this knob.
        //
        // What replaced it, "oldest delta first", was wrong the other way: it
        // looked at the kind before the age. With a cap of one the only delta
        // is the newest step, and with a second full in the store
        // (`[old full, new full, delta]`) the delta is still the newest - so
        // it removed the one checkpoint a resume would take, and did it again
        // on every save after. Seen on 2026-09-21: `keep_last: 1` left the
        // run's *first* checkpoint (GPU-136).
        //
        // So age decides, dependencies constrain, and the newest step is never
        // a candidate: if the cap cannot be met without it, the store stays
        // over the cap rather than losing it. The oldest surviving step may be
        // a full older than the cap suggests, because a delta still needs it;
        // that is the honest answer rather than an unreadable checkpoint.
        loop {
            let finalized: Vec<&Snapshot> =
                manifest.snapshots.iter().filter(|s| s.finalized).collect();
            if finalized.len() <= max_total {
                break;
            }
            let Some(newest) = finalized.last().map(|s| s.id) else {
                break;
            };

            let candidate = finalized
                .iter()
                .find(|s| {
                    s.id != newest
                        && !rollback_ids.contains(&s.id)
                        && (s.base_snapshot_id.is_some()
                            || !manifest
                                .snapshots
                                .iter()
                                .any(|d| d.base_snapshot_id == Some(s.id)))
                })
                .map(|s| s.id);

            match candidate {
                Some(id) => evicted.extend(self.remove_snapshots(manifest, &[id])?),
                None => break,
            }
        }

        self.persist_manifest(manifest)?;
        Ok(evicted)
    }

    /// Remove a full snapshot and all its dependent deltas.
    fn remove_snapshot_group(
        &self,
        manifest: &mut Manifest,
        full_id: Uuid,
    ) -> Result<Vec<Snapshot>> {
        let to_remove: Vec<Uuid> = manifest
            .snapshots
            .iter()
            .filter(|s| s.id == full_id || s.base_snapshot_id == Some(full_id))
            .map(|s| s.id)
            .collect();
        self.remove_snapshots(manifest, &to_remove)
    }

    /// Drop the history a save of `step` leaves behind: every finalised
    /// snapshot at `step` or later (GPU-530). Persisted, and handed back for
    /// the caller to unlink once the lock is gone, as retention's are.
    ///
    /// A run resumed from an earlier step saves steps the store already has
    /// newer than. Left in place, that abandoned future was the newest the
    /// window measured from, so each save after the resume was evicted by
    /// its own retention pass, and `load_latest` went back to the abandoned
    /// step. Dropped, the manifest is again in step order, which is what
    /// retention, `last_full_snapshot` and the rollback ids assume.
    ///
    /// A pinned snapshot stays - someone holds it on purpose, a fork reading
    /// it - and so does a full that a kept snapshot is computed against.
    /// Unfinalised ones are not judged here: another rank may be writing one.
    ///
    /// A full merge already under way over the abandoned history finds,
    /// before it publishes, that what it folded is gone, and stands down
    /// (GPU-603).
    fn drop_abandoned(&self, manifest: &mut Manifest, step: u64) -> Result<Vec<Snapshot>> {
        self.sync_pins(manifest)?;
        let mut abandoned: Vec<Uuid> = manifest
            .snapshots
            .iter()
            .filter(|s| s.finalized && !s.pinned && s.step >= step)
            .map(|s| s.id)
            .collect();
        let bases: Vec<Uuid> = manifest
            .snapshots
            .iter()
            .filter(|s| !abandoned.contains(&s.id))
            .filter_map(|s| s.base_snapshot_id)
            .collect();
        abandoned.retain(|id| !bases.contains(id));
        if abandoned.is_empty() {
            return Ok(Vec::new());
        }
        // Published before anything is unlinked, and the old list put back if
        // that fails, as the merger does: the manifest must never name files
        // that are gone, nor stop naming files that are not.
        let previous = manifest.snapshots.clone();
        let dropped = self.remove_snapshots(manifest, &abandoned)?;
        if let Err(e) = self.persist_manifest(manifest) {
            manifest.snapshots = previous;
            return Err(e);
        }
        Ok(dropped)
    }

    /// Drop these snapshots from the manifest and hand their descriptions back
    /// for the caller to unlink.
    ///
    /// The caller owns the question of what is safe to remove: a delta can go
    /// on its own, a full only with everything computed against it.
    ///
    /// **It does not delete.** This runs with the manifest lock held, and the
    /// unlink has to wait for readers — a wait that cannot happen under that
    /// lock, because `load_in_pool` reacquires it while pinned and the two
    /// would deadlock. So the files go back to the caller, which unlinks them
    /// through `merger::unlink_snapshots` once the lock is gone. Same rule as
    /// the merger, for the same reason: retention evicting a snapshot out from
    /// under a load that is reading it is the same failure as a merge doing
    /// it.
    fn remove_snapshots(
        &self,
        manifest: &mut Manifest,
        to_remove: &[Uuid],
    ) -> Result<Vec<Snapshot>> {
        let evicted: Vec<Snapshot> = manifest
            .snapshots
            .iter()
            .filter(|s| to_remove.contains(&s.id))
            .cloned()
            .collect();

        manifest.snapshots.retain(|s| !to_remove.contains(&s.id));
        Ok(evicted)
    }
}

/// One tensor as the manifest describes it. See [`SnapshotDescription`].
#[derive(Debug, Clone)]
pub struct TensorDescription {
    pub name: String,
    pub shape: Vec<usize>,
    /// The dtype a load hands back: the tensor's original one when
    /// `save_dtype` cast it on the way down, otherwise what is on disk.
    pub dtype: String,
    /// The dtype actually stored. Differs from `dtype` only under a cast.
    pub stored_dtype: String,
    pub storage: TensorStorage,
    /// For an `Alias`, the tensor in this same snapshot holding the bytes.
    pub alias_of: Option<String>,
    pub raw_size: u64,
    /// Bytes on disk. Zero for `Skipped` and `Alias`, which store none — the
    /// honest answer to "what does this snapshot cost", and not the same
    /// question as "how big is this tensor", which is `raw_size`.
    pub compressed_size: u64,
    /// xxHash3-128 of the tensor's raw bytes, as the manifest records it: the
    /// value skip detection compares. The same whether the tensor was stored
    /// whole, as a delta, skipped or aliased, because it hashes what the
    /// tensor holds rather than how it was written. Not cryptographic.
    ///
    /// Exposed so a caller can identify a snapshot's content without reading
    /// `manifest.json` itself, which on Windows is not a safe thing to do while
    /// the writer may be renaming a new manifest over it.
    pub hash_raw: String,
}

/// What a snapshot holds, without any of its bytes. See [`Coordinator::describe`].
#[derive(Debug, Clone)]
pub struct SnapshotDescription {
    pub id: Uuid,
    pub step: u64,
    pub created_at: DateTime<Utc>,
    pub is_delta: bool,
    pub base_snapshot_id: Option<Uuid>,
    pub metadata: HashMap<String, String>,
    /// The rank these tensors belong to — this coordinator's own.
    pub rank: u32,
    /// How many ranks wrote into this snapshot.
    pub ranks: u32,
    pub tensors: Vec<TensorDescription>,
}

/// Public snapshot info returned by list_snapshots.
#[derive(Debug, Clone)]
pub struct SnapshotInfo {
    pub id: Uuid,
    pub step: u64,
    pub is_delta: bool,
    pub metadata: HashMap<String, String>,
    pub total_compressed: u64,
    pub total_raw: u64,
    pub skipped_tensors: usize,
    pub delta_tensors: usize,
    pub full_tensors: usize,
    pub ranks: u32,
}

