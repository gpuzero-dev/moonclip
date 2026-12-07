use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use uuid::Uuid;

use crate::error::{Result, MoonclipError};
use crate::manifest::Snapshot;
use crate::manifest_io;
use crate::storage::StorageBackend;

/// Keys that have been deleted locally and are still on the remote.
///
/// Retention and the merger delete their files as soon as nothing can reach
/// them, and until 0.0.6 that stopped at the local disk: the bucket kept every
/// pack the run ever wrote, so `keep_last: 3` bounded the SSD and nothing at
/// all bounded the object store. A long run's remote cost grew with its
/// length, which is exactly what retention exists to prevent.
///
/// Deletions are queued rather than sent immediately, for the same reason
/// uploads are batched: they happen on the save path, and a round trip to S3
/// there is paid by the training loop. The syncer drains this on its next
/// pass.
///
/// **Only keys this process deleted.** The obvious alternative — list the
/// remote, delete whatever is not local — is a foot-gun with the safety off:
/// point a fresh machine with an empty checkpoint directory at an existing
/// bucket and it erases the backup it was meant to restore from.
///
/// **A queue nobody drains has to refuse work.** Only the syncer thread drains
/// this, so with no remote configured — the default — every retention eviction
/// and every merge appended a key that was never read and never freed. That is
/// unbounded growth in a process whose whole purpose is to run for weeks, so a
/// registry built by [`PendingDeletes::disabled`] drops pushes on the floor.
pub struct PendingDeletes {
    keys: Mutex<Vec<String>>,
    /// Whether anything will ever drain `keys`. False when the coordinator has
    /// no remote, in which case there is no remote copy to delete either.
    collecting: bool,
}

impl Default for PendingDeletes {
    fn default() -> Self {
        PendingDeletes {
            keys: Mutex::new(Vec::new()),
            collecting: true,
        }
    }
}

impl PendingDeletes {
    /// A registry for a coordinator with no remote: `push` is a no-op.
    pub fn disabled() -> Self {
        PendingDeletes {
            keys: Mutex::new(Vec::new()),
            collecting: false,
        }
    }

    pub fn push(&self, key: impl Into<String>) {
        if !self.collecting {
            return;
        }
        self.keys.lock().unwrap().push(key.into());
    }

    fn drain(&self) -> Vec<String> {
        std::mem::take(&mut *self.keys.lock().unwrap())
    }

    /// Put back keys taken by [`PendingDeletes::drain`] that must wait: the
    /// manifest last uploaded still names them (GPU-422).
    fn restore(&self, keys: Vec<String>) {
        if keys.is_empty() {
            return;
        }
        self.keys.lock().unwrap().extend(keys);
    }
}

/// Configuration for batched remote sync.
#[derive(Debug, Clone)]
pub struct RemoteSyncConfig {
    /// Sync to remote every N save operations. Default 100.
    ///
    /// Zero disables the periodic sync, leaving `sync_now()` as the only way
    /// data reaches the remote — the same meaning `merge_stride` and
    /// `compression_level` give to zero.
    pub sync_every_n_saves: u64,
}

impl Default for RemoteSyncConfig {
    fn default() -> Self {
        RemoteSyncConfig {
            sync_every_n_saves: 100,
        }
    }
}

/// How many files a sync copies at once (GPU-235).
///
/// One at a time, a store's sync was the bucket's latency times its files:
/// measured on 2026-10-18 from a RunPod node to R2, about 0.2 s a request and
/// 2.5 MB/s on the one connection, so a toy run of 600 steps spent three and a
/// half minutes closing and two and a half restoring, on a rented GPU. Several
/// transfers overlap both the waits and the streams.
pub(crate) const TRANSFERS: usize = 8;

/// The most bytes a sync holds in memory across the files it is copying.
///
/// A small file is read whole before it is written, and eight of them at once
/// share this. A file larger than [`COPY_PIECE`] is copied a piece at a time
/// and counts as [`STREAMED_HOLD`]; one of a size the listing did not give is
/// read whole, so it counts as all of this and is copied alone.
pub(crate) const IN_FLIGHT_BYTES: u64 = 1 << 30;

/// A file larger than this is read and written a piece of this size at a time
/// (GPU-610). It used to be read whole: a pack is one rank's whole checkpoint,
/// ten gigabytes on a node of thirty-two that may already hold a base of that
/// size for the next delta, and the copy took it close to an OOM kill.
const COPY_PIECE: usize = if cfg!(test) { 64 << 10 } else { 16 << 20 };

/// What a streamed copy holds at once: the piece being read, the part being
/// filled and the parts going up, which on S3 is
/// `s3::PART_UPLOADS` of them.
const STREAMED_HOLD: u64 = 128 << 20;

/// The one file that must never reach a destination ahead of the data it
/// names.
///
/// Everything else in a store is immutable and UUID-named, so its arrival
/// order carries no meaning. The manifest is rewritten on every save and is
/// the only file whose arrival changes what the destination claims to hold.
const MANIFEST: &str = "manifest.json";

/// Below this, what the last sync still has to send is not worth a line: it
/// goes up in seconds on any link (GPU-578).
const PENDING_WORTH_SAYING: u64 = 256 << 20;

/// A checkpoint upload under way for less than this when the last sync is
/// asked for is not worth a line either.
const WAIT_WORTH_SAYING: Duration = Duration::from_secs(10);

enum SyncCommand {
    /// The periodic sync: a point the remote can resume from (GPU-422). See
    /// [`sync_checkpoint`].
    Checkpoint,
    /// Sync all files under the given prefix to remote.
    SyncPrefix {
        /// A sync that went well is logged only at debug, whoever asked
        /// for it ([`verbose_logging`], GPU-309).
        prefix: String,
    },
    /// Force sync everything, reporting the outcome back to the caller.
    SyncAll(mpsc::Sender<Option<String>>),
    /// Shutdown.
    Shutdown,
}

/// Background thread that syncs files from local to remote storage.
///
/// The pattern: local SSD is always the primary (fast writes, page-aligned).
/// Remote (S3/GCS) is the durable backup. The syncer copies new files
/// to remote in batches, reducing API calls and bandwidth spikes.
pub struct RemoteSyncer {
    // Mutex-wrapped so RemoteSyncer is Sync (mpsc::Sender is Send but not
    // Sync); the coordinator shares it with the background save thread.
    sender: Option<std::sync::Mutex<mpsc::Sender<SyncCommand>>>,
    handle: Option<thread::JoinHandle<()>>,
    save_counter: std::sync::atomic::AtomicU64,
    sync_every: u64,
    /// Raised when the worker loop leaves by any route other than the
    /// `Shutdown` command. See [`RemoteSyncer::is_dead`].
    dead: Arc<std::sync::atomic::AtomicBool>,
    /// The steps the remote's manifest names, as this process last put it
    /// up; None before the first. See [`RemoteSyncer::remote_steps`].
    remote_steps: Arc<Mutex<Option<Vec<u64>>>>,
    /// How long the checkpoint syncs take. See [`RemoteSyncer::upload_time`].
    upload: Arc<Mutex<UploadClock>>,
}

/// When the checkpoint sync under way started, and how long the last one
/// took (GPU-517).
///
/// And how fast the link is, against how often a checkpoint is asked for
/// (GPU-578): on 2026-12-04 a node sent 9.3 GiB checkpoints at ~9.5 MB/s, 17
/// minutes each, one every 11 minutes. The bucket fell further behind at
/// every one, a stop then sat idle on a paid GPU sending the queue, and
/// nothing said so.
#[derive(Debug, Default)]
struct UploadClock {
    started: Option<Instant>,
    last: Option<Duration>,
    /// When the last checkpoint sync was asked for, and the time between the
    /// last two asks: how long the bucket has for each checkpoint.
    asked: Option<Instant>,
    between: Option<Duration>,
    /// Bytes a second the last checkpoint sync that sent something went at.
    rate: Option<f64>,
    /// Whether the bucket has been said to fall behind: once a run is
    /// enough, and a line at every checkpoint would bury the job's own.
    warned: bool,
}

impl RemoteSyncer {
    /// Create a new remote syncer.
    ///
    /// `local` — the local storage (source)
    /// `remote` — the remote storage (destination)  
    /// `config` — sync frequency configuration
    pub fn new(
        local: Arc<dyn StorageBackend>,
        remote: Arc<dyn StorageBackend>,
        config: RemoteSyncConfig,
        deletes: Arc<PendingDeletes>,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        let sync_every = config.sync_every_n_saves;
        let dead = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let dead_worker = Arc::clone(&dead);
        let remote_steps = Arc::new(Mutex::new(None));
        let remote_steps_worker = Arc::clone(&remote_steps);
        let upload = Arc::new(Mutex::new(UploadClock::default()));
        let upload_worker = Arc::clone(&upload);

        let handle = thread::Builder::new()
            .name("moonclip-remote-sync".into())
            .spawn(move || {
                let mut life = crate::merger::ThreadLife::new(dead_worker);
                for cmd in rx {
                    match cmd {
                        SyncCommand::SyncPrefix { prefix } => {
                            // Caught for the same reason the saver and the
                            // merger catch: a panic here killed this thread,
                            // the receiver dropped, and `notify_save` went on
                            // succeeding at nothing. For a durability feature
                            // that is the worst failure available — the run
                            // believes it has remote backups and does not, and
                            // finds out when the machine dies and a resume is
                            // attempted.
                            //
                            // No deletes here (GPU-422): a prefix is a file a
                            // caller wrote beside the checkpoints - Ravex's
                            // metrics every 15 s - and deleting from the
                            // remote is only safe next to the upload of a
                            // manifest, which says what must stay.
                            let outcome = catch_unwind(AssertUnwindSafe(|| {
                                sync_prefix(&local, &remote, &prefix)
                            }));
                            match outcome {
                                Ok(Ok(copied)) => copied.log(&prefix),
                                Ok(Err(e)) => {
                                    eprintln!("[Moonclip sync] Error syncing '{}': {}", prefix, e)
                                }
                                Err(panic) => eprintln!(
                                    "[Moonclip sync] Syncing '{}' panicked: {}",
                                    prefix,
                                    crate::error::panic_message(&*panic)
                                ),
                            }
                        }
                        SyncCommand::Checkpoint => {
                            let started = Instant::now();
                            upload_worker.lock().unwrap().started = Some(started);
                            let outcome = catch_unwind(AssertUnwindSafe(|| {
                                sync_checkpoint(&local, &remote, &deletes, &remote_steps_worker)
                            }));
                            {
                                let took = started.elapsed();
                                let sent = match &outcome {
                                    Ok(Ok(copied)) => copied.bytes,
                                    _ => 0,
                                };
                                let mut clock = upload_worker.lock().unwrap();
                                clock.started = None;
                                clock.last = Some(took);
                                if sent > 0 && !took.is_zero() {
                                    clock.rate = Some(sent as f64 / took.as_secs_f64());
                                }
                                if !clock.warned {
                                    let held = remote_steps_worker
                                        .lock()
                                        .unwrap()
                                        .as_ref()
                                        .and_then(|steps| steps.iter().max().copied());
                                    if let Some(line) = falling_behind(took, sent, clock.between, held) {
                                        clock.warned = true;
                                        eprintln!("{line}");
                                    }
                                }
                            }
                            match outcome {
                                Ok(Ok(copied)) => copied.log("snapshots"),
                                Ok(Err(e)) => {
                                    eprintln!("[Moonclip sync] Error syncing a checkpoint: {}", e)
                                }
                                Err(panic) => eprintln!(
                                    "[Moonclip sync] Syncing a checkpoint panicked: {}",
                                    crate::error::panic_message(&*panic)
                                ),
                            }
                        }
                        SyncCommand::SyncAll(reply) => {
                            // The caller is blocked on `reply` and wants the
                            // outcome, so a panic becomes that outcome rather
                            // than a dropped sender the caller has to infer
                            // something from.
                            let rate = upload_worker.lock().unwrap().rate;
                            let began = Instant::now();
                            let listed = list_both(&local, &remote);
                            let announced =
                                listed.as_ref().is_some_and(|listed| announce_pending(listed, rate));
                            let outcome = catch_unwind(AssertUnwindSafe(|| {
                                sync_all(&local, &remote, &deletes, &remote_steps_worker, listed)
                            }));
                            if announced && matches!(outcome, Ok(Ok(()))) {
                                eprintln!(
                                    "[Moonclip sync] The bucket has the whole store, after {}.",
                                    clock_time(began.elapsed())
                                );
                            }
                            let outcome = match outcome {
                                Ok(Ok(())) => None,
                                Ok(Err(e)) => Some(e.to_string()),
                                Err(panic) => Some(format!(
                                    "sync thread panicked: {}",
                                    crate::error::panic_message(&*panic)
                                )),
                            };
                            let _ = reply.send(outcome);
                        }
                        SyncCommand::Shutdown => {
                            life.shutting_down();
                            break;
                        }
                    }
                }
            })
            .expect("Failed to spawn remote sync thread");

        RemoteSyncer {
            sender: Some(std::sync::Mutex::new(tx)),
            handle: Some(handle),
            save_counter: std::sync::atomic::AtomicU64::new(0),
            sync_every,
            dead,
            remote_steps,
            upload,
        }
    }

    /// How long the bucket took over the last checkpoint sync, or has taken
    /// so far over the one under way, which is the longer; None before the
    /// first (GPU-517). Against a window's wall clock it says whether the
    /// link carries what the window wrote: [`crate::cadence`] reads it.
    pub fn upload_time(&self) -> Option<Duration> {
        let clock = self.upload.lock().unwrap();
        let going = clock.started.map(|started| started.elapsed());
        match (going, clock.last) {
            (Some(going), Some(last)) => Some(going.max(last)),
            (going, last) => going.or(last),
        }
    }

    /// Queue a checkpoint sync now, whatever the count of saves: a store
    /// with a window syncs at each checkpoint (GPU-517). Returns at once.
    pub fn checkpoint(&self) {
        self.asked();
        if let Some(ref tx) = self.sender {
            if tx.lock().unwrap().send(SyncCommand::Checkpoint).is_err() {
                self.dead.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// A checkpoint sync is being asked for: the time since the last ask is
    /// how long the bucket has for each one (GPU-578).
    fn asked(&self) {
        let now = Instant::now();
        let mut clock = self.upload.lock().unwrap();
        if let Some(before) = clock.asked.replace(now) {
            clock.between = Some(now.saturating_duration_since(before));
        }
    }

    /// Whether the bucket has been said to fall behind the checkpoints.
    #[cfg(test)]
    pub(crate) fn warned(&self) -> bool {
        self.upload.lock().unwrap().warned
    }

    /// The newest step a resume from the remote would find: the newest the
    /// manifest this process last put up names, or `None` before the first
    /// (GPU-418). Against the step being saved it says how far behind the
    /// saves the remote is - whether the link keeps up with what is written,
    /// which nothing on the save path can see.
    pub fn remote_step(&self) -> Option<u64> {
        self.remote_steps().and_then(|steps| steps.into_iter().max())
    }

    /// Every step a resume or a fork from the remote can start at: the steps
    /// the manifest this process last put up names, or `None` before the
    /// first (GPU-422). The ones on the local disk can be many more - a
    /// window of deltas the link has not carried - and a list of checkpoints
    /// offered from those named points the remote did not have.
    pub fn remote_steps(&self) -> Option<Vec<u64>> {
        self.remote_steps.lock().unwrap().clone()
    }

    /// Whether the worker thread is gone while it was still meant to be
    /// running. Permanent once true: nothing restarts it.
    pub(crate) fn is_dead(&self) -> bool {
        self.dead.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Notify the syncer that a save happened.
    /// Triggers a sync if the counter reaches `sync_every_n_saves`.
    pub fn notify_save(&self) {
        // Zero means no periodic sync. Reaching the modulo with it would
        // panic, and `notify_save` runs on the thread that just finished a
        // save — so that panic costs the training run, not a sync.
        if self.sync_every == 0 {
            return;
        }

        let count = self
            .save_counter
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;

        if count.is_multiple_of(self.sync_every) {
            self.asked();
            if let Some(ref tx) = self.sender {
                let tx = tx.lock().unwrap();
                // A point the remote can resume from, and its manifest
                // (GPU-422). Logged at debug only, like every sync that went
                // well (GPU-309): at a sync every hundred steps the line was a
                // job log's most frequent, and Ravex says where the run's
                // checkpoints are on its own.
                let sent = tx.send(SyncCommand::Checkpoint);
                // A failed send means the receiver is gone, which means the
                // worker is. Recorded rather than discarded: this call is on
                // the save path and cannot fail loudly, but a syncer that is
                // no longer there has to be visible to the next `flush`.
                if sent.is_err() {
                    self.dead.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }

    /// Queue the upload of everything under `prefix`, and return at once.
    ///
    /// For files a caller writes into the store directory beside the
    /// checkpoints, which the periodic sync never looks at: it walks
    /// `snapshots/` and the manifest and nothing else. Ravex writes its metrics
    /// there, and a dashboard reading the bucket needs them while the run is
    /// still going, not when it ends.
    ///
    /// Pass the narrowest path that covers what changed. A file already on the
    /// remote is skipped by name, found in one listing of the prefix there, so
    /// a prefix over a directory that keeps growing lists all of it, every
    /// call. The same rule makes it right only for files that are never
    /// rewritten after they appear, like Ravex's metrics chunks.
    ///
    /// A file at the top of the store, named by its own path
    /// (`status.json`), is the exception: it is copied every time, whether
    /// the remote has it or not. That is how a file that is rewritten goes up,
    /// as Ravex's `status.json` does at every checkpoint, and it costs one PUT
    /// and no listing.
    ///
    /// Runs on the syncer's own thread, in order with the periodic syncs and
    /// `sync_now`. A failure is logged there, as the periodic one's is. An
    /// `Err` here means only that the syncer is gone.
    ///
    /// A sync that went well says nothing, unless `MOONCLIP_LOG=debug`. Ravex
    /// calls this for every metrics chunk, every 15 s, and a line for each was
    /// 240 lines an hour of "Copied 1 files" burying the job's own (GPU-208).
    pub fn sync_prefix(&self, prefix: &str) -> Result<()> {
        let Some(ref tx) = self.sender else {
            return Ok(());
        };
        if tx
            .lock()
            .unwrap()
            .send(SyncCommand::SyncPrefix {
                prefix: prefix.to_string(),
            })
            .is_err()
        {
            self.dead.store(true, std::sync::atomic::Ordering::Relaxed);
            return Err(MoonclipError::Storage(
                "Remote sync thread is gone; nothing was queued".into(),
            ));
        }
        Ok(())
    }

    /// Force an immediate sync of everything, and wait for it.
    ///
    /// This blocks and returns the outcome, unlike the periodic sync that
    /// `notify_save` triggers. It has to: the whole proposition is that a
    /// checkpoint outlives the machine, and a caller that cannot find out its
    /// data never reached the remote has no way to act on it. Callers reach
    /// this at the end of a run, where waiting is what they wanted anyway.
    pub fn sync_now(&self) -> Result<()> {
        let Some(ref tx) = self.sender else {
            return Ok(()); // already shut down; nothing left to push
        };

        // The last sync runs after the checkpoint upload under way, on the
        // same thread, and the wait is otherwise a silent idle node (GPU-578).
        let going = self.upload.lock().unwrap().started.map(|since| since.elapsed());
        if let Some(going) = going.filter(|going| *going >= WAIT_WORTH_SAYING) {
            eprintln!(
                "[Moonclip sync] Waiting for the checkpoint upload under way ({} so far) \
                 before the last sync to the bucket.",
                clock_time(going)
            );
        }

        let (reply_tx, reply_rx) = mpsc::channel();
        if tx
            .lock()
            .unwrap()
            .send(SyncCommand::SyncAll(reply_tx))
            .is_err()
        {
            self.dead.store(true, std::sync::atomic::Ordering::Relaxed);
            return Err(MoonclipError::Storage(
                "Remote sync thread is gone; nothing was synced".into(),
            ));
        }

        match reply_rx.recv() {
            Ok(None) => Ok(()),
            Ok(Some(e)) => Err(MoonclipError::Storage(format!("Remote sync failed: {e}"))),
            Err(_) => {
                self.dead.store(true, std::sync::atomic::Ordering::Relaxed);
                Err(MoonclipError::Storage(
                    "Remote sync thread stopped before reporting; data may not have \
                     reached the remote"
                        .into(),
                ))
            }
        }
    }

    /// Shutdown the syncer thread.
    pub fn shutdown(&mut self) {
        if let Some(ref tx) = self.sender {
            let _ = tx.lock().unwrap().send(SyncCommand::Shutdown);
        }
        self.sender.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RemoteSyncer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Delete, on the remote, what has already been deleted locally.
///
/// Failures are logged rather than returned: a sync that *failed to upload*
/// is a checkpoint at risk and must be reported, while a sync that failed to
/// tidy up is a bill, and reporting them the same way would teach callers to
/// ignore both. But they are not dropped (GPU-477): the keys go back to
/// wait, and the next pass asks again. Dropped, one bad minute of the
/// remote's left every object it was asked to delete in the bucket for as
/// long as the bucket, with nothing that would ever name them again.
fn apply_deletes(remote: &Arc<dyn StorageBackend>, deletes: &Arc<PendingDeletes>) {
    deletes.restore(delete_all(remote, deletes.drain()));
}

/// Delete `keys` from the remote, several at once; the ones that could not
/// be deleted.
fn delete_all(remote: &Arc<dyn StorageBackend>, keys: Vec<String>) -> Vec<String> {
    if keys.is_empty() {
        return Vec::new();
    }
    // Several at once, as the copies go (GPU-235): one at a time they were
    // what was left of a close once the copies overlapped, 377 requests of
    // 528 on the bench, a delta per step being a delete per step. A delete
    // holds no bytes, so no budget.
    let next = AtomicUsize::new(0);
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let work = || {
        while let Some(key) = keys.get(next.fetch_add(1, Ordering::Relaxed)) {
            if remote.delete(key).is_err() {
                failures.lock().unwrap().push(key.clone());
            }
        }
    };
    let workers = TRANSFERS.min(keys.len());
    if workers == 1 {
        work();
    } else {
        thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(work);
            }
        });
    }
    let failed = failures.into_inner().unwrap();
    if !failed.is_empty() {
        eprintln!(
            "[Moonclip sync] {} of {} deleted checkpoints could not be removed from the remote;              they are asked for again at the next sync",
            failed.len(),
            keys.len()
        );
    }
    failed
}

/// The data files of `snapshot`: its packs, and any tensor kept in a file of
/// its own. Not the file of its ranks, which [`manifest_io::persist`] writes
/// with the manifest.
fn data_files(snapshot: &Snapshot) -> Vec<String> {
    let mut files = Vec::new();
    for entry in snapshot.ranks.values() {
        files.extend(entry.pack_file.iter().cloned());
        files.extend(entry.tensors.iter().filter_map(|t| t.filename.clone()));
    }
    files
}

/// The periodic sync: put on the remote a point a resume can start from, and
/// a manifest that names nothing else (GPU-422).
///
/// It was two walks, the snapshots then the manifest, each of the store as it
/// was when the walk began. With a delta at every step they fell apart once
/// the remote was slower than the saves: on 2026-11-14 a node wrote 19 MB a
/// step at fourteen steps a second, about 270 MB/s, to R2 that takes a few
/// tens. A walk copied what it had listed, by then a thousand steps old; the
/// deletes the window had queued meanwhile then took all of it off the
/// remote; and the manifest went up naming the window of that moment, which
/// had never been copied. Seventeen minutes of training left a bucket with no
/// checkpoint in it, and the resume started from nothing.
///
/// So the local manifest is read once, and its newest finalised snapshot and
/// the full it stands on go up first, alone: the point a resume needs, and
/// the manifest right after it. The rest of the window follows, newest
/// first, as far as it is still there - a file the window deleted while this
/// ran is skipped, as before - and the manifest again. Each time the manifest
/// put on the remote is that one, **kept to the snapshots the remote holds**,
/// and a delta whose base it does not hold goes with its base. The deletes the
/// window queued are sent only for what that manifest does not name; the rest
/// wait for a later sync. So the remote moves from one whole point to the
/// next, never through a manifest naming what it lacks: a run that saves
/// faster than its bucket takes keeps fewer steps there, not none.
///
/// A sync with nothing whole to show - no finalised snapshot, or none whose
/// files all made it - leaves the remote's manifest as it was.
fn sync_checkpoint(
    local: &Arc<dyn StorageBackend>,
    remote: &Arc<dyn StorageBackend>,
    deletes: &Arc<PendingDeletes>,
    remote_steps: &Mutex<Option<Vec<u64>>>,
) -> Result<Copied> {
    sync_checkpoint_listed(local, remote, deletes, remote_steps, None)
}

/// [`sync_checkpoint`], starting from `listed` when the caller has just
/// listed both stores whole: `sync_all` does, to say what the bucket lacks,
/// and listing the snapshots of each again a moment later was one request to
/// the bucket more for the same answer (GPU-614). Only the first listing:
/// after each round the remote is asked again, because what it holds then is
/// what the manifest may name.
fn sync_checkpoint_listed(
    local: &Arc<dyn StorageBackend>,
    remote: &Arc<dyn StorageBackend>,
    deletes: &Arc<PendingDeletes>,
    remote_steps: &Mutex<Option<Vec<u64>>>,
    listed: Option<Listing>,
) -> Result<Copied> {
    // A view whose newest snapshot was left out is no view of the point
    // (GPU-567): a merge or a rewind removed its files while this read
    // the manifest, and what is left names an older one. Read again - the
    // writer is done by then - and if the newest still is not there, put
    // nothing up: the remote stays on its point until the next sync.
    let mut tries = 0;
    let manifest = loop {
        let Some((manifest, newest_left_out)) = manifest_io::load_view(local.as_ref())? else {
            return Ok(Copied::default());
        };
        if !newest_left_out {
            break manifest;
        }
        tries += 1;
        if tries == 3 {
            return Ok(Copied::default());
        }
    };
    let finalized: Vec<&Snapshot> = manifest.snapshots.iter().filter(|s| s.finalized).collect();
    let by_id: HashMap<Uuid, &Snapshot> = finalized.iter().map(|s| (s.id, *s)).collect();

    // The resume point - the newest and the full it stands on - then the rest
    // of the window, newest first.
    let mut point: Vec<Uuid> = Vec::new();
    if let Some(newest) = finalized.last() {
        point.push(newest.id);
        if let Some(base) = newest.base_snapshot_id {
            point.push(base);
        }
    }
    let rest: Vec<Uuid> = finalized
        .iter()
        .rev()
        .map(|s| s.id)
        .filter(|id| !point.contains(id))
        .collect();

    let (files, mut there) = match listed {
        Some((files, there)) => (files, there),
        None => (
            local.list_sized("snapshots")?,
            remote.list("snapshots")?.into_iter().collect(),
        ),
    };
    let sizes: HashMap<String, u64> = files
        .into_iter()
        .filter(|(file, _)| file.starts_with("snapshots"))
        .filter_map(|(file, size)| size.map(|size| (file, size)))
        .collect();
    there.retain(|file| file.starts_with("snapshots"));
    let mut copied = Copied::default();

    // In two goes, each followed by the manifest of what the remote then
    // holds. The point alone first: copied together with the window, the
    // transfers shared the link and the manifest waited for all of it - on a
    // link of a few MB/s, minutes in which the remote had nothing to resume
    // from.
    for (round, ids) in [&point, &rest].into_iter().enumerate() {
        let mut wanted: Vec<(String, Option<u64>)> = Vec::new();
        for id in ids {
            let Some(snapshot) = by_id.get(id) else {
                continue;
            };
            // The snapshot's ranks file goes with its packs, among the copies
            // that run side by side (GPU-422): left to the manifest's
            // `persist`, the window's were written one at a time after the
            // copies - ~80 requests, ~45 s from a vast.ai node to R2 on
            // 2026-11-16, while the sync thread held up the metrics and every
            // later sync. Only when this disk has it: one not written here
            // yet is still `persist`'s to write.
            let ranks = manifest_io::ranks_path(*id);
            let ranks = sizes.contains_key(&ranks).then_some(ranks);
            for file in data_files(snapshot).into_iter().chain(ranks) {
                if there.contains(&file) {
                    copied.skipped += 1;
                } else if !wanted.iter().any(|(listed, _)| *listed == file) {
                    let size = sizes.get(&file).copied();
                    wanted.push((file, size));
                }
            }
        }
        // The point's manifest goes up even with nothing to copy: the newest
        // may already be there from the last sync. The window's only when it
        // brought something.
        if round > 0 && wanted.is_empty() {
            continue;
        }
        let (synced, vanished) = copy_files(local, remote, &wanted, TRANSFERS, IN_FLIGHT_BYTES)?;
        copied.bytes += wanted.iter().filter_map(|(_, size)| *size).sum::<u64>();
        copied.synced += synced;
        copied.vanished += vanished;
        // What the remote holds now, asked of the remote: a copy that did not
        // make it is one the manifest must not name.
        there = remote.list("snapshots")?.into_iter().collect();
        // Nor one of what is older than the point, when the point did not
        // make it (GPU-567): a rewind dropped it or a merge folded it while it
        // was being copied, or the copy itself failed. A manifest of what else
        // is whole names an older point than the one the remote has, and its
        // deletes take that one away - seen as a resume from two points back.
        // Nothing goes up; the remote stays on its last point, and the next
        // sync, from a fresh view, tries again. Asked of the files, not of
        // save times, so no clock on another machine can hold a run back.
        let point_whole = point
            .iter()
            .filter_map(|id| by_id.get(id))
            .all(|s| data_files(s).iter().all(|file| there.contains(file)));
        if round == 0 && !point_whole {
            return Ok(copied);
        }
        if let Some(steps) = put_up(&manifest, &there, remote, deletes)? {
            *remote_steps.lock().unwrap() = Some(steps);
        }
    }
    Ok(copied)
}

/// Put on the remote `manifest` kept to the snapshots whose data `there`
/// holds - a delta whose base is not kept goes too - and send the deletes
/// queued for whatever that manifest does not name (GPU-422). Nothing at all
/// when nothing is whole: the remote stays on its last point. The steps the
/// manifest put up names, if one went up.
fn put_up(
    manifest: &crate::manifest::Manifest,
    there: &HashSet<String>,
    remote: &Arc<dyn StorageBackend>,
    deletes: &Arc<PendingDeletes>,
) -> Result<Option<Vec<u64>>> {
    let mut kept = manifest.clone();
    kept.snapshots
        .retain(|s| s.finalized && data_files(s).iter().all(|file| there.contains(file)));
    let ids: HashSet<Uuid> = kept.snapshots.iter().map(|s| s.id).collect();
    kept.snapshots
        .retain(|s| s.base_snapshot_id.is_none_or(|base| ids.contains(&base)));
    if kept.snapshots.is_empty() {
        return Ok(None);
    }
    // The file of a snapshot's ranks never changes once it is finalised, so
    // one the remote already has is not written again.
    kept.ranks_written = kept
        .snapshots
        .iter()
        .filter(|s| there.contains(&manifest_io::ranks_path(s.id)))
        .map(|s| s.id)
        .collect();
    // An index and nothing else: the bucket never holds a journal (GPU-566).
    manifest_io::persist_index(remote.as_ref(), &mut kept)?;

    let mut named: HashSet<String> = HashSet::new();
    for snapshot in &kept.snapshots {
        named.extend(data_files(snapshot));
        named.insert(manifest_io::ranks_path(snapshot.id));
    }
    let (waiting, gone): (Vec<String>, Vec<String>) =
        deletes.drain().into_iter().partition(|key| named.contains(key));
    deletes.restore(waiting);
    deletes.restore(delete_all(remote, gone));
    Ok(Some(kept.snapshots.iter().map(|s| s.step).collect()))
}

/// The forced sync behind [`RemoteSyncer::sync_now`]: the newest checkpoint,
/// then the whole store, then the deletes the window queued.
///
/// The deletes only once the upload succeeded (GPU-530). A key queued for
/// deletion is gone from this disk, but the manifest the remote holds can
/// still name it - a full the window evicted here while the remote's manifest
/// stood on it. A sync that failed before its manifest went up leaves that
/// manifest in place, and deleting the files it names left a bucket whose
/// checkpoint did not load: the run restarted from step 0. Kept, they are
/// asked for again at the next sync.
fn sync_all(
    local: &Arc<dyn StorageBackend>,
    remote: &Arc<dyn StorageBackend>,
    deletes: &Arc<PendingDeletes>,
    remote_steps: &Mutex<Option<Vec<u64>>>,
    listed: Option<Listing>,
) -> Result<()> {
    // The newest checkpoint and a manifest naming it first, as the periodic
    // sync does (GPU-530). The whole store in listing order put the exit
    // checkpoint's manifest behind every other file: on a SIGTERM over a slow
    // link the provider's SIGKILL came first, and that checkpoint was lost.
    // The deletes `sync_checkpoint` sends are only of what the manifest it
    // has just put up does not name.
    // A newest checkpoint that cannot be told or put up first - a manifest
    // this build does not read whole, a PUT refused - is said and does not
    // stop the sync: the whole store still goes up below, as it always did,
    // and the deletes still wait for that to succeed.
    match sync_checkpoint_listed(local, remote, deletes, remote_steps, listed) {
        Ok(outcome) => outcome.log("snapshots"),
        Err(e) => eprintln!("[Moonclip sync] The newest checkpoint did not go first: {}", e),
    }
    sync_store(local, remote)?;
    // After the upload, never before: a key queued for deletion is already
    // gone locally, so the upload above cannot have put it back.
    apply_deletes(remote, deletes);
    // The whole store went up, so the remote now holds every step this disk
    // does (GPU-422).
    if let Ok(Some(manifest)) = manifest_io::load(local.as_ref(), None) {
        let steps = manifest
            .snapshots
            .iter()
            .filter(|s| s.finalized)
            .map(|s| s.step)
            .collect();
        *remote_steps.lock().unwrap() = Some(steps);
    }
    Ok(())
}

/// Copy a whole store from one side to the other, manifest last.
///
/// The manifest names snapshots by id, so a destination holding the manifest
/// but not the packs it names presents itself as a checkpoint and then fails
/// the first read. Seen on the six-node bench on 2026-08-19: a rank pulled a
/// store back from the bucket and died on `Checkpoint not found:
/// snapshots/cdc000df-.../rank_0.pack`, a snapshot no prefix held.
///
/// The periodic path in [`RemoteSyncer::notify_save`] puts up a checkpoint
/// whole ([`sync_checkpoint`]). This is the forced path behind
/// [`RemoteSyncer::sync_now`], at the end of a run, when the store has stopped
/// changing. It used to hand the whole store to a single walk and let the backend's
/// `list("")` order decide what went up first — so the manifest could, and
/// did, arrive alone.
///
/// Ordering makes an interrupted sync leave the destination *behind* rather
/// than *inconsistent*: a manifest that never arrived is an older checkpoint,
/// which costs some progress, while a manifest that arrived early is a
/// checkpoint that does not load at all.
fn sync_store(from: &Arc<dyn StorageBackend>, to: &Arc<dyn StorageBackend>) -> Result<()> {
    sync_prefix_skipping(from, to, "", &[MANIFEST])?.log("");
    // The index with this disk's journal applied, not the file as it is:
    // alone, the file is behind by every record since it was written
    // (GPU-566).
    if let Some(index) = manifest_io::current_index(from.as_ref())? {
        to.put_exact(MANIFEST, &index)?;
    }
    Ok(())
}

/// Copy every file under `prefix` from one store to another.
///
/// Named `from`/`to` rather than local/remote because the direction is the
/// caller's: pushing a checkpoint to a bucket and pulling one back onto a
/// machine that lost its disk are the same walk with the arguments swapped.
/// See [`restore_from_remote`].
///
/// A file already present at the destination is skipped on **name alone** —
/// size and content are never compared. That is sound for snapshot data, which
/// is immutable and UUID-named, and it is why `manifest.json`, the one file
/// that is rewritten every save, takes the single-file branch below and is
/// always copied again.
fn sync_prefix(
    from: &Arc<dyn StorageBackend>,
    to: &Arc<dyn StorageBackend>,
    prefix: &str,
) -> Result<Copied> {
    sync_prefix_skipping(from, to, prefix, &[])
}

/// [`sync_prefix`], with names the walk must leave where they are.
///
/// One caller needs this: [`sync_store`] copies a whole store in two passes so
/// that the manifest lands last, and the first pass must not carry it along.
fn sync_prefix_skipping(
    from: &Arc<dyn StorageBackend>,
    to: &Arc<dyn StorageBackend>,
    prefix: &str,
    skip: &[&str],
) -> Result<Copied> {
    // Special case: single file (e.g. "manifest.json")
    if !prefix.is_empty() && !prefix.contains('/') && prefix.contains('.') {
        match from.get(prefix) {
            Ok(data) => {
                to.put_exact(prefix, &data)?;
                // Not counted: the manifest is rewritten every save, and a
                // "Copied 1 files" for it said nothing the snapshots line had
                // not already said. It never printed one, and still does not.
                return Ok(Copied::default());
            }
            Err(MoonclipError::NotFound(_)) => return Ok(Copied::default()),
            Err(e) => return Err(e),
        }
    }

    let files = from
        .list_sized(prefix)?
        .into_iter()
        // Nor the journal: it is this disk's record of changes to its own
        // index, and the bucket gets an index of its own (GPU-566).
        .filter(|(file, _)| !skip.contains(&file.as_str()) && !file.starts_with(manifest_io::JOURNAL_DIR))
        .collect();
    copy_absent(from, to, prefix, files)
}

/// Copy those of `files`, all under `prefix`, that `to` does not hold.
///
/// The second half of [`sync_prefix_skipping`], apart for the restore that
/// chooses its own files from a listing it has already made (GPU-239): it
/// lists the bucket once to decide what a resume needs, and listing it again
/// to copy would be a second request for the same answer.
pub(crate) fn copy_absent(
    from: &Arc<dyn StorageBackend>,
    to: &Arc<dyn StorageBackend>,
    prefix: &str,
    files: Vec<(String, Option<u64>)>,
) -> Result<Copied> {
    // What the destination already holds, from one listing. It was an
    // `exists` per file, a request each: 303 of the 535 a node sent its bucket
    // closing a toy run, on 2026-10-18 (GPU-235). A listing that fails puts
    // the question back to each file, and a file whose answer fails is
    // copied anyway, as it always was.
    let present: Option<HashSet<String>> =
        to.list(prefix).ok().map(|keys| keys.into_iter().collect());

    let mut skipped = 0u64;
    let mut missing = Vec::new();
    for (file, size) in files {
        let there = match &present {
            Some(keys) => keys.contains(&file),
            None => matches!(to.exists(&file), Ok(true)),
        };
        if there {
            skipped += 1;
        } else {
            missing.push((file, size));
        }
    }

    let (synced, vanished) = copy_files(from, to, &missing, TRANSFERS, IN_FLIGHT_BYTES)?;
    Ok(Copied {
        synced,
        skipped,
        vanished,
        bytes: 0,
    })
}

/// Copy `files` from one store to the other, up to `transfers` at once and
/// never more than `budget` bytes of them in memory. Returns how many were
/// copied and how many were gone by the time they were read.
///
/// GPU-235. On the sync's own thread when there is one file or one transfer;
/// otherwise on scoped threads of its own, never on the rayon pool, where a
/// worker blocked on the budget could hold the work that would free it. The
/// first error stops the files not yet started and is returned once the
/// others have finished, so a failed sync is reported as one, as before.
pub(crate) fn copy_files(
    from: &Arc<dyn StorageBackend>,
    to: &Arc<dyn StorageBackend>,
    files: &[(String, Option<u64>)],
    transfers: usize,
    budget: u64,
) -> Result<(u64, u64)> {
    let next = AtomicUsize::new(0);
    let synced = AtomicU64::new(0);
    let vanished = AtomicU64::new(0);
    let failure: Mutex<Option<MoonclipError>> = Mutex::new(None);
    let memory = Budget::new(budget);

    let work = || loop {
        if failure.lock().unwrap().is_some() {
            return;
        }
        let Some((file, size)) = files.get(next.fetch_add(1, Ordering::Relaxed)) else {
            return;
        };
        // Held until the copy is written, read included. A size the listing
        // did not give is taken as the whole budget: that file goes alone.
        let _held = memory.take(size.map_or(budget, |s| s.min(STREAMED_HOLD)));

        // A file listed a moment ago can be gone by now: retention and the
        // merger delete on their own threads, while this walk runs. It was
        // an error, and it aborted the walk - every file after it stayed off
        // the remote until the next sync, while the manifest, queued on its
        // own, went up naming them. Seen on 2026-10-08 with a delta per step
        // and the merger folding them: 20 syncs of 50 (GPU-209). A file
        // deleted here is one nothing references any more, and its remote
        // copy, if it has one, is already in `PendingDeletes`.
        //
        // Exact: a copy is the file as it was, not as this side would have
        // written it (see `StorageBackend::put_exact`).
        let copied = match size {
            Some(size) if *size > COPY_PIECE as u64 => {
                copy_streamed(from.as_ref(), to.as_ref(), file, *size)
            }
            _ => match from.get(file) {
                Ok(data) => to.put_exact(file, &data).map(|()| true),
                Err(MoonclipError::NotFound(_)) => Ok(false),
                Err(e) => Err(e),
            },
        };
        match copied {
            Ok(true) => synced.fetch_add(1, Ordering::Relaxed),
            Ok(false) => vanished.fetch_add(1, Ordering::Relaxed),
            Err(e) => {
                failure.lock().unwrap().get_or_insert(e);
                return;
            }
        };
    };

    let workers = transfers.clamp(1, files.len().max(1));
    if workers == 1 {
        work();
    } else {
        thread::scope(|scope| {
            // `work` borrows everything it uses, so it is `Copy`: each
            // transfer gets its own.
            for _ in 0..workers {
                scope.spawn(work);
            }
        });
    }

    if let Some(e) = failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(e);
    }
    Ok((synced.into_inner(), vanished.into_inner()))
}

/// One file of `size` bytes copied a [`COPY_PIECE`] at a time: true once it
/// is written, false if it was gone before or while it was read, which leaves
/// nothing under its name at the destination.
///
/// The size is the listing's, and reading stops there: S3 answers a range
/// that starts at the end of an object with an error, not an empty body.
fn copy_streamed(
    from: &dyn StorageBackend,
    to: &dyn StorageBackend,
    file: &str,
    size: u64,
) -> Result<bool> {
    let mut gone = false;
    let mut note = |e: MoonclipError| {
        gone = matches!(e, MoonclipError::NotFound(_));
        e
    };
    let written = to.put_exact_streamed(file, size, &mut |sink| {
        let reader = from.open_ranged(file).map_err(&mut note)?;
        let mut offset = 0u64;
        while offset < size {
            let want = COPY_PIECE.min(usize::try_from(size - offset).unwrap_or(COPY_PIECE));
            let piece = crate::storage::read_range(from, reader.as_deref(), file, offset, want)
                .map_err(&mut note)?;
            sink.append(&piece)?;
            if piece.len() < want {
                break;
            }
            offset += piece.len() as u64;
        }
        Ok(())
    });
    match written {
        Ok(()) => Ok(true),
        Err(MoonclipError::NotFound(_)) if gone => Ok(false),
        Err(e) => Err(e),
    }
}

/// Bytes a sync may hold in memory at once, shared by its transfers.
///
/// A transfer waits until what it asks for fits, unless nothing is held:
/// a file larger than the whole budget still goes, alone, rather than never.
struct Budget {
    limit: u64,
    used: Mutex<u64>,
    freed: Condvar,
}

impl Budget {
    fn new(limit: u64) -> Self {
        Budget {
            limit,
            used: Mutex::new(0),
            freed: Condvar::new(),
        }
    }

    fn take(&self, bytes: u64) -> Held<'_> {
        let bytes = bytes.min(self.limit);
        let mut used = self.used.lock().unwrap();
        while *used > 0 && *used + bytes > self.limit {
            used = self.freed.wait(used).unwrap();
        }
        *used += bytes;
        Held { budget: self, bytes }
    }
}

/// Bytes taken from a [`Budget`], given back when dropped.
struct Held<'a> {
    budget: &'a Budget,
    bytes: u64,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let mut used = self.budget.used.lock().unwrap_or_else(|p| p.into_inner());
        *used -= self.bytes;
        self.budget.freed.notify_all();
    }
}

/// What one walk of [`sync_prefix_skipping`] did.
///
/// Returned rather than printed where it happens, because whether it belongs
/// in the log depends on who asked for the walk, which the walk does not know:
/// a checkpoint's sync is worth a line, a metrics chunk's is not (GPU-208).
/// Errors take the other road, as `Err`, and are always printed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Copied {
    synced: u64,
    skipped: u64,
    vanished: u64,
    /// Bytes of the files a checkpoint sync set out to copy, by the sizes the
    /// local listing gave (GPU-578): what the link carried. Zero elsewhere.
    bytes: u64,
}

impl Copied {
    /// One line on stderr, if the walk moved anything or lost a file to a
    /// concurrent delete, and only with `MOONCLIP_LOG=debug` (GPU-309). A
    /// walk that found everything already there is the steady state and says
    /// nothing; one that copied is the steady state too - every periodic
    /// sync copies the snapshots since the last - and printed "Copied 188
    /// files" into the job's output every hundred steps, for nobody.
    /// Failures are said either way, by the callers.
    pub(crate) fn log(&self, prefix: &str) {
        if !verbose_logging() {
            return;
        }
        if self.synced > 0 || self.vanished > 0 {
            eprintln!(
                "[Moonclip sync] Copied {} files, skipped {}, {} deleted since listed (prefix: '{}')",
                self.synced, self.skipped, self.vanished, prefix
            );
        }
    }
}

/// The line that says the bucket cannot carry a checkpoint in the time
/// between two (GPU-578), or None while it can, or nothing was measured.
///
/// `took` and `sent` are the last checkpoint sync's time and bytes, `between`
/// the time between the last two asks for one, `held` the newest step the
/// bucket's manifest names. Said, not acted on: the checkpoints are the
/// caller's (`window_steps`), and between two the cadence already spaces the
/// saves out to what the upload leaves room for ([`crate::cadence`]). What
/// is left is a link that cannot carry even one checkpoint a window, which
/// only fewer checkpoints or a faster link fix - the caller's to choose.
fn falling_behind(
    took: Duration,
    sent: u64,
    between: Option<Duration>,
    held: Option<u64>,
) -> Option<String> {
    let between = between?;
    if sent == 0 || took <= between {
        return None;
    }
    let rate = sent as f64 / took.as_secs_f64();
    let held = match held {
        Some(step) => format!("it holds step {step}"),
        None => "it holds no checkpoint yet".to_string(),
    };
    Some(format!(
        "[Moonclip sync] The link to the bucket does not keep up: the last checkpoint took {} \
         to upload ({} at {:.1} MB/s), and one is saved every {}. Each upload waits for the \
         one before, so the bucket falls further behind at every checkpoint; {held}. A \
         machine lost now resumes from there, and a stop waits for the queue. Fewer \
         checkpoints, or a faster link to the bucket, fix it.",
        clock_time(took),
        crate::cadence::human(sent),
        rate / 1e6,
        clock_time(between)
    ))
}

/// Every file of the local store with its size, and every key of the remote.
type Listing = (Vec<(String, Option<u64>)>, HashSet<String>);

/// Both stores listed whole, or None when either listing fails: the sync
/// then lists for itself, and reports the error it meets.
fn list_both(local: &Arc<dyn StorageBackend>, remote: &Arc<dyn StorageBackend>) -> Option<Listing> {
    let files = local.list_sized("").ok()?;
    let there = remote.list("").ok()?;
    Some((files, there.into_iter().collect()))
}

/// Say, before the last sync, what the bucket still lacks and how long it
/// should take, when that is enough to be waited for (GPU-578): a node idle
/// for minutes at the end of a run, sending its queue, read as one stuck.
/// Whether it said anything.
fn announce_pending((files, there): &Listing, rate: Option<f64>) -> bool {
    let (count, bytes) = files
        .iter()
        .filter(|(file, _)| !file.starts_with(manifest_io::JOURNAL_DIR) && !there.contains(file))
        .fold((0u64, 0u64), |(count, bytes), (_, size)| (count + 1, bytes + size.unwrap_or(0)));
    if bytes < PENDING_WORTH_SAYING {
        return false;
    }
    let eta = match rate.filter(|rate| *rate > 0.0) {
        Some(rate) => format!(
            "; at the {:.1} MB/s the last checkpoint went up at, about {}",
            rate / 1e6,
            clock_time(Duration::from_secs_f64(bytes as f64 / rate))
        ),
        None => String::new(),
    };
    eprintln!(
        "[Moonclip sync] Sending {} in {count} files to the bucket before the store closes{eta}.",
        crate::cadence::human(bytes)
    );
    true
}

/// A duration as a person reads it in a log line: "1h 2m", "17m 3s", "4.2s".
fn clock_time(d: Duration) -> String {
    let secs = d.as_secs();
    if secs >= 3600 {
        format!("{}h {}m", secs / 3600, secs % 3600 / 60)
    } else if secs >= 60 {
        format!("{}m {}s", secs / 60, secs % 60)
    } else {
        format!("{:.1}s", d.as_secs_f64())
    }
}

/// Whether syncs that went well, and other ordinary events, are logged.
///
/// `MOONCLIP_LOG=debug` turns it on. Off by default: Ravex syncs once per
/// metrics chunk (GPU-208) and the checkpoints every `sync_every_n_saves`,
/// and a line for each buried the job's own output (GPU-309). Failures are
/// logged either way. Read once, like `MOONCLIP_PROFILE`.
pub(crate) fn verbose_logging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| is_debug_level(std::env::var("MOONCLIP_LOG").ok().as_deref()))
}

/// The parsing half of [`verbose_logging`], apart so it can be tested
/// without touching the process environment.
fn is_debug_level(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("debug"))
}

/// Pull a store back from the remote onto a machine that has none.
///
/// The remote was push-only until 2026-08-19, and the gap was not theoretical:
/// measured on a six-node bench, a node whose disk was replaced started from
/// scratch while its data sat in the bucket, and every other rank started over
/// with it — `agree_on_step` takes the minimum. A plain reshuffle of which node
/// hosts which rank did the same, with every disk intact. So the bucket was a
/// backup and never a way back.
///
/// Returns whether a manifest arrived, which is what makes the local store
/// readable at all. Deliberately **not** called from the constructor: pulling
/// a whole checkpoint is not something a caller should discover by having
/// started a manager, and only the caller knows whether this run wants to
/// resume at all.
pub fn restore_from_remote(
    local: &Arc<dyn StorageBackend>,
    remote: &Arc<dyn StorageBackend>,
) -> Result<bool> {
    if !restore_manifest(local, remote)? {
        return Ok(false);
    }

    // Everything else, not just `snapshots`: a store can hold sidecar files a
    // caller put there — Ravex keeps its owner record beside the manifest —
    // and leaving them behind makes a restored store subtly different from the
    // one that was pushed. What they mean is the caller's business; that they
    // come back is not.
    sync_prefix_skipping(remote, local, "", &[MANIFEST])?.log("");
    Ok(true)
}

/// Bring the remote's manifest down, alone. Whether one arrived.
///
/// The manifest first and on its own: without it the snapshot files are
/// bytes nothing names, and if it never arrives there is nothing to restore
/// and no reason to pay for the rest. What else comes after it is the
/// caller's choice: everything in [`restore_from_remote`], what a resume
/// needs in the coordinator's (GPU-239).
pub(crate) fn restore_manifest(
    local: &Arc<dyn StorageBackend>,
    remote: &Arc<dyn StorageBackend>,
) -> Result<bool> {
    sync_prefix(remote, local, MANIFEST)?.log(MANIFEST);
    Ok(local.exists(MANIFEST).unwrap_or(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::LocalStorage;

    /// Nothing has been deleted locally, so the syncer has nothing to remove
    /// from the remote.
    fn nothing_deleted() -> Arc<PendingDeletes> {
        Arc::new(PendingDeletes::default())
    }

    #[test]
    fn sync_between_local_dirs() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();

        let src: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(src_dir.path()).unwrap());
        let dst: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(dst_dir.path()).unwrap());

        // Write some files to src
        src.put("snapshots/a/t1.bin", b"data1").unwrap();
        src.put("snapshots/a/t2.bin", b"data2").unwrap();
        src.put("manifest.json", b"{}").unwrap();

        // Sync
        sync_prefix(&src, &dst, "snapshots").unwrap();
        sync_prefix(&src, &dst, "manifest.json").unwrap();

        // Verify
        assert_eq!(dst.get("snapshots/a/t1.bin").unwrap(), b"data1");
        assert_eq!(dst.get("snapshots/a/t2.bin").unwrap(), b"data2");
        assert_eq!(dst.get("manifest.json").unwrap(), b"{}");
    }

    /// A restore onto the usual, page-aligned local store brings a caller's
    /// files back byte for byte. It used to pad them to 4096 with zeros, as
    /// the store does with its own: Ravex's `run.json` came back unreadable,
    /// so a fork on another machine lost its parent's id and a resume there
    /// its run's.
    #[test]
    fn restore_brings_back_a_callers_files_unpadded() {
        let remote_dir = tempfile::tempdir().unwrap();
        let local_dir = tempfile::tempdir().unwrap();
        let remote: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(remote_dir.path()).unwrap());
        let local: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new(local_dir.path()).unwrap());

        let run = br#"{"run_id": "r-1"}"#;
        remote.put("manifest.json", b"{}").unwrap();
        remote.put("run.json", run).unwrap();
        remote.put("metrics/x/000000.jsonl", b"{\"step\": 1}\n").unwrap();

        assert!(restore_from_remote(&local, &remote).unwrap());
        assert_eq!(std::fs::read(local_dir.path().join("run.json")).unwrap(), run);
        assert_eq!(
            std::fs::read(local_dir.path().join("metrics/x/000000.jsonl")).unwrap(),
            b"{\"step\": 1}\n"
        );
    }

    /// A local store whose `list` deletes the first file it lists right after
    /// listing it: what retention or the merger does on their own threads
    /// while a sync walks the files it has just listed. The first, so that
    /// every other file comes after it in the walk.
    struct DeletesAfterListing {
        inner: LocalStorage,
        deleted: Mutex<Option<String>>,
    }

    impl StorageBackend for DeletesAfterListing {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            self.inner.put(rel_path, data)
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            self.inner.get(rel_path)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.inner.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.inner.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            let listed = self.inner.list(prefix)?;
            if let Some(first) = listed.first() {
                self.inner.delete(first)?;
                *self.deleted.lock().unwrap() = Some(first.clone());
            }
            Ok(listed)
        }
    }

    /// GPU-209: a file deleted between the listing and its read is skipped,
    /// and the walk goes on. It used to abort it, leaving every file after
    /// it off the remote while the manifest went up naming them.
    #[test]
    fn a_file_deleted_mid_sync_does_not_stop_the_others() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();

        let inner = LocalStorage::new_unaligned(src_dir.path()).unwrap();
        for name in ["a", "b", "c", "d"] {
            inner.put(&format!("snapshots/{name}/rank_0.pack"), name.as_bytes()).unwrap();
        }
        let source = Arc::new(DeletesAfterListing {
            inner,
            deleted: Mutex::new(None),
        });
        let src: Arc<dyn StorageBackend> = Arc::clone(&source) as _;
        let dst: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(dst_dir.path()).unwrap());

        sync_prefix(&src, &dst, "snapshots").unwrap();

        let deleted = source.deleted.lock().unwrap().clone().unwrap();
        assert!(!dst.exists(&deleted).unwrap());
        for name in ["a", "b", "c", "d"] {
            let file = format!("snapshots/{name}/rank_0.pack");
            if file != deleted {
                assert_eq!(
                    dst.get(&file).unwrap(),
                    name.as_bytes(),
                    "{file} was listed after the deleted file and never sent"
                );
            }
        }
    }

    #[test]
    fn batched_sync_triggers_at_threshold() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();

        let src: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(src_dir.path()).unwrap());
        let dst: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(dst_dir.path()).unwrap());

        // A real store: the periodic sync puts up a checkpoint whole, so it
        // reads the manifest it uploads (GPU-422).
        saved(&src, &[0]);

        let mut syncer = RemoteSyncer::new(
            Arc::clone(&src),
            Arc::clone(&dst),
            RemoteSyncConfig { sync_every_n_saves: 3 },
        nothing_deleted(),
        );

        // First 2 saves: no sync
        syncer.notify_save();
        syncer.notify_save();
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!dst.exists("manifest.json").unwrap_or(false));

        // 3rd save: triggers sync
        syncer.notify_save();
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(dst.exists("manifest.json").unwrap());

        syncer.shutdown();
    }

    /// A store on `storage` holding `steps`, saved by a coordinator with no
    /// remote, closed when this returns.
    fn saved(storage: &Arc<dyn StorageBackend>, steps: &[u64]) {
        saved_with(storage, steps, None);
    }

    fn saved_with(storage: &Arc<dyn StorageBackend>, steps: &[u64], keep: Option<usize>) {
        use crate::coordinator::{Coordinator, CoordinatorConfig};
        use crate::manifest::RetentionPolicy;
        use crate::tensor::TensorData;

        let config = CoordinatorConfig {
            retention: RetentionPolicy {
                max_full_snapshots: 5,
                max_deltas_per_full: 1000,
                full_snapshot_every_steps: 1000,
                max_total_snapshots: keep,
                window_steps: None,
            },
            ..Default::default()
        };
        let coord = Coordinator::new(Arc::clone(storage), config).unwrap();
        for &step in steps {
            let mut data = vec![3u8; 4096];
            data[0] = step as u8;
            data[(step as usize * 31) % 4096] ^= 0xff;
            coord
                .save(step, vec![TensorData { name: "w".into(), shape: vec![4096], dtype: "uint8".into(), data }], Default::default())
                .unwrap();
        }
        coord.flush().unwrap();
    }

    /// The steps the remote's manifest names, after checking that the remote
    /// holds every data file of each.
    fn whole_on(remote: &Arc<dyn StorageBackend>) -> Vec<u64> {
        let Some(manifest) = manifest_io::load(remote.as_ref(), None).unwrap() else {
            return Vec::new();
        };
        let there: HashSet<String> = remote.list("snapshots").unwrap().into_iter().collect();
        for snapshot in &manifest.snapshots {
            for file in data_files(snapshot) {
                assert!(there.contains(&file), "the remote's manifest names {file}, which it does not hold");
            }
        }
        manifest.snapshots.iter().map(|s| s.step).collect()
    }

    /// GPU-422. A snapshot whose pack the window deleted while the sync ran
    /// is not named by the manifest put on the remote; the newest and the full
    /// it stands on are, and a delta is never named without its base.
    #[test]
    fn a_checkpoint_sync_names_only_what_the_remote_holds() {
        let (_a, _b, local, remote) = two_stores();
        saved(&local, &[1, 2, 3, 4]);
        let manifest = manifest_io::load(local.as_ref(), None).unwrap().unwrap();
        let middle = manifest.snapshots.iter().find(|s| s.step == 2).unwrap();
        for file in data_files(middle) {
            local.delete(&file).unwrap();
        }

        sync_checkpoint(&local, &remote, &nothing_deleted(), &Mutex::new(None)).unwrap();

        assert_eq!(whole_on(&remote), vec![1, 3, 4]);
    }

    /// GPU-422. A sync that cannot put up anything whole - every file it
    /// listed gone by the time it read them, the window having moved on -
    /// leaves the remote's manifest as it was, and the deletes the window
    /// queued for the files that manifest names wait.
    #[test]
    fn a_sync_with_nothing_whole_leaves_the_remote_on_its_last_point() {
        let (_a, _b, local, remote) = two_stores();
        saved(&local, &[1, 2]);
        sync_checkpoint(&local, &remote, &nothing_deleted(), &Mutex::new(None)).unwrap();
        assert_eq!(whole_on(&remote), vec![1, 2]);

        // The window moves on: a newer step is saved, the steps above leave
        // the disk with their remote copies queued for deletion, and the new
        // one vanishes too before this sync can read it.
        saved(&local, &[3]);
        let deletes = Arc::new(PendingDeletes::default());
        let now = manifest_io::load(local.as_ref(), None).unwrap().unwrap();
        for snapshot in &now.snapshots {
            for file in data_files(snapshot) {
                local.delete(&file).unwrap();
                if snapshot.step != 3 {
                    deletes.push(file);
                }
            }
        }

        sync_checkpoint(&local, &remote, &deletes, &Mutex::new(None)).unwrap();

        assert_eq!(whole_on(&remote), vec![1, 2], "the remote lost its last point");
        assert!(!deletes.drain().is_empty(), "the deletes of what the remote still names were sent");
    }

    /// GPU-567. A sync whose view of the store is older than the point the
    /// remote already holds does not put it up. Here a resume goes back from
    /// step 3 to step 2, queueing the abandoned steps' remote copies for
    /// deletion, and the new step 2 vanishes before the sync can copy it - a
    /// window's checkpoint sync racing the save after it. What is whole of
    /// that view is step 1, saved before the remote's point: put up, it took
    /// the remote back to step 1 and deleted steps 2 and 3 from it.
    #[test]
    fn a_sync_never_takes_the_remote_back_to_an_older_point() {
        let (_a, _b, local, remote) = two_stores();
        let sent = Mutex::new(None);
        saved(&local, &[1, 2, 3]);
        sync_checkpoint(&local, &remote, &nothing_deleted(), &sent).unwrap();
        assert_eq!(whole_on(&remote), vec![1, 2, 3]);

        saved(&local, &[2]);
        let deletes = Arc::new(PendingDeletes::default());
        for file in remote.list("snapshots").unwrap() {
            if local.get(&file).is_err() {
                deletes.push(file);
            }
        }
        let now = manifest_io::load(local.as_ref(), None).unwrap().unwrap();
        let rewound = now.snapshots.last().unwrap();
        assert_eq!(rewound.step, 2);
        for file in data_files(rewound) {
            local.delete(&file).unwrap();
        }

        sync_checkpoint(&local, &remote, &deletes, &sent).unwrap();

        assert_eq!(whole_on(&remote), vec![1, 2, 3], "the remote went back to an older point");
        assert!(!deletes.drain().is_empty(), "the deletes of the remote's point were sent");
    }

    /// GPU-422. Once a newer point is up, what only the older one named is
    /// deleted from the remote, and nothing the newer one names.
    #[test]
    fn a_newer_point_up_lets_the_older_go() {
        let (_a, _b, local, remote) = two_stores();
        saved_with(&local, &[1, 2, 3], Some(2));
        sync_checkpoint(&local, &remote, &nothing_deleted(), &Mutex::new(None)).unwrap();
        let first: HashSet<String> = remote.list("snapshots").unwrap().into_iter().collect();

        let deletes = Arc::new(PendingDeletes::default());
        for file in &first {
            if local.get(file).is_err() {
                deletes.push(file.clone());
            }
        }
        saved_with(&local, &[4, 5], Some(2));
        let gone_here: Vec<String> = first.iter().filter(|f| local.get(f).is_err()).cloned().collect();
        for file in &gone_here {
            deletes.push(file.clone());
        }

        sync_checkpoint(&local, &remote, &deletes, &Mutex::new(None)).unwrap();

        let named = whole_on(&remote);
        assert!(named.contains(&5), "the newest step is not on the remote: {named:?}");
        let there: HashSet<String> = remote.list("snapshots").unwrap().into_iter().collect();
        for file in &gone_here {
            let manifest = manifest_io::load(remote.as_ref(), None).unwrap().unwrap();
            let still_named = manifest.snapshots.iter().any(|s| data_files(s).contains(file));
            assert_eq!(there.contains(file), still_named, "{file}");
        }
    }

    /// GPU-578: the line names the numbers a person needs - how long a
    /// checkpoint takes to go up, at what speed, how often one comes, and
    /// where the bucket is - and stays silent while the link keeps up.
    #[test]
    fn a_link_slower_than_the_checkpoints_is_said_with_its_numbers() {
        let ten_gib = 10u64 << 30;
        let line = falling_behind(
            Duration::from_secs(1023),
            ten_gib,
            Some(Duration::from_secs(660)),
            Some(200),
        )
        .unwrap();
        for part in ["17m 3s", "10.0 GiB", "10.5 MB/s", "11m 0s", "step 200"] {
            assert!(line.contains(part), "{part} missing from: {line}");
        }
        let in_time = Duration::from_secs(600);
        assert!(falling_behind(in_time, ten_gib, Some(Duration::from_secs(660)), Some(200)).is_none());
        let late = Duration::from_secs(700);
        assert!(falling_behind(late, ten_gib, None, None).is_none(), "one ask is no interval");
        assert!(falling_behind(late, 0, Some(in_time), None).is_none(), "nothing sent, nothing measured");
    }

    /// A remote that takes `delay` over every write: a slow link.
    struct SlowRemote {
        inner: Arc<dyn StorageBackend>,
        delay: Duration,
    }

    impl StorageBackend for SlowRemote {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            thread::sleep(self.delay);
            self.inner.put(rel_path, data)
        }
        fn put_exact(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            thread::sleep(self.delay);
            self.inner.put_exact(rel_path, data)
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            self.inner.get(rel_path)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.inner.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.inner.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            self.inner.list(prefix)
        }
    }

    /// The syncer `checkpoint` asks with two asks `apart`, against a remote
    /// whose every write takes `delay`; whether it said the bucket falls
    /// behind.
    fn warned_with(delay: Duration, apart: Duration) -> bool {
        let (_a, _b, local, inner) = two_stores();
        saved(&local, &[1, 2, 3, 4]);
        let remote: Arc<dyn StorageBackend> = Arc::new(SlowRemote { inner, delay });
        let config = RemoteSyncConfig { sync_every_n_saves: 0 };
        let mut syncer = RemoteSyncer::new(Arc::clone(&local), remote, config, nothing_deleted());
        syncer.checkpoint();
        thread::sleep(apart);
        syncer.checkpoint();
        syncer.shutdown();
        syncer.warned()
    }

    /// GPU-578: checkpoints asked for faster than the remote takes one are
    /// said; a remote that keeps up is not.
    #[test]
    fn a_bucket_slower_than_the_checkpoints_is_said() {
        assert!(warned_with(Duration::from_millis(100), Duration::from_millis(10)));
        assert!(!warned_with(Duration::ZERO, Duration::from_millis(500)));
    }

    /// A remote that tells the writes `copy_files` makes (`put_exact`) from
    /// the ones made one at a time (`put`).
    struct PutsSeen {
        inner: Arc<dyn StorageBackend>,
        one_by_one: Mutex<Vec<String>>,
    }

    impl StorageBackend for PutsSeen {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            self.one_by_one.lock().unwrap().push(rel_path.to_string());
            self.inner.put(rel_path, data)
        }
        fn put_exact(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            self.inner.put_exact(rel_path, data)
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            self.inner.get(rel_path)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.inner.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.inner.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            self.inner.list(prefix)
        }
    }

    /// GPU-422. Each snapshot's `ranks.json` goes up with its packs, in the
    /// copies that run side by side, not one at a time after them. Measured
    /// on a vast.ai node to R2 on 2026-11-16: the window's ~80 files written
    /// one by one in `put_up` were ~45 s of a ~70 s sync, during which the
    /// sync thread held up the metrics and every later sync.
    #[test]
    fn a_checkpoint_sync_copies_the_ranks_files_with_the_packs() {
        let (_a, _b, local, inner) = two_stores();
        saved(&local, &[1, 2, 3, 4]);
        let seen = Arc::new(PutsSeen { inner, one_by_one: Mutex::new(Vec::new()) });
        let remote: Arc<dyn StorageBackend> = Arc::clone(&seen) as Arc<dyn StorageBackend>;

        sync_checkpoint(&local, &remote, &nothing_deleted(), &Mutex::new(None)).unwrap();

        assert_eq!(whole_on(&remote), vec![1, 2, 3, 4]);
        let ranks: Vec<String> = seen
            .one_by_one
            .lock()
            .unwrap()
            .iter()
            .filter(|key| key.ends_with(manifest_io::RANKS_FILE))
            .cloned()
            .collect();
        assert!(ranks.is_empty(), "written one at a time after the copies: {ranks:?}");
    }

    fn two_stores() -> (tempfile::TempDir, tempfile::TempDir, Arc<dyn StorageBackend>, Arc<dyn StorageBackend>)
    {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let src: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(src_dir.path()).unwrap());
        let dst: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(dst_dir.path()).unwrap());
        (src_dir, dst_dir, src, dst)
    }

    /// `sync_every_n_saves` reaches this straight from the Python constructor,
    /// and zero is a value a user will reasonably try — meaning "every save",
    /// or "never". Whatever it should mean, it must not take the run down.
    #[test]
    fn a_sync_interval_of_zero_does_not_bring_down_the_save() {
        let (_s, _d, src, dst) = two_stores();
        src.put("manifest.json", b"test").unwrap();

        let mut syncer = RemoteSyncer::new(
            Arc::clone(&src),
            Arc::clone(&dst),
            RemoteSyncConfig {
                sync_every_n_saves: 0,
            },
        nothing_deleted(),
        );

        // notify_save runs on the training thread, so a panic here is not a
        // lost sync — it is a lost training run.
        syncer.notify_save();
        syncer.notify_save();
        syncer.shutdown();
    }

    /// Pins the actual rule, which is *not* the one the doc comment used to
    /// claim: a file already on the remote is skipped on name alone, with no
    /// comparison of size or content. That is right for snapshot data, which
    /// is immutable and UUID-named, and it is why the mutable manifest goes
    /// through the single-file path instead.
    #[test]
    fn remote_files_are_skipped_by_name_not_content() {
        let (_s, _d, src, dst) = two_stores();
        src.put("snapshots/a/t1.bin", b"fresh").unwrap();
        dst.put("snapshots/a/t1.bin", b"stale").unwrap();

        sync_prefix(&src, &dst, "snapshots").unwrap();

        assert_eq!(
            dst.get("snapshots/a/t1.bin").unwrap(),
            b"stale",
            "the skip is by existence; differing content is not detected"
        );
    }

    /// A remote that rejects every write, which is what a wrong bucket, an
    /// expired key or a dead network looks like from here.
    struct BrokenRemote;

    impl StorageBackend for BrokenRemote {
        fn put(&self, rel_path: &str, _data: &[u8]) -> Result<()> {
            Err(MoonclipError::Storage(format!("refused {rel_path}")))
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            Err(MoonclipError::NotFound(rel_path.into()))
        }
        fn exists(&self, _rel_path: &str) -> Result<bool> {
            Ok(false)
        }
        fn delete(&self, _rel_path: &str) -> Result<()> {
            Ok(())
        }
        fn list(&self, _prefix: &str) -> Result<Vec<String>> {
            Ok(Vec::new())
        }
    }

    /// The product's whole claim is that a checkpoint outlives the machine.
    /// A sync that fails has to say so: printing to stderr and returning
    /// leaves a run believing it is protected when it is not.
    #[test]
    fn a_remote_that_refuses_writes_is_reported() {
        let src_dir = tempfile::tempdir().unwrap();
        let src: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(src_dir.path()).unwrap());
        src.put("snapshots/a/t1.bin", b"data").unwrap();

        let mut syncer = RemoteSyncer::new(
            Arc::clone(&src),
            Arc::new(BrokenRemote),
            RemoteSyncConfig::default(),
            nothing_deleted(),
        );

        let result = syncer.sync_now();
        assert!(
            result.is_err(),
            "a remote refusing every write must surface as an error"
        );
        syncer.shutdown();
    }

    #[test]
    fn a_working_remote_reports_success() {
        let (_s, _d, src, dst) = two_stores();
        src.put("snapshots/a/t1.bin", b"data").unwrap();

        let mut syncer =
            RemoteSyncer::new(
                Arc::clone(&src),
                Arc::clone(&dst),
                RemoteSyncConfig::default(),
                nothing_deleted(),
            );

        syncer.sync_now().unwrap();
        // sync_now waits, so the data is there by the time it returns —
        // no sleep, and no flake.
        assert_eq!(dst.get("snapshots/a/t1.bin").unwrap(), b"data");
        syncer.shutdown();
    }

    /// One file, named by a path with directories in it, goes up alone: the
    /// file beside it, which the caller did not name, stays where it is.
    #[test]
    fn a_prefix_that_names_one_file_uploads_that_file() {
        let (_s, _d, src, dst) = two_stores();
        src.put("metrics/seg/000001.jsonl", b"one").unwrap();
        src.put("metrics/seg/000002.jsonl", b"two").unwrap();

        let mut syncer = RemoteSyncer::new(
            Arc::clone(&src),
            Arc::clone(&dst),
            RemoteSyncConfig::default(),
            nothing_deleted(),
        );
        syncer.sync_prefix("metrics/seg/000001.jsonl").unwrap();
        // Shutdown joins the thread, which drains the channel in order first.
        syncer.shutdown();

        assert_eq!(dst.get("metrics/seg/000001.jsonl").unwrap(), b"one");
        assert!(!dst.exists("metrics/seg/000002.jsonl").unwrap());
    }

    #[test]
    fn a_prefix_after_shutdown_is_a_no_op() {
        let (_s, _d, src, dst) = two_stores();
        let mut syncer = RemoteSyncer::new(
            src,
            dst,
            RemoteSyncConfig::default(),
            nothing_deleted(),
        );
        syncer.shutdown();
        syncer.sync_prefix("metrics").unwrap();
    }

    /// Retention bounds the local disk. Before 0.0.6 it bounded nothing on the
    /// remote: every pack a run ever wrote stayed in the bucket, so the object
    /// store's cost grew with the length of the run while `keep_last` quietly
    /// held the SSD flat.
    #[test]
    fn a_locally_deleted_checkpoint_is_removed_from_the_remote() {
        let (_s, _d, src, dst) = two_stores();
        let deletes = Arc::new(PendingDeletes::default());

        src.put("snapshots/old/rank_0.pack", b"superseded").unwrap();
        src.put("snapshots/new/rank_0.pack", b"current").unwrap();

        let mut syncer = RemoteSyncer::new(
            Arc::clone(&src),
            Arc::clone(&dst),
            RemoteSyncConfig::default(),
            Arc::clone(&deletes),
        );
        syncer.sync_now().unwrap();
        assert!(dst.exists("snapshots/old/rank_0.pack").unwrap());

        // What retention does: gone locally, queued for the remote.
        src.delete("snapshots/old/rank_0.pack").unwrap();
        deletes.push("snapshots/old/rank_0.pack");
        assert_eq!(
            deletes.keys.lock().unwrap().len(),
            1,
            "a collecting registry dropped the key"
        );

        syncer.sync_now().unwrap();
        assert!(
            !dst.exists("snapshots/old/rank_0.pack").unwrap(),
            "the bucket kept a checkpoint retention had already dropped"
        );
        assert!(
            dst.exists("snapshots/new/rank_0.pack").unwrap(),
            "the live checkpoint went with it"
        );
        syncer.shutdown();
    }

    /// With no remote there is nothing to drain the queue and nothing on a
    /// remote to delete, so pushes have to go nowhere. Collecting them was an
    /// unbounded leak: every retention eviction and every merge appended a key
    /// that nothing would ever read, for the length of a run measured in
    /// weeks.
    #[test]
    fn a_registry_with_no_remote_keeps_nothing() {
        let deletes = PendingDeletes::disabled();
        for step in 0..10_000 {
            deletes.push(format!("snapshots/{step}/rank_0.pack"));
        }
        assert!(
            deletes.keys.lock().unwrap().is_empty(),
            "keys nobody will ever drain accumulated anyway"
        );
        assert!(deletes.drain().is_empty());
    }

    /// A remote that cannot delete must not fail the sync: the upload is what
    /// protects the run, and the leftover object is a bill rather than a risk.
    #[test]
    fn a_remote_that_refuses_deletes_still_reports_a_good_sync() {
        struct WriteOnly;
        impl StorageBackend for WriteOnly {
            fn put(&self, _rel_path: &str, _data: &[u8]) -> Result<()> {
                Ok(())
            }
            fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
                Err(MoonclipError::NotFound(rel_path.into()))
            }
            fn exists(&self, _rel_path: &str) -> Result<bool> {
                Ok(false)
            }
            fn delete(&self, rel_path: &str) -> Result<()> {
                Err(MoonclipError::Storage(format!("no delete: {rel_path}")))
            }
            fn list(&self, _prefix: &str) -> Result<Vec<String>> {
                Ok(Vec::new())
            }
        }

        let src_dir = tempfile::tempdir().unwrap();
        let src: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(src_dir.path()).unwrap());
        src.put("snapshots/a/rank_0.pack", b"data").unwrap();

        let deletes = Arc::new(PendingDeletes::default());
        deletes.push("snapshots/gone/rank_0.pack");

        let mut syncer = RemoteSyncer::new(
            Arc::clone(&src),
            Arc::new(WriteOnly),
            RemoteSyncConfig::default(),
            Arc::clone(&deletes),
        );

        syncer.sync_now().unwrap();
        syncer.shutdown();
    }

    /// The manifest is the one file that changes on every save. If a sync
    /// skipped it the way it skips snapshot data, the remote would hold
    /// checkpoints that nothing points at.
    #[test]
    fn a_rewritten_manifest_reaches_the_remote() {
        let (_s, _d, src, dst) = two_stores();

        src.put("manifest.json", b"{\"snapshots\":[]}").unwrap();
        sync_prefix(&src, &dst, "manifest.json").unwrap();

        src.put("manifest.json", b"{\"snapshots\":[1]}").unwrap();
        sync_prefix(&src, &dst, "manifest.json").unwrap();

        assert_eq!(dst.get("manifest.json").unwrap(), b"{\"snapshots\":[1]}");
    }

    /// A destination that records the order writes arrived in.
    struct RecordingRemote {
        inner: Arc<dyn StorageBackend>,
        writes: Mutex<Vec<String>>,
        refuse: Option<String>,
    }

    impl RecordingRemote {
        fn new(inner: Arc<dyn StorageBackend>) -> Self {
            RecordingRemote {
                inner,
                writes: Mutex::new(Vec::new()),
                refuse: None,
            }
        }

        fn refusing(inner: Arc<dyn StorageBackend>, key: &str) -> Self {
            RecordingRemote {
                inner,
                writes: Mutex::new(Vec::new()),
                refuse: Some(key.to_string()),
            }
        }
    }

    impl StorageBackend for RecordingRemote {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            if self.refuse.as_deref() == Some(rel_path) {
                return Err(MoonclipError::Storage(format!("refused {rel_path}")));
            }
            self.writes.lock().unwrap().push(rel_path.to_string());
            self.inner.put(rel_path, data)
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            self.inner.get(rel_path)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.inner.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.inner.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            self.inner.list(prefix)
        }
    }

    /// The manifest names snapshots by id. If it reaches the bucket before the
    /// packs it names, the bucket presents itself as a checkpoint and fails on
    /// the first read — reproduced on the six-node bench on 2026-08-19, where
    /// a restored rank died on a snapshot no prefix held.
    ///
    /// The forced sync used to be one walk over `list("")`, so the order was
    /// the backend's to choose.
    #[test]
    fn the_manifest_is_the_last_thing_a_forced_sync_writes() {
        let (_s, _d, src, dst) = two_stores();

        // Named so that a plain lexicographic walk would put the manifest
        // first: this test would pass by luck if the order were still the
        // backend's.
        src.put("snapshots/aaa/rank_0.pack", b"pack").unwrap();
        src.put("snapshots/zzz/rank_0.pack", b"pack").unwrap();
        src.put(".ravex-owner", b"{}").unwrap();
        src.put("manifest.json", b"{\"snapshots\":[\"aaa\",\"zzz\"]}")
            .unwrap();

        let remote = Arc::new(RecordingRemote::new(Arc::clone(&dst)));
        let remote_dyn: Arc<dyn StorageBackend> = Arc::clone(&remote) as Arc<dyn StorageBackend>;

        sync_store(&src, &remote_dyn).unwrap();

        let writes = remote.writes.lock().unwrap().clone();
        assert_eq!(
            writes.last().map(String::as_str),
            Some(MANIFEST),
            "the manifest must go up last, got {writes:?}"
        );
        assert!(
            writes.contains(&".ravex-owner".to_string()),
            "a root file that is not the manifest still has to be pushed, got {writes:?}"
        );
        assert_eq!(
            writes.iter().filter(|w| w.as_str() == MANIFEST).count(),
            1,
            "the manifest goes up once, not once per pass: {writes:?}"
        );
    }

    /// A sync can die at any point. Ordering is what decides whether the
    /// destination is then *behind* or *broken*: without a manifest the bucket
    /// holds no checkpoint, which costs progress; with one that names absent
    /// packs it holds a checkpoint that does not load.
    #[test]
    fn a_sync_cut_short_leaves_no_manifest_rather_than_a_broken_one() {
        let (_s, _d, src, dst) = two_stores();

        src.put("snapshots/aaa/rank_0.pack", b"pack").unwrap();
        src.put("manifest.json", b"{\"snapshots\":[\"aaa\"]}").unwrap();

        let remote = Arc::new(RecordingRemote::refusing(Arc::clone(&dst), MANIFEST));
        let remote_dyn: Arc<dyn StorageBackend> = Arc::clone(&remote) as Arc<dyn StorageBackend>;

        assert!(
            sync_store(&src, &remote_dyn).is_err(),
            "a refused manifest is a failed sync and has to be reported"
        );
        assert!(
            dst.exists("snapshots/aaa/rank_0.pack").unwrap(),
            "the data that did make it stays"
        );
        assert!(
            !dst.exists(MANIFEST).unwrap_or(false),
            "nothing claims the destination holds a checkpoint"
        );
    }

    /// GPU-530. A forced sync whose manifest did not go up sends none of the
    /// deletes the window queued: the remote's manifest still names the files
    /// this disk evicted, and deleting them left a bucket whose checkpoint
    /// did not load.
    #[test]
    fn a_failed_forced_sync_deletes_nothing_the_remote_still_names() {
        let (_a, _b, local, dst) = two_stores();
        saved_with(&local, &[1, 2, 3], Some(2));
        sync_store(&local, &dst).unwrap();
        let before = whole_on(&dst);
        let first: HashSet<String> = dst.list("snapshots").unwrap().into_iter().collect();

        // The window moves on and evicts here what the remote's manifest names.
        saved_with(&local, &[4, 5], Some(2));
        let deletes = Arc::new(PendingDeletes::default());
        for file in first.iter().filter(|f| local.get(f).is_err()) {
            deletes.push(file.clone());
        }
        assert!(!deletes.keys.lock().unwrap().is_empty());

        let remote: Arc<dyn StorageBackend> = Arc::new(RecordingRemote::refusing(Arc::clone(&dst), MANIFEST));
        assert!(sync_all(&local, &remote, &deletes, &Mutex::new(None), None).is_err());

        // `whole_on` checks that every file the manifest names is still there.
        assert_eq!(whole_on(&dst), before);
        assert!(!deletes.keys.lock().unwrap().is_empty(), "the deletes were dropped, not kept for the next sync");
    }

    /// A remote that refuses every write after the first manifest: a forced
    /// sync killed as soon as the first manifest is up.
    struct DiesAfterManifest {
        inner: Arc<dyn StorageBackend>,
        dead: std::sync::atomic::AtomicBool,
    }

    impl StorageBackend for DiesAfterManifest {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            if self.dead.load(Ordering::SeqCst) {
                return Err(MoonclipError::Storage(format!("killed before {rel_path}")));
            }
            self.inner.put(rel_path, data)?;
            if rel_path == MANIFEST {
                self.dead.store(true, Ordering::SeqCst);
            }
            Ok(())
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            self.inner.get(rel_path)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.inner.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.inner.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            self.inner.list(prefix)
        }
    }

    /// GPU-530. The forced sync puts up the newest checkpoint and a manifest
    /// naming it before the rest of the store: killed right after that first
    /// manifest, the remote resumes from the newest step. In listing order
    /// the manifest came after every other file, and a SIGKILL on a slow link
    /// lost the exit checkpoint.
    #[test]
    fn a_forced_sync_puts_up_the_newest_checkpoint_first() {
        let (_a, _b, local, dst) = two_stores();
        saved(&local, &[1, 2, 3, 4, 5, 6, 7, 8]);
        local.put(".ravex-owner", b"{}").unwrap();
        let remote: Arc<dyn StorageBackend> = Arc::new(DiesAfterManifest {
            inner: Arc::clone(&dst),
            dead: std::sync::atomic::AtomicBool::new(false),
        });

        assert!(sync_all(&local, &remote, &nothing_deleted(), &Mutex::new(None), None).is_err());

        let named = whole_on(&dst);
        assert_eq!(named.iter().max(), Some(&8), "the remote does not resume from the newest: {named:?}");
        assert!(named.len() < 8, "the whole store went up before the first manifest: {named:?}");
    }

    /// A store is not only its manifest and its snapshots. Ravex writes an
    /// owner record beside them — which run wrote this store, and on which
    /// machine — and that record is the only thing able to tell a store
    /// belonging to this history from one left by an earlier run at the same
    /// prefix. A restore that dropped it would hand back a store nobody can
    /// attribute, which is the situation the record exists to end.
    #[test]
    fn a_restore_brings_back_the_whole_store_not_only_the_snapshots() {
        let (_s, _d, remote, local) = two_stores();

        remote.put(MANIFEST, b"{\"snapshots\":[\"aaa\"]}").unwrap();
        remote.put("snapshots/aaa/rank_0.pack", b"pack").unwrap();
        remote.put(".ravex-owner", b"{\"run_id\":\"run-abc\"}").unwrap();

        assert!(restore_from_remote(&local, &remote).unwrap());

        assert_eq!(local.get(".ravex-owner").unwrap(), b"{\"run_id\":\"run-abc\"}");
        assert_eq!(local.get("snapshots/aaa/rank_0.pack").unwrap(), b"pack");
        assert_eq!(local.get(MANIFEST).unwrap(), b"{\"snapshots\":[\"aaa\"]}");
    }

    /// Nothing in the bucket means nothing to restore, and in particular no
    /// half-store left on the local disk for the resume to trip over.
    #[test]
    fn a_restore_from_an_empty_remote_reports_nothing_and_writes_nothing() {
        let (_s, _d, remote, local) = two_stores();
        remote.put("snapshots/aaa/rank_0.pack", b"orphan").unwrap();

        assert!(
            !restore_from_remote(&local, &remote).unwrap(),
            "without a manifest there is no checkpoint to claim"
        );
        assert!(
            !local.exists("snapshots/aaa/rank_0.pack").unwrap_or(false),
            "and no reason to have paid for the download"
        );
    }

    /// GPU-208: the walk hands back what it did instead of printing it, so
    /// the caller can keep a metrics chunk's sync out of the log. The counts
    /// have to be right for the line a checkpoint's sync still prints.
    #[test]
    fn a_sync_reports_what_it_copied_and_skipped() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let src: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(src_dir.path()).unwrap());
        let dst: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(dst_dir.path()).unwrap());

        src.put("metrics/x/000000.jsonl", b"{}\n").unwrap();
        let first = sync_prefix(&src, &dst, "metrics/x").unwrap();
        assert_eq!(first, Copied { synced: 1, skipped: 0, vanished: 0, bytes: 0 });

        src.put("metrics/x/000001.jsonl", b"{}\n").unwrap();
        let second = sync_prefix(&src, &dst, "metrics/x").unwrap();
        assert_eq!(second, Copied { synced: 1, skipped: 1, vanished: 0, bytes: 0 });
    }

    /// A destination that counts the questions a sync asks it, and in its
    /// writes how many and how many bytes are in flight at once.
    struct Watched {
        inner: Arc<dyn StorageBackend>,
        exists_calls: AtomicUsize,
        list_calls: AtomicUsize,
        writing: Mutex<(usize, u64)>,
        most_at_once: Mutex<(usize, u64)>,
    }

    impl Watched {
        fn new(inner: Arc<dyn StorageBackend>) -> Self {
            Watched {
                inner,
                exists_calls: AtomicUsize::new(0),
                list_calls: AtomicUsize::new(0),
                writing: Mutex::new((0, 0)),
                most_at_once: Mutex::new((0, 0)),
            }
        }
    }

    impl StorageBackend for Watched {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            {
                let mut writing = self.writing.lock().unwrap();
                writing.0 += 1;
                writing.1 += data.len() as u64;
                let mut most = self.most_at_once.lock().unwrap();
                most.0 = most.0.max(writing.0);
                most.1 = most.1.max(writing.1);
            }
            // Long enough that transfers started together overlap here.
            std::thread::sleep(std::time::Duration::from_millis(20));
            let result = self.inner.put(rel_path, data);
            let mut writing = self.writing.lock().unwrap();
            writing.0 -= 1;
            writing.1 -= data.len() as u64;
            result
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            self.inner.get(rel_path)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.exists_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.inner.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            self.list_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.list(prefix)
        }
    }

    /// A source whose listing gives no sizes, as a backend that would need a
    /// request per file to learn them does.
    struct Unsized(Arc<dyn StorageBackend>);

    impl StorageBackend for Unsized {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            self.0.put(rel_path, data)
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            self.0.get(rel_path)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.0.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.0.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            self.0.list(prefix)
        }
    }

    /// GPU-235: what the destination holds comes from one listing. It was an
    /// `exists` per file, 303 requests of the 535 a node sent closing a toy
    /// run on R2.
    #[test]
    fn a_sync_lists_the_destination_once_instead_of_asking_per_file() {
        let (_s, _d, src, dst) = two_stores();
        for i in 0..20 {
            src.put(&format!("snapshots/s{i}/rank_0.pack"), b"pack").unwrap();
        }
        for i in 0..5 {
            dst.put(&format!("snapshots/s{i}/rank_0.pack"), b"pack").unwrap();
        }
        let watched = Arc::new(Watched::new(Arc::clone(&dst)));
        let to: Arc<dyn StorageBackend> = Arc::clone(&watched) as _;

        let copied = sync_prefix(&src, &to, "snapshots").unwrap();

        assert_eq!(copied, Copied { synced: 15, skipped: 5, vanished: 0, bytes: 0 });
        assert_eq!(watched.exists_calls.load(Ordering::Relaxed), 0);
        assert_eq!(watched.list_calls.load(Ordering::Relaxed), 1);
        for i in 0..20 {
            assert!(dst.exists(&format!("snapshots/s{i}/rank_0.pack")).unwrap());
        }
    }

    /// GPU-614: the last sync lists the bucket once to say what it lacks, and
    /// the newest checkpoint starts from that listing instead of asking again.
    /// Four: that one, one after each of the checkpoint's two rounds, and the
    /// store's own after them, each needing what the bucket holds by then.
    #[test]
    fn the_last_sync_lists_the_bucket_once_for_the_checkpoint() {
        let (_a, _b, local, inner) = two_stores();
        saved(&local, &[1, 2, 3]);
        let watched = Arc::new(Watched::new(inner));
        let remote: Arc<dyn StorageBackend> = Arc::clone(&watched) as _;
        let config = RemoteSyncConfig { sync_every_n_saves: 0 };
        let mut syncer = RemoteSyncer::new(Arc::clone(&local), remote, config, nothing_deleted());
        syncer.sync_now().unwrap();
        syncer.shutdown();
        assert_eq!(watched.list_calls.load(Ordering::Relaxed), 4);
    }

    /// Several files go at once, every one of them arrives whole, and the
    /// bytes being written never pass the budget.
    #[test]
    fn transfers_overlap_under_the_memory_budget() {
        let (_s, _d, src, dst) = two_stores();
        let mut files = Vec::new();
        for i in 0..24 {
            let key = format!("snapshots/s{i}/rank_0.pack");
            src.put(&key, &[i as u8; 100]).unwrap();
            files.push((key, Some(100)));
        }
        let watched = Arc::new(Watched::new(Arc::clone(&dst)));
        let to: Arc<dyn StorageBackend> = Arc::clone(&watched) as _;

        let (synced, vanished) = copy_files(&src, &to, &files, 8, 350).unwrap();

        assert_eq!((synced, vanished), (24, 0));
        for (i, (key, _)) in files.iter().enumerate() {
            assert_eq!(dst.get(key).unwrap(), vec![i as u8; 100]);
        }
        let (count, bytes) = *watched.most_at_once.lock().unwrap();
        assert!(count > 1, "the transfers never overlapped");
        assert!(bytes <= 350, "{bytes} bytes in flight against a budget of 350");
    }

    /// A source that refuses to read a file whole and keeps the largest piece
    /// it was asked for.
    struct PiecesOnly {
        inner: Arc<dyn StorageBackend>,
        largest: Mutex<usize>,
    }

    impl StorageBackend for PiecesOnly {
        fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
            self.inner.put(rel_path, data)
        }
        fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
            Err(MoonclipError::Storage(format!("{rel_path} was read whole")))
        }
        fn get_range(&self, rel_path: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
            let mut largest = self.largest.lock().unwrap();
            *largest = (*largest).max(len);
            self.inner.get_range(rel_path, offset, len)
        }
        fn exists(&self, rel_path: &str) -> Result<bool> {
            self.inner.exists(rel_path)
        }
        fn delete(&self, rel_path: &str) -> Result<()> {
            self.inner.delete(rel_path)
        }
        fn list(&self, prefix: &str) -> Result<Vec<String>> {
            self.inner.list(prefix)
        }
    }

    /// GPU-610: a file larger than a piece is copied a piece at a time and
    /// arrives byte for byte - unpadded on a store that pads its own writes;
    /// one gone before it is read is counted as vanished and leaves nothing.
    #[test]
    fn a_large_file_is_copied_a_piece_at_a_time() {
        let src_dir = tempfile::tempdir().unwrap();
        let dst_dir = tempfile::tempdir().unwrap();
        let inner: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(src_dir.path()).unwrap());
        // Padded to a page, like the store a download lands in.
        let dst: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dst_dir.path()).unwrap());
        let data: Vec<u8> = (0..COPY_PIECE * 4 + 1001).map(|i| (i * 7 % 251) as u8).collect();
        inner.put("snapshots/s1/rank_0.pack", &data).unwrap();
        let source = Arc::new(PiecesOnly { inner, largest: Mutex::new(0) });
        let from: Arc<dyn StorageBackend> = Arc::clone(&source) as _;
        let size = data.len() as u64;
        let files = vec![
            ("snapshots/s1/rank_0.pack".to_string(), Some(size)),
            ("snapshots/s2/rank_0.pack".to_string(), Some(size)),
        ];

        let (synced, vanished) = copy_files(&from, &dst, &files, 2, IN_FLIGHT_BYTES).unwrap();

        assert_eq!((synced, vanished), (1, 1));
        assert!(dst.get("snapshots/s1/rank_0.pack").unwrap() == data, "the copy is not the file");
        assert!(!dst.exists("snapshots/s2/rank_0.pack").unwrap());
        assert_eq!(*source.largest.lock().unwrap(), COPY_PIECE);
    }

    /// A file of unknown size takes the whole budget, so it is written alone:
    /// it could be a pack of tens of gigabytes.
    #[test]
    fn a_file_of_unknown_size_is_copied_alone() {
        let (_s, _d, src, dst) = two_stores();
        for i in 0..12 {
            src.put(&format!("snapshots/s{i}/rank_0.pack"), b"pack").unwrap();
        }
        let from: Arc<dyn StorageBackend> = Arc::new(Unsized(Arc::clone(&src)));
        let watched = Arc::new(Watched::new(Arc::clone(&dst)));
        let to: Arc<dyn StorageBackend> = Arc::clone(&watched) as _;

        let copied = sync_prefix(&from, &to, "snapshots").unwrap();

        assert_eq!(copied.synced, 12);
        assert_eq!(watched.most_at_once.lock().unwrap().0, 1);
    }

    /// A destination that refuses one file fails the sync, with every
    /// transfer running: an upload that did not happen is a checkpoint at
    /// risk and has to be reported.
    #[test]
    fn a_refused_file_among_many_fails_the_sync() {
        let (_s, _d, src, dst) = two_stores();
        for i in 0..16 {
            src.put(&format!("snapshots/s{i:02}/rank_0.pack"), b"pack").unwrap();
        }
        let remote = Arc::new(RecordingRemote::refusing(Arc::clone(&dst), "snapshots/s07/rank_0.pack"));
        let to: Arc<dyn StorageBackend> = Arc::clone(&remote) as _;

        assert!(sync_prefix(&src, &to, "snapshots").is_err());
    }

    /// Every queued delete reaches the remote when several go at once, and the
    /// queue is empty afterwards.
    #[test]
    fn many_queued_deletes_all_reach_the_remote() {
        let (_s, _d, _src, dst) = two_stores();
        let deletes = Arc::new(PendingDeletes::default());
        for i in 0..40 {
            let key = format!("snapshots/s{i}/rank_0.pack");
            dst.put(&key, b"old").unwrap();
            deletes.push(key);
        }

        apply_deletes(&dst, &deletes);

        for i in 0..40 {
            assert!(!dst.exists(&format!("snapshots/s{i}/rank_0.pack")).unwrap());
        }
        assert!(deletes.keys.lock().unwrap().is_empty());
    }

    /// A delete the remote refused is asked for again at the next pass: once
    /// dropped, nothing ever named the object again (GPU-477).
    #[test]
    fn a_delete_the_remote_refused_waits_for_the_next_pass() {
        struct Flaky {
            inner: Arc<dyn StorageBackend>,
            down: std::sync::atomic::AtomicBool,
        }
        impl StorageBackend for Flaky {
            fn put(&self, rel_path: &str, data: &[u8]) -> Result<()> {
                self.inner.put(rel_path, data)
            }
            fn get(&self, rel_path: &str) -> Result<Vec<u8>> {
                self.inner.get(rel_path)
            }
            fn get_range(&self, rel_path: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
                self.inner.get_range(rel_path, offset, len)
            }
            fn exists(&self, rel_path: &str) -> Result<bool> {
                self.inner.exists(rel_path)
            }
            fn delete(&self, rel_path: &str) -> Result<()> {
                if self.down.load(Ordering::SeqCst) {
                    return Err(crate::error::MoonclipError::Storage("503".into()));
                }
                self.inner.delete(rel_path)
            }
            fn list(&self, prefix: &str) -> Result<Vec<String>> {
                self.inner.list(prefix)
            }
        }

        let (_s, _d, _src, dst) = two_stores();
        let flaky = Arc::new(Flaky { inner: dst.clone(), down: std::sync::atomic::AtomicBool::new(true) });
        let remote: Arc<dyn StorageBackend> = flaky.clone();
        let deletes = Arc::new(PendingDeletes::default());
        for i in 0..5 {
            let key = format!("snapshots/s{i}/rank_0.pack");
            dst.put(&key, b"old").unwrap();
            deletes.push(key);
        }

        apply_deletes(&remote, &deletes);
        assert_eq!(deletes.keys.lock().unwrap().len(), 5);

        flaky.down.store(false, Ordering::SeqCst);
        apply_deletes(&remote, &deletes);
        assert!(deletes.keys.lock().unwrap().is_empty());
        assert!(!dst.exists("snapshots/s0/rank_0.pack").unwrap());
    }

    /// Only `debug` turns the quiet syncs' lines back on; anything else, or
    /// nothing, leaves them off.
    #[test]
    fn moonclip_log_debug_is_the_only_verbose_setting() {
        assert!(is_debug_level(Some("debug")));
        assert!(is_debug_level(Some("DEBUG")));
        assert!(is_debug_level(Some(" debug ")));
        assert!(!is_debug_level(None));
        assert!(!is_debug_level(Some("")));
        assert!(!is_debug_level(Some("info")));
        assert!(!is_debug_level(Some("1")));
    }

    /// A quiet sync is quiet only in the log: the caller's files still reach
    /// the remote.
    #[test]
    fn a_quiet_sync_still_uploads() {
        let local_dir = tempfile::tempdir().unwrap();
        let remote_dir = tempfile::tempdir().unwrap();
        let local: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(local_dir.path()).unwrap());
        let remote: Arc<dyn StorageBackend> =
            Arc::new(LocalStorage::new_unaligned(remote_dir.path()).unwrap());
        local.put("metrics/x/000000.jsonl", b"{}\n").unwrap();

        let mut syncer = RemoteSyncer::new(
            Arc::clone(&local),
            Arc::clone(&remote),
            RemoteSyncConfig::default(),
            nothing_deleted(),
        );
        syncer.sync_prefix("metrics/x/000000.jsonl").unwrap();
        syncer.shutdown();

        assert_eq!(remote.get("metrics/x/000000.jsonl").unwrap(), b"{}\n");
    }
}
