//! The bugs Moonclip has fixed, as properties over random histories.
//!
//! Each fix in the CHANGELOG was one sequence of saves, pins, merges, syncs and
//! reopenings that left a store that could not be restored, or restored the
//! wrong thing. The regression tests next to each fix replay that one
//! sequence; these generate thousands of them and check, after every step,
//! what every one of those fixes promised:
//!
//! - the newest checkpoint is the last one saved, and loads to its tensors:
//!   retention never threw it away (GPU-141), nor did a resumed run that went
//!   back in steps (GPU-530);
//! - every snapshot the store lists loads to the tensors saved under it: no
//!   delta outlives its full (GPU-206), a merge across compressions decodes
//!   each with its own codec (GPU-462), a tensor the model gained or lost is
//!   neither dropped nor brought back by a merge, and tied tensors read back
//!   whatever their order (0.0.6);
//! - a pin holds through retention and merges (GPU-154, GPU-468);
//! - a store reopened with another retention is kept by the new one (GPU-418),
//!   rollback fulls included (0.0.6, `max_rollback_snapshots`);
//! - a store whose manifest is lost is rebuilt from its packs, merged ones
//!   included (0.0.6), and a save a crash left half-announced does not stay
//!   (GPU-479);
//! - the remote after a sync restores to the local newest, and after a sync
//!   that failed half-way still restores to something saved, never to a
//!   manifest naming files that are gone (GPU-422, GPU-477, GPU-530);
//! - a remote that lost any of its files restores whole or not at all
//!   (GPU-206);
//! - no half-written file reaches the remote (GPU-262), and a caller's files
//!   beside the checkpoints come back as they were (0.1.4);
//! - ranks sharing a store each load their own shard, on every rank
//!   (GPU-316, 0.0.6);
//! - a panic inside a save leaves a manager that still saves (0.1.0);
//! - a corrupted byte on disk is an error at load, never wrong data (GPU-462,
//!   GPU-468).
//!
//! Snapshots are identified by a sequence number in their metadata, not by
//! id: a merge may publish what it folded under a new one.
//!
//! `PROPTEST_CASES` raises the count for a longer hunt; a failure prints the
//! shrunk history, which goes into a regression test of its own.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use moonclip::coordinator::{Coordinator, CoordinatorConfig};
use moonclip::error::{MoonclipError, Result};
use moonclip::manifest::{CompressionAlgo, LineageConfig, RetentionPolicy};
use moonclip::merger::MergerConfig;
use moonclip::remote_sync::RemoteSyncConfig;
use moonclip::storage::{LocalStorage, PartSink, StorageBackend};
use moonclip::tensor::TensorData;
use proptest::prelude::*;

/// A remote whose link drops part-way through a sync: `puts_left` writes go
/// through, then every one is refused, and deletes with them if
/// `deletes_fail`. Reads keep working: the failures that lost checkpoints were
/// a sync that read the remote and then wrote only part of what it planned -
/// the manifest refused and the deletes not (GPU-530), or the deletes refused
/// (GPU-477).
struct Flaky {
    inner: LocalStorage,
    puts_left: Mutex<usize>,
    deletes_fail: AtomicBool,
}

impl Flaky {
    fn new(dir: &std::path::Path) -> Arc<Self> {
        Arc::new(Flaky { inner: LocalStorage::new(dir).unwrap(), puts_left: Mutex::new(usize::MAX), deletes_fail: AtomicBool::new(false) })
    }
    fn check(&self) -> Result<()> {
        let mut left = self.puts_left.lock().unwrap();
        match left.checked_sub(1) {
            Some(n) => { *left = n; Ok(()) }
            None => Err(MoonclipError::Storage("remote down".into())),
        }
    }
    fn check_delete(&self) -> Result<()> {
        if self.deletes_fail.load(Ordering::SeqCst) {
            Err(MoonclipError::Storage("remote down".into()))
        } else {
            Ok(())
        }
    }
}

impl StorageBackend for Flaky {
    fn put(&self, p: &str, d: &[u8]) -> Result<()> { self.check()?; self.inner.put(p, d) }
    fn put_parts(&self, p: &str, parts: &[&[u8]]) -> Result<()> { self.check()?; self.inner.put_parts(p, parts) }
    fn put_streamed(&self, p: &str, fill: &mut dyn FnMut(&mut dyn PartSink) -> Result<()>) -> Result<()> {
        self.check()?;
        self.inner.put_streamed(p, fill)
    }
    fn put_exact(&self, p: &str, d: &[u8]) -> Result<()> { self.check()?; self.inner.put_exact(p, d) }
    fn get(&self, p: &str) -> Result<Vec<u8>> { self.inner.get(p) }
    fn get_range(&self, p: &str, o: u64, l: usize) -> Result<Vec<u8>> { self.inner.get_range(p, o, l) }
    fn exists(&self, p: &str) -> Result<bool> { self.inner.exists(p) }
    fn delete(&self, p: &str) -> Result<()> { self.check_delete()?; self.inner.delete(p) }
    fn remove_dir(&self, p: &str) -> Result<()> { self.check_delete()?; self.inner.remove_dir(p) }
    fn list(&self, p: &str) -> Result<Vec<String>> { self.inner.list(p) }
    fn sweep_partials(&self, p: &str, t: std::time::Duration) -> Result<u64> { self.inner.sweep_partials(p, t) }
    fn list_sized(&self, p: &str) -> Result<Vec<(String, Option<u64>)>> { self.inner.list_sized(p) }
}

/// The local disk, panicking at its `panic_at`-th write: a bug in a codec or
/// an allocation failing inside a save. Until 0.1.0 a panic there poisoned the
/// manifest lock and every later call on the manager failed.
struct Panicky {
    inner: LocalStorage,
    writes: AtomicUsize,
    panic_at: usize,
}

impl Panicky {
    fn tick(&self) {
        if self.writes.fetch_add(1, Ordering::SeqCst) + 1 == self.panic_at {
            panic!("injected panic at write {}", self.panic_at);
        }
    }
}

impl StorageBackend for Panicky {
    fn put(&self, p: &str, d: &[u8]) -> Result<()> { self.tick(); self.inner.put(p, d) }
    fn put_parts(&self, p: &str, parts: &[&[u8]]) -> Result<()> { self.tick(); self.inner.put_parts(p, parts) }
    fn put_streamed(&self, p: &str, fill: &mut dyn FnMut(&mut dyn PartSink) -> Result<()>) -> Result<()> {
        self.tick();
        self.inner.put_streamed(p, fill)
    }
    fn put_exact(&self, p: &str, d: &[u8]) -> Result<()> { self.tick(); self.inner.put_exact(p, d) }
    fn get(&self, p: &str) -> Result<Vec<u8>> { self.inner.get(p) }
    fn get_range(&self, p: &str, o: u64, l: usize) -> Result<Vec<u8>> { self.inner.get_range(p, o, l) }
    fn exists(&self, p: &str) -> Result<bool> { self.inner.exists(p) }
    fn delete(&self, p: &str) -> Result<()> { self.inner.delete(p) }
    fn remove_dir(&self, p: &str) -> Result<()> { self.inner.remove_dir(p) }
    fn list(&self, p: &str) -> Result<Vec<String>> { self.inner.list(p) }
    fn sweep_partials(&self, p: &str, t: std::time::Duration) -> Result<u64> { self.inner.sweep_partials(p, t) }
    fn list_sized(&self, p: &str) -> Result<Vec<(String, Option<u64>)>> { self.inner.list_sized(p) }
}

#[derive(Debug, Clone)]
struct Settings {
    full_every: u64,
    max_fulls: usize,
    max_deltas: usize,
    max_total: Option<usize>,
    window: Option<u64>,
    zstd: bool,
    /// Rollback fulls every this many steps, at most this many kept.
    rollback: Option<(u64, usize)>,
    keep_every: Option<u64>,
}

impl Settings {
    fn plain(full_every: u64, zstd: bool) -> Self {
        Settings { full_every, max_fulls: 3, max_deltas: 5, max_total: None, window: None, zstd, rollback: None, keep_every: None }
    }
}

#[derive(Debug, Clone)]
enum Op {
    /// Save at the step after the newest, or `back` steps before it: a run
    /// resumed from an older checkpoint. `change` is how many of the 64
    /// chunks differ from the previous save, so deltas do and don't pay off;
    /// `layout` which tensors the model has and in what order (see `tensors`).
    Save { back: Option<u64>, change: usize, layout: u8 },
    Pin(usize),
    Unpin(usize),
    Merge,
    /// Reduce the store to its newest, its pins and one step asked for (GPU-644).
    Compact(usize),
    /// With `fail_after`, the link drops after that many writes of the sync.
    Sync { fail_after: Option<usize>, deletes_fail: bool },
    /// Drop the coordinator and open the store again, as a resumed run does.
    Reopen(Settings),
    /// Leave in the store what a killed write leaves (GPU-262).
    Leftovers,
    /// Lose `manifest.json` and open the store again: it is rebuilt from the
    /// descriptors in the packs.
    LoseManifest,
    /// Announce a snapshot and die before writing it, then open again
    /// (GPU-479).
    CrashMidSave,
    /// Die after a save wrote its packs and `ranks.json` but before its
    /// journal record, then open again: the record is lost, the snapshot is
    /// a directory nothing names, and recovery rebuilds it (GPU-566).
    LoseJournalTail,
}

fn settings() -> impl Strategy<Value = Settings> {
    (
        (1u64..12, 1usize..4, 0usize..5, prop::option::of(1usize..8)),
        (prop::option::of(1u64..20), any::<bool>(), prop::option::weighted(0.3, (1u64..6, 0usize..3)), prop::option::weighted(0.3, 1u64..9)),
    )
        .prop_map(|((full_every, max_fulls, max_deltas, max_total), (window, zstd, rollback, keep_every))| Settings {
            full_every, max_fulls, max_deltas, max_total, window, zstd, rollback, keep_every,
        })
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        8 => (prop::option::weighted(0.15, 0u64..6), 0usize..64, any::<u8>())
            .prop_map(|(back, change, layout)| Op::Save { back, change, layout }),
        1 => any::<usize>().prop_map(Op::Pin),
        1 => any::<usize>().prop_map(Op::Unpin),
        1 => Just(Op::Merge),
        1 => any::<usize>().prop_map(Op::Compact),
        2 => (prop::option::weighted(0.5, 0usize..12), any::<bool>())
            .prop_map(|(fail_after, deletes_fail)| Op::Sync { fail_after, deletes_fail }),
        1 => settings().prop_map(Op::Reopen),
        1 => Just(Op::Leftovers),
        1 => Just(Op::LoseManifest),
        1 => Just(Op::CrashMidSave),
        1 => Just(Op::LoseJournalTail),
    ]
}

const CHUNK: usize = 256;

/// What a snapshot holds, name by name.
type State = BTreeMap<String, Vec<u8>>;

/// The tensors of one save, and what a load must give back. `w` changes by
/// the chunk, `b` never: it is stored skipped or aliased once a base exists.
/// `layout` bit 0 adds `head`, new at every save: a tensor the model gains
/// and loses from one save to the next. Bit 1 adds `w_tied`, a copy of `w`
/// stored as an alias. Bit 2 hands them over in reverse order, which is what
/// broke tied weights (0.0.6).
fn tensors(w: &[u8], layout: u8, seq: u64) -> (Vec<TensorData>, State) {
    let t = |name: &str, data: Vec<u8>| TensorData { name: name.into(), shape: vec![data.len()], dtype: "uint8".into(), data };
    let mut out = vec![t("w", w.to_vec()), t("b", vec![7; CHUNK])];
    if layout & 1 != 0 {
        out.push(t("head", vec![seq as u8 ^ 0x5a; 2 * CHUNK]));
    }
    if layout & 2 != 0 {
        out.push(t("w_tied", w.to_vec()));
    }
    if layout & 4 != 0 {
        out.reverse();
    }
    let state = out.iter().map(|t| (t.name.clone(), t.data.clone())).collect();
    (out, state)
}

fn config(s: &Settings, merger: Option<(usize, usize)>, async_save: bool, remote: &Arc<Flaky>) -> CoordinatorConfig {
    CoordinatorConfig {
        compression: if s.zstd { CompressionAlgo::Zstd { level: 1 } } else { CompressionAlgo::None },
        retention: RetentionPolicy {
            max_full_snapshots: s.max_fulls,
            max_deltas_per_full: s.max_deltas,
            full_snapshot_every_steps: s.full_every,
            max_total_snapshots: s.max_total,
            window_steps: s.window,
        },
        // Off unless asked for: the default keeps one every 10000 steps.
        lineage: LineageConfig {
            rollback_interval_steps: s.rollback.map_or(0, |r| r.0),
            max_rollback_snapshots: s.rollback.map_or(0, |r| r.1),
        },
        merger: merger.map(|(stride, max_chain_depth)| MergerConfig { stride, max_chain_depth }),
        keep_every: s.keep_every,
        remote_storage: Some(Arc::clone(remote) as Arc<dyn StorageBackend>),
        // Only `sync_now`: the remote's state is then a function of the history.
        remote_sync: Some(RemoteSyncConfig { sync_every_n_saves: 0 }),
        async_save,
        ..Default::default()
    }
}

fn as_state(loaded: HashMap<String, Vec<u8>>) -> State {
    loaded.into_iter().collect()
}

/// Which saves `state` is, for a failure message: the bytes themselves are
/// kilobytes.
fn which_save(state: &State, saved: &BTreeMap<u64, State>) -> String {
    let seqs: Vec<u64> = saved.iter().filter(|(_, v)| *v == state).map(|(k, _)| *k).collect();
    if seqs.is_empty() {
        let names: Vec<_> = state.keys().collect();
        format!("tensors never saved together ({names:?})")
    } else {
        format!("the tensors of seq {seqs:?}")
    }
}

/// The store as (step, full or delta, seq), oldest first, for a failure message.
fn listing(coord: &Coordinator) -> String {
    coord.list_snapshots().iter()
        .map(|i| format!("{}{}#{}", i.step, if i.is_delta { "d" } else { "F" }, i.metadata.get("seq").map_or("?", |s| s)))
        .collect::<Vec<_>>().join(" ")
}

fn seq_of(meta: &HashMap<String, String>) -> u64 {
    meta["seq"].parse().unwrap()
}

/// Every snapshot `coord` lists loads to the tensors saved under its sequence
/// number, and the newest loads to `newest`'s, when one is given.
fn check_store(coord: &Coordinator, saved: &BTreeMap<u64, State>, newest: Option<u64>) -> std::result::Result<(), TestCaseError> {
    let listed = coord.list_snapshots();
    for info in &listed {
        let seq = seq_of(&info.metadata);
        let got = match coord.load(info.id) {
            Ok(got) => as_state(got),
            // Folded by the merger since the listing: no longer there to load.
            Err(MoonclipError::NotFound(_))
                if !coord.list_snapshots().iter().any(|i| i.id == info.id) => continue,
            Err(e) => return Err(TestCaseError::fail(format!("step {} (seq {seq}) listed but does not load: {e}", info.step))),
        };
        prop_assert!(got == saved[&seq], "step {} (seq {}) loads {}", info.step, seq, which_save(&got, saved));
    }
    if let Some(seq) = newest {
        // By content, not id: the merger may republish the newest under a new
        // one between any two calls.
        let (_, data) = coord.load_latest().map_err(|e| TestCaseError::fail(format!("load_latest: {e}")))?;
        let data = as_state(data);
        prop_assert!(data == saved[&seq], "the newest is not the last save (seq {}): it loads {}; store {}, pinned {:?}",
            seq, which_save(&data, saved), listing(coord), coord.pinned_steps());
    }
    Ok(())
}

/// What a new machine restores from `remote`: the store, its newest tensors
/// and their seq, or None if it finds nothing. No merger runs there, so the id
/// `load_latest` answers is still in the listing.
type Restored = Option<(Coordinator, State, u64)>;

fn restore(remote: &Arc<Flaky>, s: &Settings) -> std::result::Result<(tempfile::TempDir, Restored), TestCaseError> {
    let dir = tempfile::tempdir().unwrap();
    let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
    let coord = Coordinator::new(local, config(s, None, false, remote)).unwrap();
    let found = coord.restore_from_remote().map_err(|e| TestCaseError::fail(format!("restore: {e}")))?;
    if !found {
        return Ok((dir, None));
    }
    let (id, data) = coord.load_latest().map_err(|e| TestCaseError::fail(format!("restored store does not load: {e}")))?;
    let seq = coord.list_snapshots().iter().find(|i| i.id == id).map(|i| seq_of(&i.metadata)).unwrap();
    Ok((dir, Some((coord, as_state(data), seq))))
}

/// `run_ops`, with the history and the store after each step in the failure:
/// the merger runs on its own thread, so a failure may not replay, and then
/// proptest cannot shrink it - the trace is what is left to read.
fn run(start: Settings, merger: Option<(usize, usize)>, async_save: bool, ops: Vec<Op>) -> std::result::Result<(), TestCaseError> {
    let mut trace = String::new();
    run_ops(start, merger, async_save, ops, &mut trace)
        .map_err(|e| TestCaseError::fail(format!("{e}\nthe history, and the store after each step:{trace}")))
}

fn run_ops(start: Settings, merger: Option<(usize, usize)>, async_save: bool, ops: Vec<Op>, trace: &mut String) -> std::result::Result<(), TestCaseError> {
    let dir = tempfile::tempdir().unwrap();
    let remote_dir = tempfile::tempdir().unwrap();
    let remote = Flaky::new(remote_dir.path());
    let open = |s: &Settings| {
        let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        Coordinator::new(local, config(s, merger, async_save, &remote))
            .map_err(|e| TestCaseError::fail(format!("open: {e}")))
    };

    let mut settings = start;
    let mut coord = open(&settings)?;
    let mut w = vec![0u8; 64 * CHUNK];
    let mut saved: BTreeMap<u64, State> = BTreeMap::new();
    let mut newest: Option<(u64, u64)> = None; // (step, seq)
    let mut seq = 0u64;
    // The seq the remote restores to, as of the last sync.
    let mut remote_seq: Option<u64> = None;
    // Pinned steps as the caller asked for them. `pinned_steps()` only names
    // pins whose snapshot is still there, so a pin a merge or retention threw
    // away would vanish from it as well (GPU-154, GPU-468).
    let mut pins: BTreeSet<u64> = Default::default();

    for op in ops {
        trace.push_str(&format!("\n  {op:?}"));
        match op.clone() {
            Op::Save { back, change, layout } => {
                let step = match (newest, back) {
                    (None, _) => 1,
                    (Some((s, _)), None) => s + 1,
                    (Some((s, _)), Some(b)) => s.saturating_sub(b).max(1),
                };
                seq += 1;
                for c in 0..change {
                    let i = (c * 37 + seq as usize) % 64;
                    w[i * CHUNK..(i + 1) * CHUNK].fill(seq as u8);
                }
                let (data, state) = tensors(&w, layout, seq);
                coord.save(step, data, HashMap::from([("seq".into(), seq.to_string())]))
                    .map_err(|e| TestCaseError::fail(format!("save {step}: {e}")))?;
                saved.insert(seq, state);
                newest = Some((step, seq));
            }
            Op::Pin(i) | Op::Unpin(i) => {
                coord.flush().unwrap();
                let steps: Vec<u64> = coord.list_snapshots().iter().map(|s| s.step).collect();
                if let Some(step) = steps.get(i % steps.len().max(1)) {
                    if matches!(op, Op::Pin(_)) {
                        coord.pin(*step).unwrap();
                        pins.insert(*step);
                    } else {
                        coord.unpin(*step).unwrap();
                        pins.remove(step);
                    }
                }
            }
            // Nothing to merge yet is said, not a failure.
            Op::Merge => match coord.merge_now() {
                Ok(()) | Err(MoonclipError::NotFound(_)) => {}
                Err(e) => return Err(TestCaseError::fail(format!("merge: {e}"))),
            },
            Op::Compact(i) => {
                coord.flush().unwrap();
                let steps: Vec<u64> = coord.list_snapshots().iter().map(|s| s.step).collect();
                let keep: Vec<u64> = steps.get(i % steps.len().max(1)).copied().into_iter().collect();
                match coord.compact(&keep) {
                    Ok(_) if merger.is_none() => {
                        let listed = coord.list_snapshots();
                        let bases: Vec<_> = listed.iter().filter_map(|i| coord.describe(i.id).ok()?.base_snapshot_id).collect();
                        let last = listed.last().map(|i| i.id);
                        for i in &listed {
                            prop_assert!(Some(i.id) == last || keep.contains(&i.step) || pins.contains(&i.step) || bases.contains(&i.id)
                                || coord.pinned_steps().contains(&i.step), "step {} outlived a compaction: {}", i.step, listing(&coord));
                        }
                        for step in &keep {
                            prop_assert!(listed.iter().any(|i| i.step == *step), "step {} asked for is gone: {}", step, listing(&coord));
                        }
                        // It leaves the remote whole too.
                        let (_d, restored) = restore(&remote, &settings)?;
                        let Some((c, w, s)) = restored else { return Err(TestCaseError::fail("nothing on the remote after a compaction")) };
                        prop_assert!(Some(s) == newest.map(|(_, s)| s) || Some(&w) == newest.map(|(_, s)| &saved[&s]), "the remote restores seq {s}");
                        check_store(&c, &saved, None)?;
                        remote_seq = Some(s);
                    }
                    // An empty store, or a merge that got in between.
                    Ok(_) | Err(MoonclipError::NotFound(_)) => {}
                    Err(_) if merger.is_some() => {}
                    Err(e) => return Err(TestCaseError::fail(format!("compact: {e}"))),
                }
            }
            Op::Sync { fail_after, deletes_fail } => {
                coord.flush().unwrap();
                // A refused delete is retried at the next sync (GPU-477): the
                // upload, and so the remote's newest, must not suffer for it.
                let remote_down = fail_after.is_some();
                *remote.puts_left.lock().unwrap() = fail_after.unwrap_or(usize::MAX);
                remote.deletes_fail.store(deletes_fail, Ordering::SeqCst);
                let synced = coord.sync_now();
                *remote.puts_left.lock().unwrap() = usize::MAX;
                remote.deletes_fail.store(false, Ordering::SeqCst);
                for f in remote.list("").unwrap() {
                    prop_assert!(!f.contains(".moonclip-partial") && !f.contains(".tmp"), "a partial file reached the remote: {}", f);
                }
                let (_d, restored) = restore(&remote, &settings)?;
                let restored_seq = restored.as_ref().map(|(_, _, s)| *s);
                match (remote_down, synced, restored) {
                    (false, Ok(()), r) => {
                        let want = newest.map(|(_, s)| &saved[&s]);
                        prop_assert!(r.as_ref().map(|(_, w, _)| w) == want, "a good sync does not restore to the local newest: {}",
                            r.as_ref().map_or("nothing".into(), |(_, w, _)| which_save(w, &saved)));
                        if let Some((c, _, _)) = r { check_store(&c, &saved, None)?; }
                    }
                    (false, Err(e), _) => return Err(TestCaseError::fail(format!("sync with the remote up: {e}"))),
                    // Down: whatever the remote holds still restores to the
                    // tensors saved under it, and every snapshot in it loads.
                    (true, _, Some((c, w, s))) => {
                        prop_assert!(w == saved[&s], "the remote restores seq {} to {}", s, which_save(&w, &saved));
                        check_store(&c, &saved, None)?;
                    }
                    (true, _, None) => {}
                }
                // And no further back than before it: a sync that fails sends
                // no deletes, so it cannot take away the point the remote had.
                // Restore drops what is incomplete, so this is the only place
                // deletes sent too early show: as a resume from further back,
                // or from step 0 (GPU-530). Across the checkpoint syncs a
                // window starts on its own as well: one racing a rewind took
                // the remote back to a point older than its last (GPU-567).
                prop_assert!(restored_seq >= remote_seq, "a failed sync took the remote from seq {:?} back to {:?}", remote_seq, restored_seq);
                remote_seq = restored_seq;
            }
            Op::Reopen(s) => {
                coord.flush().unwrap();
                drop(coord);
                settings = s;
                coord = open(&settings)?;
            }
            Op::Leftovers => {
                std::fs::write(dir.path().join(".tmpAbC123"), b"half").unwrap();
                std::fs::write(dir.path().join(".moonclip-partial-x"), b"half").unwrap();
            }
            Op::LoseManifest => {
                coord.flush().unwrap();
                drop(coord);
                std::fs::remove_file(dir.path().join("manifest.json")).ok();
                coord = open(&settings)?;
            }
            Op::LoseJournalTail => {
                coord.flush().unwrap();
                drop(coord);
                let records: Vec<_> = walkdir::WalkDir::new(dir.path().join("journal")).into_iter()
                    .filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()).map(|e| e.into_path()).collect();
                if let Some(last) = records.iter().max() {
                    std::fs::remove_file(last).unwrap();
                }
                coord = open(&settings)?;
            }
            Op::CrashMidSave => {
                coord.flush().unwrap();
                let step = newest.map_or(1, |(s, _)| s + 1);
                coord.create_snapshot(step, HashMap::from([("seq".into(), "0".into())]))
                    .map_err(|e| TestCaseError::fail(format!("create_snapshot: {e}")))?;
                drop(coord);
                coord = open(&settings)?;
            }
        }
        coord.flush().map_err(|e| TestCaseError::fail(format!("flush: {e}")))?;
        trace.push_str(&format!(" -> {} pinned {:?}", listing(&coord), coord.pinned_steps()));
        check_store(&coord, &saved, newest.map(|(_, s)| s))?;
        let listed = coord.list_snapshots();
        let steps: Vec<u64> = listed.iter().map(|i| i.step).collect();
        for step in &pins {
            prop_assert!(steps.contains(step), "pinned step {} is gone: store {}", step, listing(&coord));
        }
        // A save of step s drops the history a rewind left at s or later,
        // but for a pin and the full a kept delta is computed against
        // (GPU-530). Without a merger only: one already folding that history
        // may still publish over it, until the next save (see the shortcut in
        // `Core::drop_abandoned`).
        if let (Op::Save { .. }, None, Some((step, last))) = (&op, merger, newest) {
            let pinned = coord.pinned_steps();
            let bases: Vec<_> = listed.iter().filter_map(|i| coord.describe(i.id).ok()?.base_snapshot_id).collect();
            for i in listed.iter().filter(|i| i.step >= step && seq_of(&i.metadata) != last) {
                prop_assert!(pinned.contains(&i.step) || bases.contains(&i.id),
                    "step {} (seq {}) outlived a save of step {}: store {}", i.step, seq_of(&i.metadata), step, listing(&coord));
            }
        }
        // Retention runs at a save, by the settings this manager was opened
        // with, not the ones the store was made under (GPU-418). Over the cap
        // only by what it may not take: a pin's full, the newest's, and the
        // rollback fulls, as many as `max_rollback_snapshots` and no more.
        if matches!(op, Op::Save { .. }) && settings.window.is_none() {
            // Per snapshot, not per step: a pin holds every write of its step,
            // the one a rewind left as well as the one it saved.
            let pinned = coord.pinned_steps();
            let fulls = listed.iter().filter(|i| !i.is_delta).count();
            let rollback = settings.rollback.map_or(0, |r| r.1);
            let cap = settings.max_fulls + listed.iter().filter(|i| pinned.contains(&i.step)).count() + rollback + 1;
            prop_assert!(fulls <= cap, "{} fulls kept, {:?} allows {}", fulls, settings, cap);
        }
    }
    Ok(())
}

proptest! {
    // 64 by default, to keep `cargo test` in seconds; PROPTEST_CASES for a hunt.
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
        ..ProptestConfig::default()
    })]

    #[test]
    fn every_history_leaves_a_store_that_restores(
        start in settings(),
        merger in prop::option::of((1usize..4, 1usize..6)),
        async_save in any::<bool>(),
        ops in prop::collection::vec(op(), 1..40),
    ) {
        run(start, merger, async_save, ops)?;
    }

    /// Any subset of the remote's files gone - a bucket's lifecycle rule, a
    /// sync killed half-way, a hand that cleaned up: a restore finds nothing,
    /// or a store every snapshot of which loads. Never a delta without its
    /// full (GPU-206), nor a manifest naming packs that are not there.
    #[test]
    fn a_remote_missing_files_restores_whole_or_not_at_all(
        changes in prop::collection::vec(0usize..64, 1..8),
        full_every in 1u64..5,
        gone in prop::collection::vec(any::<bool>(), 1..64),
    ) {
        let remote_dir = tempfile::tempdir().unwrap();
        let remote = Flaky::new(remote_dir.path());
        let s = Settings::plain(full_every, true);
        let mut saved = BTreeMap::new();
        {
            let dir = tempfile::tempdir().unwrap();
            let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
            let coord = Coordinator::new(local, config(&s, None, false, &remote)).unwrap();
            let mut w = vec![0u8; 64 * CHUNK];
            for (n, change) in changes.iter().enumerate() {
                let seq = n as u64 + 1;
                for c in 0..*change { w[c * CHUNK] = seq as u8; }
                let (data, state) = tensors(&w, 0, seq);
                coord.save(seq, data, HashMap::from([("seq".into(), seq.to_string())])).unwrap();
                saved.insert(seq, state);
                coord.sync_now().unwrap();
            }
        }
        let files = remote.list("").unwrap();
        for (f, gone) in files.iter().zip(gone.iter().cycle()) {
            if *gone { remote.delete(f).unwrap(); }
        }
        let (_d, restored) = restore(&remote, &s)?;
        if let Some((c, w, seq)) = restored {
            prop_assert!(w == saved[&seq], "restores seq {} to {}", seq, which_save(&w, &saved));
            check_store(&c, &saved, None)?;
        }
    }

    /// One bit flipped anywhere on disk - a pack, the index, a `ranks.json`,
    /// a journal record - then a merge: every snapshot loads to exactly its
    /// own tensors, or the load is an error, or it is gone. Until the JSON
    /// around the tensors carried a checksum, a bit there renamed a tensor
    /// (`head` loaded as `hdad`, found by this test on 2026-12-01; GPU-566).
    #[test]
    fn a_corrupted_byte_is_an_error_never_wrong_data(
        saves in prop::collection::vec((0usize..64, any::<u8>()), 2..8),
        zstd in any::<bool>(),
        which in any::<prop::sample::Index>(),
        at in any::<prop::sample::Index>(),
        bit in 0u8..8,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings::plain(4, zstd);
        let remote_dir = tempfile::tempdir().unwrap();
        let remote = Flaky::new(remote_dir.path());
        let mut saved = BTreeMap::new();
        // By id, taken before the damage: the manifest holds the metadata too.
        let mut seq_of_id = HashMap::new();
        {
            let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
            let coord = Coordinator::new(local, config(&s, None, false, &remote)).unwrap();
            let mut w = vec![0u8; 64 * CHUNK];
            for (n, (change, layout)) in saves.iter().enumerate() {
                let seq = n as u64 + 1;
                for c in 0..*change { w[c * CHUNK] = seq as u8; w[c * CHUNK + 1] ^= c as u8; }
                let (data, state) = tensors(&w, *layout, seq);
                let id = coord.save(seq, data, HashMap::new()).unwrap();
                seq_of_id.insert(id, seq);
                saved.insert(seq, state);
            }
            coord.flush().unwrap();
        }
        let files: Vec<_> = walkdir::WalkDir::new(dir.path()).into_iter()
            .filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()).map(|e| e.into_path()).collect();
        let file = which.get(&files);
        let mut bytes = std::fs::read(file).unwrap();
        prop_assume!(!bytes.is_empty());
        let i = at.index(bytes.len());
        bytes[i] ^= 1 << bit;
        std::fs::write(file, &bytes).unwrap();

        let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let Ok(coord) = Coordinator::new(local, config(&s, Some((2, 3)), false, &remote)) else { return Ok(()) };
        // A merge reads the damaged files and deletes what it read: it must
        // refuse, not make the damage the only copy (GPU-462).
        let _ = coord.merge_now();
        for info in coord.list_snapshots() {
            let Some(seq) = seq_of_id.get(&info.id) else { continue };
            if let Ok(got) = coord.load(info.id) {
                let got = as_state(got);
                let want = &saved[seq];
                for (name, bytes) in &got {
                    if let Some(expected) = want.get(name) {
                        prop_assert!(bytes == expected, "{:?} byte {} flipped: step {} loads other bytes for {}", file, i, info.step, name);
                    }
                }
                prop_assert!(got.keys().eq(want.keys()),
                    "{:?} byte {} flipped: step {} loads {}", file, i, info.step, which_save(&got, &saved));
            }
        }
    }

    /// Ranks sharing one store, each with its own shard: every rank loads its
    /// own, at every step, through the manager that saved it and through a
    /// fresh one. Rank 1 could not load what it had just saved (GPU-316), a
    /// rank's shard could overwrite another's or be read in its place (0.0.6).
    #[test]
    fn every_rank_loads_its_own_shard(
        world in 2u32..4,
        steps in prop::collection::vec((0usize..16, any::<u8>()), 1..6),
        full_every in 1u64..4,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let rank_config = |rank: u32| CoordinatorConfig {
            world_size: world,
            rank,
            compression: CompressionAlgo::Zstd { level: 1 },
            retention: RetentionPolicy { full_snapshot_every_steps: full_every, ..Default::default() },
            ..Default::default()
        };
        let ranks: Vec<Coordinator> = (0..world).map(|r| Coordinator::new(Arc::clone(&storage), rank_config(r)).unwrap()).collect();
        let mut shards: Vec<Vec<u8>> = (0..world).map(|r| vec![r as u8; 16 * CHUNK]).collect();
        for (n, (change, layout)) in steps.iter().enumerate() {
            let step = n as u64 + 1;
            let id = ranks[0].create_snapshot(step, HashMap::new()).unwrap();
            let mut want = Vec::new();
            for (r, coord) in ranks.iter().enumerate() {
                for c in 0..*change { shards[r][((c * 5 + r) % 16) * CHUNK] = step as u8 ^ r as u8; }
                let (data, state) = tensors(&shards[r], *layout, step + r as u64);
                coord.save_rank(id, data).map_err(|e| TestCaseError::fail(format!("rank {r} step {step}: {e}")))?;
                want.push(state);
            }
            ranks[0].finalize_snapshot(id).unwrap();
            for (r, coord) in ranks.iter().enumerate() {
                let (latest, data) = coord.load_latest().map_err(|e| TestCaseError::fail(format!("rank {r} load_latest at step {step}: {e}")))?;
                prop_assert_eq!(latest, id, "rank {} sees another newest at step {}", r, step);
                prop_assert!(as_state(data) == want[r], "rank {} loads another shard at step {}", r, step);
            }
        }
        // A restarted process, rank by rank, reads its own shard as well.
        let last = ranks[0].list_snapshots().last().map(|i| i.id).unwrap();
        let expect: Vec<State> = ranks.iter().map(|c| as_state(c.load(last).unwrap())).collect();
        drop(ranks);
        for r in 0..world {
            let fresh = Coordinator::new(Arc::clone(&storage), rank_config(r)).unwrap();
            prop_assert!(as_state(fresh.load(last).unwrap()) == expect[r as usize], "a fresh rank {} loads another shard", r);
        }
    }

    /// Files a caller writes beside the checkpoints come down from the remote
    /// byte for byte, as last synced: write-once files under a directory,
    /// like Ravex's metrics chunks, and a top-level file rewritten at every
    /// round, like its `status.json`. The local store pads what it writes to
    /// a page, and a restore wrote them that way too: they came back with a
    /// tail of zeros (GPU-159). A rewritten file under a directory is not
    /// promised - see `RemoteSyncer::sync_prefix`.
    #[test]
    fn files_beside_the_checkpoints_come_back_as_they_were(
        rounds in prop::collection::vec((prop::collection::btree_map("[a-z]{1,6}", prop::collection::vec(any::<u8>(), 0..300), 1..5), prop::collection::vec(any::<u8>(), 0..300)), 1..4),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let remote_dir = tempfile::tempdir().unwrap();
        let remote = Flaky::new(remote_dir.path());
        let s = Settings::plain(4, true);
        let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        let coord = Coordinator::new(local, config(&s, None, false, &remote)).unwrap();
        let (data, _) = tensors(&[1; CHUNK], 0, 1);
        coord.save(1, data, HashMap::from([("seq".into(), "1".into())])).unwrap();
        let mut last = BTreeMap::new();
        for (round, (files, status)) in rounds.iter().enumerate() {
            // As a caller writes them: plain files, not through the store,
            // each chunk under a name of its own.
            std::fs::create_dir_all(dir.path().join("extra")).unwrap();
            for (name, bytes) in files {
                let name = format!("{round}-{name}");
                std::fs::write(dir.path().join("extra").join(&name), bytes).unwrap();
                last.insert(format!("extra/{name}"), bytes.clone());
            }
            std::fs::write(dir.path().join("status.json"), status).unwrap();
            last.insert("status.json".to_string(), status.clone());
            coord.sync_prefix("extra/").unwrap();
            coord.sync_prefix("status.json").unwrap();
            coord.sync_now().unwrap();
        }
        let (fresh_dir, restored) = restore(&remote, &s)?;
        prop_assert!(restored.is_some(), "nothing restored");
        for (name, bytes) in &last {
            let got = std::fs::read(fresh_dir.path().join(name))
                .map_err(|e| TestCaseError::fail(format!("{name}: {e}")))?;
            prop_assert!(&got == bytes, "{} comes back as {} bytes, not {}", name, got.len(), bytes.len());
        }
    }

    /// A panic at any write of a save - a codec bug, an allocation failing -
    /// reaches the caller of that save, and the manager goes on saving and
    /// loading afterwards (0.1.0: the poisoned lock walled it off for good).
    #[test]
    fn a_panic_inside_a_save_does_not_wall_off_the_manager(
        panic_at in 1usize..12,
        before in 0usize..4,
        async_save in any::<bool>(),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(Panicky { inner: LocalStorage::new(dir.path()).unwrap(), writes: AtomicUsize::new(0), panic_at });
        let config = CoordinatorConfig {
            compression: CompressionAlgo::Zstd { level: 1 },
            retention: RetentionPolicy { full_snapshot_every_steps: 3, ..Default::default() },
            async_save,
            ..Default::default()
        };
        let coord = Coordinator::new(Arc::clone(&storage) as Arc<dyn StorageBackend>, config).unwrap();
        let mut w = vec![0u8; 16 * CHUNK];
        let mut saved = BTreeMap::new();
        let mut step = 0u64;
        // Saves until the panic has happened, some before it, a few after.
        // Every attempt is recorded: a save that panicked may or may not be
        // in the store, but if it is listed it must load to what was given.
        for _ in 0..(before + 8) {
            step += 1;
            w[(step as usize % 16) * CHUNK] = step as u8;
            let (data, state) = tensors(&w, 0, step);
            saved.insert(step, state);
            let _ = catch_unwind(AssertUnwindSafe(|| {
                coord.save(step, data, HashMap::from([("seq".into(), step.to_string())]))?;
                coord.flush()
            }));
        }
        prop_assume!(storage.writes.load(Ordering::SeqCst) >= panic_at);
        // Past the panic: the manager still saves, and loads what it saved.
        step += 1;
        let (data, state) = tensors(&w, 0, step);
        coord.save(step, data, HashMap::from([("seq".into(), step.to_string())]))
            .map_err(|e| TestCaseError::fail(format!("save after the panic: {e}")))?;
        coord.flush().map_err(|e| TestCaseError::fail(format!("flush after the panic: {e}")))?;
        saved.insert(step, state);
        check_store(&coord, &saved, Some(step))?;
    }
}

/// Counts what the manifest costs to write: bytes put to the index and to the
/// journal, everything else passed through.
struct Counting {
    inner: LocalStorage,
    manifest_bytes: AtomicUsize,
}

impl StorageBackend for Counting {
    fn put(&self, p: &str, d: &[u8]) -> Result<()> {
        if p == "manifest.json" || p.starts_with("journal/") {
            self.manifest_bytes.fetch_add(d.len(), Ordering::SeqCst);
        }
        self.inner.put(p, d)
    }
    fn put_parts(&self, p: &str, parts: &[&[u8]]) -> Result<()> { self.inner.put_parts(p, parts) }
    fn put_streamed(&self, p: &str, fill: &mut dyn FnMut(&mut dyn PartSink) -> Result<()>) -> Result<()> { self.inner.put_streamed(p, fill) }
    fn put_exact(&self, p: &str, d: &[u8]) -> Result<()> { self.inner.put_exact(p, d) }
    fn get(&self, p: &str) -> Result<Vec<u8>> { self.inner.get(p) }
    fn get_range(&self, p: &str, o: u64, l: usize) -> Result<Vec<u8>> { self.inner.get_range(p, o, l) }
    fn exists(&self, p: &str) -> Result<bool> { self.inner.exists(p) }
    fn delete(&self, p: &str) -> Result<()> { self.inner.delete(p) }
    fn remove_dir(&self, p: &str) -> Result<()> { self.inner.remove_dir(p) }
    fn list(&self, p: &str) -> Result<Vec<String>> { self.inner.list(p) }
    fn sweep_partials(&self, p: &str, t: std::time::Duration) -> Result<u64> { self.inner.sweep_partials(p, t) }
    fn list_sized(&self, p: &str) -> Result<Vec<(String, Option<u64>)>> { self.inner.list_sized(p) }
}

/// What a save costs the manifest does not grow with the store (GPU-566).
/// The whole index was written at every save: at 4000 snapshots 1.25 MB, and
/// a save went from 2.3 ms to 8.2 ms. Measured in bytes rather than time, so
/// that a slow runner cannot fail it: the average a save writes over the
/// saves from 400 to 800 is at most twice the average from 100 to 200, where
/// an index rewritten whole would be four times it.
#[test]
fn a_save_writes_as_much_manifest_with_800_snapshots_as_with_100() {
    let dir = tempfile::tempdir().unwrap();
    let storage = Arc::new(Counting { inner: LocalStorage::new(dir.path()).unwrap(), manifest_bytes: AtomicUsize::new(0) });
    let coord = Coordinator::new(Arc::clone(&storage) as Arc<dyn StorageBackend>, CoordinatorConfig {
        compression: CompressionAlgo::None,
        retention: RetentionPolicy {
            full_snapshot_every_steps: 1_000_000, max_full_snapshots: 1, max_deltas_per_full: 1_000_000,
            max_total_snapshots: Some(1_000_000), window_steps: None,
        },
        async_save: false,
        ..Default::default()
    }).unwrap();
    let mut w = vec![0u8; 4096];
    let mut per_save = |from: u64, to: u64| {
        let before = storage.manifest_bytes.load(Ordering::SeqCst);
        for step in from..to {
            w[step as usize % 4096] ^= 1;
            coord.save(step, vec![TensorData { name: "w".into(), shape: vec![4096], dtype: "uint8".into(), data: w.clone() }], HashMap::new()).unwrap();
        }
        (storage.manifest_bytes.load(Ordering::SeqCst) - before) as f64 / (to - from) as f64
    };
    per_save(0, 100);
    let small = per_save(100, 200);
    per_save(200, 400);
    let large = per_save(400, 800);
    assert!(large <= 2.0 * small, "a save wrote {small:.0} bytes of manifest at 100-200 snapshots and {large:.0} at 400-800");
}
