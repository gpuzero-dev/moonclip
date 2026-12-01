//! The bugs Moonclip has fixed, as properties over random histories.
//!
//! Each fix in the CHANGELOG was one sequence of saves, pins, merges, syncs and
//! reopenings that left a store that could not be restored, or restored the
//! wrong thing. The regression tests next to each fix replay that one
//! sequence; these generate thousands of them and check, after every step,
//! what every one of those fixes promised:
//!
//! - the newest checkpoint is the last one saved, and loads to its bytes:
//!   retention never threw it away (GPU-141), nor did a resumed run that went
//!   back in steps (GPU-530);
//! - every snapshot the store lists loads to the bytes saved under it: no delta
//!   outlives its full (GPU-206), a merge across compressions decodes each with
//!   its own codec (GPU-462), a snapshot no rank finished does not linger
//!   (GPU-479);
//! - a pin holds through retention and merges (GPU-154, GPU-468);
//! - a store reopened with another retention is kept by the new one (GPU-418);
//! - the remote after a sync restores to the local newest, and after a sync
//!   that failed half-way still restores to something saved, never to a
//!   manifest naming files that are gone (GPU-422, GPU-477, GPU-530);
//! - a remote that lost any of its files restores whole or not at all
//!   (GPU-206);
//! - no half-written file reaches the remote (GPU-262);
//! - a corrupted byte on disk is an error at load, never wrong data (GPU-462,
//!   GPU-468).
//!
//! Snapshots are identified by a sequence number in their metadata, not by
//! id: a merge may publish what it folded under a new one.
//!
//! `PROPTEST_CASES` raises the count for a longer hunt; a failure prints the
//! shrunk history, which goes into a regression test of its own.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use moonclip::coordinator::{Coordinator, CoordinatorConfig};
use moonclip::error::Result;
use moonclip::manifest::{CompressionAlgo, RetentionPolicy};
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
    puts_left: AtomicUsize,
    deletes_fail: AtomicBool,
}

impl Flaky {
    fn new(dir: &std::path::Path) -> Arc<Self> {
        Arc::new(Flaky { inner: LocalStorage::new(dir).unwrap(), puts_left: AtomicUsize::new(usize::MAX), deletes_fail: AtomicBool::new(false) })
    }
    fn check(&self) -> Result<()> {
        match self.puts_left.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1)) {
            Ok(_) => Ok(()),
            Err(_) => Err(moonclip::error::MoonclipError::Storage("remote down".into())),
        }
    }
    fn check_delete(&self) -> Result<()> {
        if self.deletes_fail.load(Ordering::SeqCst) {
            Err(moonclip::error::MoonclipError::Storage("remote down".into()))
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

#[derive(Debug, Clone)]
struct Settings {
    full_every: u64,
    max_fulls: usize,
    max_deltas: usize,
    max_total: Option<usize>,
    window: Option<u64>,
    zstd: bool,
}

#[derive(Debug, Clone)]
enum Op {
    /// Save at the step after the newest, or `back` steps before it: a run
    /// resumed from an older checkpoint. `change` is how many of the 64
    /// chunks differ from the previous save, so deltas do and don't pay off.
    Save { back: Option<u64>, change: usize },
    Pin(usize),
    Unpin(usize),
    Merge,
    /// With `fail_after`, the link drops after that many writes of the sync.
    Sync { fail_after: Option<usize>, deletes_fail: bool },
    /// Drop the coordinator and open the store again, as a resumed run does.
    Reopen(Settings),
    /// Leave in the store what a killed write leaves (GPU-262).
    Leftovers,
}

fn settings() -> impl Strategy<Value = Settings> {
    (1u64..12, 1usize..4, 0usize..5, prop::option::of(1usize..8), prop::option::of(1u64..20), any::<bool>())
        .prop_map(|(full_every, max_fulls, max_deltas, max_total, window, zstd)| Settings {
            full_every, max_fulls, max_deltas, max_total, window, zstd,
        })
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        8 => (prop::option::weighted(0.15, 0u64..6), 0usize..64)
            .prop_map(|(back, change)| Op::Save { back, change }),
        1 => any::<usize>().prop_map(Op::Pin),
        1 => any::<usize>().prop_map(Op::Unpin),
        1 => Just(Op::Merge),
        2 => (prop::option::weighted(0.5, 0usize..12), any::<bool>())
            .prop_map(|(fail_after, deletes_fail)| Op::Sync { fail_after, deletes_fail }),
        1 => settings().prop_map(Op::Reopen),
        1 => Just(Op::Leftovers),
    ]
}

const CHUNK: usize = 256;

fn tensors(state: &[u8]) -> Vec<TensorData> {
    vec![
        TensorData { name: "w".into(), shape: vec![state.len()], dtype: "uint8".into(), data: state.to_vec() },
        // Never changes: stored as skipped or aliased once a base exists.
        TensorData { name: "b".into(), shape: vec![CHUNK], dtype: "uint8".into(), data: vec![7; CHUNK] },
    ]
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
        merger: merger.map(|(stride, max_chain_depth)| MergerConfig { stride, max_chain_depth }),
        remote_storage: Some(Arc::clone(remote) as Arc<dyn StorageBackend>),
        // Only `sync_now`: the remote's state is then a function of the history.
        remote_sync: Some(RemoteSyncConfig { sync_every_n_saves: 0 }),
        async_save,
        ..Default::default()
    }
}

/// Which saves `bytes` are, for a failure message: the bytes themselves are
/// 16 KiB.
fn which_save(bytes: &[u8], saved: &BTreeMap<u64, Vec<u8>>) -> String {
    let seqs: Vec<u64> = saved.iter().filter(|(_, v)| v.as_slice() == bytes).map(|(k, _)| *k).collect();
    if seqs.is_empty() { format!("bytes never saved ({} long)", bytes.len()) } else { format!("the bytes of seq {seqs:?}") }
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

/// Every snapshot `coord` lists loads to the bytes saved under its sequence
/// number, and the newest loads to `newest`'s, when one is given.
fn check_store(coord: &Coordinator, saved: &BTreeMap<u64, Vec<u8>>, newest: Option<u64>) -> std::result::Result<(), TestCaseError> {
    let listed = coord.list_snapshots();
    for info in &listed {
        let seq = seq_of(&info.metadata);
        let got = match coord.load(info.id) {
            Ok(got) => got,
            // Folded by the merger since the listing: no longer there to load.
            Err(moonclip::error::MoonclipError::NotFound(_))
                if !coord.list_snapshots().iter().any(|i| i.id == info.id) => continue,
            Err(e) => return Err(TestCaseError::fail(format!("step {} (seq {seq}) listed but does not load: {e}", info.step))),
        };
        prop_assert!(got["w"] == saved[&seq], "step {} (seq {}) loads {}", info.step, seq, which_save(&got["w"], saved));
    }
    if let Some(seq) = newest {
        // By bytes, not id: the merger may republish the newest under a new
        // one between any two calls.
        let (_, data) = coord.load_latest().map_err(|e| TestCaseError::fail(format!("load_latest: {e}")))?;
        prop_assert!(data["w"] == saved[&seq], "the newest is not the last save (seq {}): it loads {}; store {}, pinned {:?}",
            seq, which_save(&data["w"], saved), listing(coord), coord.pinned_steps());
    }
    let steps: Vec<u64> = listed.iter().map(|i| i.step).collect();
    for pinned in coord.pinned_steps() {
        prop_assert!(steps.contains(&pinned), "pinned step {} is gone", pinned);
    }
    Ok(())
}

/// What a new machine restores from `remote`: the store, its newest bytes and
/// their seq, or None if it finds nothing. No merger runs there, so the id
/// `load_latest` answers is still in the listing.
type Restored = Option<(Coordinator, Vec<u8>, u64)>;

fn restore(remote: &Arc<Flaky>, s: &Settings) -> std::result::Result<(tempfile::TempDir, Restored), TestCaseError> {
    let dir = tempfile::tempdir().unwrap();
    let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
    let coord = Coordinator::new(local, config(s, None, false, remote)).unwrap();
    let found = coord.restore_from_remote().map_err(|e| TestCaseError::fail(format!("restore: {e}")))?;
    if !found {
        return Ok((dir, None));
    }
    let (id, mut data) = coord.load_latest().map_err(|e| TestCaseError::fail(format!("restored store does not load: {e}")))?;
    let newest = data.remove("w").unwrap();
    let seq = coord.list_snapshots().iter().find(|i| i.id == id).map(|i| seq_of(&i.metadata)).unwrap();
    Ok((dir, Some((coord, newest, seq))))
}

/// `run_ops`, with the history and the store after each step in the failure:
/// the merger runs on its own thread, so a failure may not replay, and then
/// proptest cannot shrink it - the trace is what is left to read.
fn run(start: Settings, merger: Option<(usize, usize)>, async_save: bool, ops: Vec<Op>) -> std::result::Result<(), TestCaseError> {
    let mut trace = String::new();
    run_ops(start, merger, async_save, ops, &mut trace)
        .map_err(|e| TestCaseError::fail(format!("{e}
the history, and the store after each step:{trace}")))
}

fn run_ops(start: Settings, merger: Option<(usize, usize)>, async_save: bool, ops: Vec<Op>, trace: &mut String) -> std::result::Result<(), TestCaseError> {
    let dir = tempfile::tempdir().unwrap();
    let remote_dir = tempfile::tempdir().unwrap();
    let remote = Flaky::new(remote_dir.path());
    let open = |s: &Settings| {
        let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
        Coordinator::new(local, config(s, merger, async_save, &remote)).unwrap()
    };

    let mut settings = start;
    let mut coord = open(&settings);
    let mut state = vec![0u8; 64 * CHUNK];
    let mut saved: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut newest: Option<(u64, u64)> = None; // (step, seq)
    let mut seq = 0u64;
    // The seq the remote restores to, as of the last sync.
    let mut remote_seq: Option<u64> = None;
    // Pinned steps as the caller asked for them. `pinned_steps()` only names
    // pins whose snapshot is still there, so a pin a merge or retention threw
    // away would vanish from it as well (GPU-154, GPU-468).
    let mut pins: std::collections::BTreeSet<u64> = Default::default();

    for op in ops {
        trace.push_str(&format!("
  {op:?}"));
        match op.clone() {
            Op::Save { back, change } => {
                let step = match (newest, back) {
                    (None, _) => 1,
                    (Some((s, _)), None) => s + 1,
                    (Some((s, _)), Some(b)) => s.saturating_sub(b).max(1),
                };
                seq += 1;
                for c in 0..change {
                    let i = (c * 37 + seq as usize) % 64;
                    state[i * CHUNK..(i + 1) * CHUNK].fill(seq as u8);
                }
                coord.save(step, tensors(&state), HashMap::from([("seq".into(), seq.to_string())]))
                    .map_err(|e| TestCaseError::fail(format!("save {step}: {e}")))?;
                saved.insert(seq, state.clone());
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
                Ok(()) | Err(moonclip::error::MoonclipError::NotFound(_)) => {}
                Err(e) => return Err(TestCaseError::fail(format!("merge: {e}"))),
            },
            Op::Sync { fail_after, deletes_fail } => {
                coord.flush().unwrap();
                // A refused delete is retried at the next sync (GPU-477): the
                // upload, and so the remote's newest, must not suffer for it.
                let remote_down = fail_after.is_some();
                remote.puts_left.store(fail_after.unwrap_or(usize::MAX), Ordering::SeqCst);
                remote.deletes_fail.store(deletes_fail, Ordering::SeqCst);
                let synced = coord.sync_now();
                remote.puts_left.store(usize::MAX, Ordering::SeqCst);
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
                    // bytes saved under it, and every snapshot in it loads.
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
                // or from step 0 (GPU-530).
                prop_assert!(restored_seq >= remote_seq, "a failed sync took the remote from seq {:?} back to {:?}", remote_seq, restored_seq);
                remote_seq = restored_seq;
            }
            Op::Reopen(s) => {
                coord.flush().unwrap();
                drop(coord);
                settings = s;
                coord = open(&settings);
            }
            Op::Leftovers => {
                std::fs::write(dir.path().join(".tmpAbC123"), b"half").unwrap();
                std::fs::write(dir.path().join(".moonclip-partial-x"), b"half").unwrap();
            }
        }
        coord.flush().map_err(|e| TestCaseError::fail(format!("flush: {e}")))?;
        trace.push_str(&format!(" -> {} pinned {:?}", listing(&coord), coord.pinned_steps()));
        check_store(&coord, &saved, newest.map(|(_, s)| s))?;
        let listed: Vec<u64> = coord.list_snapshots().iter().map(|i| i.step).collect();
        for step in &pins {
            prop_assert!(listed.contains(step), "pinned step {} is gone: store {}", step, listing(&coord));
        }
        // A save of step s drops the history a rewind left at s or later,
        // but for a pin and the full a kept delta is computed against
        // (GPU-530). Without a merger only: one already folding that history
        // may still publish over it, until the next save (see the shortcut in
        // `Core::drop_abandoned`).
        if let (Op::Save { .. }, None, Some((step, last))) = (&op, merger, newest) {
            let listed = coord.list_snapshots();
            let pinned = coord.pinned_steps();
            let bases: Vec<_> = listed.iter().filter_map(|i| coord.describe(i.id).ok()?.base_snapshot_id).collect();
            for i in listed.iter().filter(|i| i.step >= step && seq_of(&i.metadata) != last) {
                prop_assert!(pinned.contains(&i.step) || bases.contains(&i.id),
                    "step {} (seq {}) outlived a save of step {}: store {}", i.step, seq_of(&i.metadata), step, listing(&coord));
            }
        }
        // Retention runs at a save, by the settings this manager was opened
        // with, not the ones the store was made under (GPU-418). Over the cap
        // only by what it may not take: a pin's full, and the newest's.
        // Rollback fulls would count too; no history here reaches one.
        if matches!(op, Op::Save { .. }) && settings.window.is_none() {
            // Per snapshot, not per step: a pin holds every write of its step,
            // the one a rewind left as well as the one it saved.
            let listed = coord.list_snapshots();
            let pinned = coord.pinned_steps();
            let fulls = listed.iter().filter(|i| !i.is_delta).count();
            let cap = settings.max_fulls + listed.iter().filter(|i| pinned.contains(&i.step)).count() + 1;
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
        let s = Settings { full_every, max_fulls: 3, max_deltas: 5, max_total: None, window: None, zstd: true };
        let mut saved = BTreeMap::new();
        {
            let dir = tempfile::tempdir().unwrap();
            let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
            let coord = Coordinator::new(local, config(&s, None, false, &remote)).unwrap();
            let mut state = vec![0u8; 64 * CHUNK];
            for (n, change) in changes.iter().enumerate() {
                let seq = n as u64 + 1;
                for c in 0..*change { state[c * CHUNK] = seq as u8; }
                coord.save(seq, tensors(&state), HashMap::from([("seq".into(), seq.to_string())])).unwrap();
                saved.insert(seq, state.clone());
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

    /// One bit flipped anywhere on disk, then a merge: every load is right or
    /// an error.
    #[test]
    fn a_corrupted_byte_is_an_error_never_wrong_data(
        saves in prop::collection::vec(0usize..64, 2..8),
        zstd in any::<bool>(),
        which in any::<prop::sample::Index>(),
        at in any::<prop::sample::Index>(),
        bit in 0u8..8,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings { full_every: 4, max_fulls: 3, max_deltas: 5, max_total: None, window: None, zstd };
        let remote_dir = tempfile::tempdir().unwrap();
        let remote = Flaky::new(remote_dir.path());
        let mut saved = BTreeMap::new();
        // By id, taken before the damage: the manifest holds the metadata too.
        let mut seq_of_id = HashMap::new();
        {
            let local: Arc<dyn StorageBackend> = Arc::new(LocalStorage::new(dir.path()).unwrap());
            let coord = Coordinator::new(local, config(&s, None, false, &remote)).unwrap();
            let mut state = vec![0u8; 64 * CHUNK];
            for (n, change) in saves.iter().enumerate() {
                let seq = n as u64 + 1;
                for c in 0..*change { state[c * CHUNK] = seq as u8; state[c * CHUNK + 1] ^= c as u8; }
                let id = coord.save(seq, tensors(&state), HashMap::new()).unwrap();
                seq_of_id.insert(id, seq);
                saved.insert(seq, state.clone());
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
                prop_assert!(got["w"] == saved[seq], "{:?} byte {} flipped: step {} loads {}", file, i, info.step, which_save(&got["w"], &saved));
            }
        }
    }
}
