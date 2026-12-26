# Invariants

What Moonclip assumes without saying, written down: each with the evidence
that it holds - a proof, an exhaustive check, or a property over random
histories - or the counterexample that showed it did not. Found while turning
every fixed bug into a property (GPU-564); keep it current when a change
touches one of them.

Three kinds of evidence, strongest first:

- **Proof** (Kani, `cargo kani --lib`): every input, symbolically.
- **Exhaustion**: every input, enumerated. As good as a proof where the
  domain is small enough to walk.
- **Property** (proptest, a seeded loop in Python): thousands of random
  inputs or histories, shrunk to the shortest that fails. Evidence, not
  proof; `PROPTEST_CASES=2000` for a longer hunt.

Kani cannot follow code through rayon's thread pool, which is why the
codecs are properties rather than proofs, and the store is a property
because it is a state machine over a file system.

## The store

| Invariant | Evidence | History |
|---|---|---|
| The manifest lists snapshots in the order they were saved, and the newest is the last finalized one: `load_latest` reads it that way. | Property: `every_history_leaves_a_store_that_restores` | Broken twice and fixed (GPU-564): a full merge sorted the manifest by step, and recovery rebuilt it by step. After a resume from an older step, a pinned step of the abandoned history came last, and every resume went back to it. |
| Retention never evicts the newest save. | Property, same | Broken twice and fixed (GPU-564): the full-count cap took the save just made when the older fulls were pinned, and the window measured from the largest step, which a resume from an older step can leave behind. Earlier: GPU-141, GPU-136. |
| Every snapshot the store lists loads to exactly the tensors saved under it: no delta without its full, no tensor dropped or brought back by a merge, tied tensors in any order. | Property, same | Broken and fixed (GPU-564): recovery admitted snapshots by step, so a delta at step 1 against a full at step 5 found no base and had its files deleted. Earlier: GPU-206, GPU-462, 0.0.6. |
| A pin holds from the moment `pin()` returns true until `unpin()`. | Property, same (the pins are modelled, since `pinned_steps()` only names pins whose snapshot still exists); a pin from another process: `a_pin_from_another_process_during_a_full_merge_holds` | Broken and fixed (GPU-603): the merger read only its own manifest's flags, so a pin another process wrote to `pins.json` was folded away. Earlier: GPU-564, GPU-154, GPU-468. |
| After a save of step s, nothing at s or later remains but pins and the fulls kept deltas need. | Property, same (without a merger); with one folding that history as the save drops it: `a_rewind_during_a_full_merge_is_not_undone_by_it` | GPU-530. Broken and fixed (GPU-603): a full merge already under way published a snapshot of the dropped history, newest, until the next save. |
| Without a window, full snapshots kept ≤ `max_full_snapshots` + one per pinned snapshot + `max_rollback_snapshots` + the newest's. | Property, same | GPU-418, 0.0.6 (`max_rollback_snapshots` was never read) |
| A snapshot announced and never written does not outlive a restart. | Property, same (`CrashMidSave`) | GPU-479 |
| A store that lost `manifest.json` is rebuilt from its packs to the same snapshots, in the same order. | Property, same (`LoseManifest`) | See the first and third rows. |
| A read on another thread than the writer's - the sync - sees the index and a prefix of its own journal, never an index whose journal a compaction removed under it. | Property, same (the sync thread reads while saves and merges compact) | GPU-567 |
| The manifest read back is the index and its generation's journal records, in sequence; a record lost to a crash or damaged ends the replay there, and what it named is rebuilt from its packs. | Property, same (`LoseJournalTail`), and `a_corrupted_byte_is_an_error_never_wrong_data`, which flips bits in records too | GPU-566 |
| What a save writes of the manifest does not grow with the store: one journal record, and the whole index once every `n / 2` saves. | Test: `a_save_writes_as_much_manifest_with_800_snapshots_as_with_100` (bytes, not time; fails at 4x with the journal off) | GPU-566: the index was written whole at every save, 1.25 MB at 4000 snapshots. |
| `load_latest` does not fail because the merger is running. | Property, same | Broken and fixed (GPU-564): a full merge republished the chosen snapshot under a new id between the choice and the read. Only found when the timing lines up. |
| Ranks sharing a store each load their own shard, through the manager that saved and through a fresh one. | Property: `every_rank_loads_its_own_shard` | GPU-316, 0.0.6 |
| A compaction leaves the newest snapshot, the pins, the steps asked for and their fulls, here and on the remote, and drops nothing unless the newest read back whole and reached the remote. | Property: `every_history_leaves_a_store_that_restores` (`Compact`); tests `compacting_drops_nothing_when_*` | GPU-644 |
| With `keep_every`, the first save at or past each multiple is a pinned full. | Test: `every_so_many_steps_a_full_is_kept_for_good`; the pins hold under the property above | GPU-646 |
| A panic inside a save leaves a manager that still saves and loads. | Property: `a_panic_inside_a_save_does_not_wall_off_the_manager` | 0.1.0 |

## The remote

| Invariant | Evidence | History |
|---|---|---|
| After a sync that succeeded, the remote restores to the local newest. | Property: `every_history_leaves_a_store_that_restores` | GPU-422 |
| A sync that fails part-way never moves the remote's restore point back. | Property, same (the link drops after a random number of writes, deletes refused or not) | GPU-530, GPU-477. Broken and fixed (GPU-567): a sync running beside a rewind or a merge put up a point older than the remote's, and deleted the newer one, three ways - the point removed while it was copied, its copy failing, and the newest snapshot read as unreadable because its files went while the manifest was read. A sync now puts nothing up unless its point is whole on the remote, and reads again a view that lost its newest. |
| A remote missing any subset of its files restores whole or not at all. | Property: `a_remote_missing_files_restores_whole_or_not_at_all` | GPU-206 |
| No half-written file reaches the remote. | Property: `every_history_leaves_a_store_that_restores` | GPU-262 |
| The bucket never holds a journal: a sync sends the index with the journal applied. | Property: `every_history_leaves_a_store_that_restores` (every sync is restored on a fresh disk) | GPU-566 |
| Files beside the checkpoints come back byte for byte. A file at the top of the store (`status.json`) is uploaded at every `sync_prefix`; files under a directory are uploaded once, by name. | Property: `files_beside_the_checkpoints_come_back_as_they_were` | GPU-159. The rule for a directory is by design and now documented on `RemoteSyncer::sync_prefix`: a file rewritten under a directory keeps its first upload. Ravex writes only new files there. |

## Bytes on disk

| Invariant | Evidence | History |
|---|---|---|
| A tensor never loads to bytes other than its own: damaged bytes are an error at load, also after a merge reads them. | Property: `a_corrupted_byte_is_an_error_never_wrong_data` | GPU-462, GPU-468 |
| The JSON around the tensors - the index, every `ranks.json`, every journal record - is checked too: a flipped bit there is an error or a snapshot left out, never a tensor renamed or reshaped. | Property, same | Found by the property above on 2026-12-01 (`head` loaded as `hdad`, its bytes intact); closed by a checksum line on each file (GPU-566, format 4). |
| A pack header reads back what was written, and any bytes at all decode or are refused without a panic. | Proof: `pack::proofs` | |
| Decompressing damaged bytes gives an error or bytes, never a panic or an abort. | Property: `decompressing_damaged_bytes_never_panics` | GPU-468 |
| Every byte transform undone gives back its input: shuffle, XOR delta, zstd, a decompressed prefix. | Property: `codec_properties.rs` | |

## Casts (`save_dtype`)

| Invariant | Evidence | History |
|---|---|---|
| fp32 to bf16 and fp32 to fp16 round to nearest, ties to even, NaN to NaN, overflowing to infinity at the IEEE threshold. | Exhaustion: all 2³² fp32 inputs, against an f64 oracle that shares no code with `cast.rs` (`every_fp32_narrows_to_nearest_even`, `--ignored`, 25 s in release) | Broken and fixed (GPU-564): fp16 rounded every tie up, one step away from torch on those values. Earlier: a NaN became +Inf in bf16 (0.0.6). |
| fp16 widens to its exact value. | Exhaustion: all 2¹⁶ | Broken and fixed (GPU-564): every fp16 subnormal widened to half its value. Round trips hid it, because narrowing had a matching error at the same values. |
| Every bf16, fp16, float8 e4m3fn and float8 e5m2 survives a trip through fp32. | Exhaustion: all of each | |
| A cast tensor loads back as float32, each element its rounding; through float64 exactly. Non-float dtypes are left alone; a `save_dtype` that is not a dtype is refused. | Property: `cast_properties.rs` | 0.0.6 (sources other than float32 skipped, a typo silently meant "no cast", an unknown dtype loaded as float32) |

## The cadence (`window_steps`)

| Invariant | Evidence | History |
|---|---|---|
| The steps between two saves stay in `[1, window]`: `next_every` and `bytes_floor` map into it for every input, NaN and infinite shares included, and `every` starts at the window. | Proof: `cadence::proofs` | |

## Restoring Python state (`moonclip.pytorch`)

| Invariant | Evidence | History |
|---|---|---|
| Plain data - nested containers, numbers, strings, bytes, torch `Size`, `device` and dtypes, NumPy arrays - comes back equal at pickle protocol 3 and up. | Property: `test_unpickle_properties.py` (seeded loop) | Broken and fixed (GPU-564): NumPy pickles an array at protocol 5, Python 3.14's default, through `numpy._core.numeric._frombuffer`, which the whitelist refused, so on 3.14 a checkpoint holding NumPy's RNG state did not restore. |
| Any other global is refused with `UnsafeCheckpoint` and never called. | Property, same: attacker globals, lookalikes of the allowed names, dotted names, a canary module that records calls | GPU-538 |
| **By design:** protocol 2 spells `set`, `frozenset` and `complex` as `__builtin__.<name>`, which is refused. | Found by the property above | Nothing writes protocol 2: Moonclip writes the default protocol. |

## Not covered

- Crash consistency at the operating system's level - a power cut between a
  write and its `fsync` - is argued in the code, not tested: there is no
  fault injection below the file system API here.
- Timing races are sampled, not enumerated: async saves and the merger run
  on their own threads in the properties, and a race shows only when the
  timing lines up.
- The S3 client's HTTP behaviour (signing, credentials, multipart) is
  covered by its regression tests against a real S3 server
  (`tests/s3_minio.rs`), not by properties.
