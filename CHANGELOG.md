# Changelog

## 0.6.0 — 2026-12-26

### Added

- **`MoonclipManager.compact(keep=[])` reduces the store of a run that is over
  to its newest snapshot (GPU-644)**, the pinned ones and those at the steps of
  `keep`, on disk and in the bucket. The newest is read back whole and uploaded
  first; if either fails nothing is dropped.
- **`moonclip.write_tensors` writes tensors of a snapshot as a safetensors or
  `.pt` file (GPU-644)**, bit for bit, without the model in memory.
- **`keep_every` keeps for good the state of every so many steps (GPU-646)**:
  the first save at or past each multiple is a full and is pinned, so neither
  the window nor `compact` takes it.
- `Bucket.put_file` uploads a file without holding it in memory, and
  `Bucket.delete` removes an object (GPU-644).
- The dtype `torch.float8_e5m3fnu` of recent PyTorch.

### Fixed

- **`flatten_state_dict(as_tensors=False)` waits for the copies from the GPU
  before it reads them.** It turned a tensor into bytes while its copy to host
  memory could still be under way.

## 0.5.0 — 2026-12-07

### Changed

- **More calls release the GIL (GPU-615).** `pin`, `unpin`, `pinned_steps`,
  `create_snapshot` and `finalize_snapshot` held it while they took the
  manifest's lock, wrote it, or - finalizing - waited on the saves in flight
  and on the readers of what retention deletes, up to 30 s. Every other
  Python thread waited with them.
- **`Bucket.put` takes any buffer of bytes, and `bytes` without a copy
  (GPU-615).** It took its data as a list of bytes: `bytes` was copied before
  the upload, and a `memoryview` copied an element at a time (0.68 s for
  64 MiB, now 0.25 s).

### Fixed

- **`CheckpointManager.resume` returns the step of what it loaded
  (GPU-616).** It took step and metadata from `list_snapshots()`, which does
  not wait for a save in flight, while the load does: right after a save it
  could return 0, or the step before the weights it had just restored. It
  now waits for the saves in flight and reads both off the loaded snapshot.
- `save_best` and `save_final` take `extra`, as `save` does (GPU-616).

### Dependencies

- rusty-s3 0.12 and jiff 1.0. Building from source now needs Rust 1.89.

## 0.4.13 — 2026-12-07

### Changed

- **The remote sync copies a pack a piece at a time (GPU-610).** It read
  every file whole before writing it, so a 10 GB pack was 10 GB more held on
  a node that may already keep a base of that size for the next delta. A
  file over 16 MiB is now read and written 16 MiB at a time, and holds
  128 MiB of the sync's memory budget, whatever its size. The new
  `StorageBackend::put_exact_streamed` is what a backend overrides to write
  such a copy as it arrives; by default the pieces are gathered and written
  with `put_exact`.
- **The parts of an S3 upload go up four at a time (GPU-610).** A multipart
  upload sent its parts one after another on one connection. A part is now
  read while the previous four are in flight, and the upload is still
  aborted on any failure.
- **An S3 read allocates its buffer once (GPU-611).** `get` grew the buffer
  by doubling up to the object's size, so a multi-GB pack briefly held the
  old buffer beside one twice its size at every step. It now reserves the
  `Content-Length` up front.
- **S3 retries are spread out (GPU-612).** A retry waited a fixed 200 ms,
  then 400 ms, so transfers refused together by a 503 or 429 came back
  together. It now waits half the backoff plus a random part of the rest.
- **The OIDC token goes to STS in a POST body (GPU-613).** The web-identity
  exchange sent `WebIdentityToken` in the query of a GET, where proxies log
  the URL and a long token runs into its length limits. It is now a form
  POST, as the AWS SDKs send it.
- **The last sync lists the bucket one time fewer (GPU-614).** `sync_now`
  listed both stores to say what the bucket lacked, then listed their
  snapshots again to put the newest checkpoint up first. That checkpoint now
  starts from the first listing.

## 0.4.12 — 2026-12-07

### Changed

- **A save hashes the state once, not twice (GPU-605).** The hash taken to
  find tied tensors was taken again to write each entry, over the same
  bytes whenever no `save_dtype` cast them: a second pass over the whole
  state in memory at every checkpoint. The first is now reused, and only a
  cast tensor is hashed again, as the bytes it is stored as.
- **A full merge holds a batch, not the whole checkpoint (GPU-606).** It
  gathered every compressed tensor of a rank before writing the pack, a
  second copy of the checkpoint in memory (about 9 GB on deepseek-1b), and
  read the tensors back one at a time. It now writes the pack as a save does:
  64 MiB of tensors at a time, in parallel, each batch written and freed
  before the next. The pack's bytes are the same.
- **Byte planes use the whole pool (GPU-607).** `shuffle` ran a task per
  plane, two threads for bf16, each striding the whole tensor. It now works
  in blocks of elements, as `unshuffle` did, and both write a plane at a time
  over a block held in cache. On 512 MiB with 16 threads: shuffling bf16 from
  153 to 44 ms and fp32 from 76 to 45 ms; unshuffling from 62 to 51 and from
  59 to 46 ms. The stored bytes are the same.
- **A pack read by range is opened once (GPU-608).** Past 64 MiB a load
  reads each tensor out of the pack by range, and local storage opened the
  file again for every one, as did a save reading its base and the recovery
  check: on Windows about 40 µs an open, some 25 ms a load of 600 tensors.
  `StorageBackend::open_ranged` now hands a handle the reads share, for
  local storage; other backends answer `None` and read by path as before.
- **A restore holds the state once, and tied weights cross PCIe once
  (GPU-609).** Each tensor restored was a copy of the bytearray `load`
  returned, so the whole state was in memory twice until the restore ended;
  it is now a view on it. `unflatten_state_dict`'s tensors therefore share
  memory with the `raw` passed in. And two names on one CUDA storage, tied
  embeddings, each took a pinned buffer and a device-to-host copy before the
  save stored the bytes once; within a save, the second name now gets the
  first one's host copy.

## 0.4.11 — 2026-12-07

A store where 0.4.11 has pinned a snapshot has a `pins.json` that 0.4.10
and older cannot read, and they fail on it: every process on the store, a
fork included, moves to 0.4.11 together.

### Fixed

- **A checkpoint holding float8, complex32, uint32 or uint64 tensors loads
  again (GPU-600).** `CheckpointManager` handed the extension only the dtypes
  of its own list, which lacked these although the extension stores them, so
  they went into the pickled part of the checkpoint: the save went through and
  the load refused it as unsafe. A float8 run (torchao, FSDP2) wrote
  checkpoints it could not read back. One list now makes both tables, and a
  test asks the extension which dtypes it stores.
- **The cadence's byte count no longer underflows with `async_save`
  (GPU-601).** A trial delta that weighed a full's worth was counted, then
  taken back out when its step was rewritten as a full; a checkpoint step on
  the training thread in between had already emptied the count, and the
  subtraction panicked in a debug build and wrapped in a release one. The
  delta is no longer counted, only the full that replaces it.
- **A full merge no longer undoes a rewind, nor folds away a pin made by
  another process (GPU-603).** The merge writes its result with the manifest
  unlocked; if a save after a resume dropped the abandoned history meanwhile,
  the merge still published a snapshot of it, newest, and a resume took it
  until the next save. And the merger read only its own manifest's pin flags,
  so a step a fork pinned from its own process, which reaches only
  `pins.json`, was folded away. Both merges now read `pins.json`, and a full
  merge whose snapshots are gone or pinned by the time it publishes stands
  down and deletes what it wrote.
- **A damaged frame header is an error, not an abort (GPU-604).** The
  decompression allocated what the zstd frames' headers claimed; one damaged
  in its content size asked for petabytes and the process aborted, where an
  error lets the caller fall back to an older step. Loads check the hash
  first, but an entry without one and the merger's reads did not. What the
  frames claim is now held to the tensor's stored size: `compression::decompress`
  takes it as a third argument, the entry's `raw_size`.
- **A tensor no checkpoint can give back is refused when saved (GPU-600).**
  A quantized tensor, or any dtype Moonclip does not store, used to be saved
  in the pickled part of the checkpoint or as bytes nothing rebuilds, and the
  load failed. `save()` and `flatten_state_dict` now raise `ValueError` naming
  the tensor, before anything is written; for a quantized one, the error says
  to save `dequantize()`.
- **A pin holds the snapshot it was made on, not every snapshot at its step
  (GPU-602).** A pinned snapshot outlives a rewind, so the step it holds is
  written again beside it, and `pins.json`, a list of steps, pinned the new
  write too. The file now names snapshots by id and is sealed with a checksum
  like the manifest. `pin(step)` takes the newest snapshot at the step and
  `unpin(step)` releases all of them. A `pins.json` of steps from an older
  Moonclip is read as the newest snapshot at each step and written again as
  ids at the next pin.

## 0.4.10 — 2026-12-07

### Added

- **`save_tensors(..., full=True)` writes the step as a full (GPU-597).**
  Ravex asks it for the last save of a run, so a resume or a fork from where
  a run ended reads one snapshot and never depends on an earlier full
  surviving retention. Every other save keeps the cadence's choice.

## 0.4.9 — 2026-12-07

### Changed

- **Full tensors are byte-shuffled before compression, as deltas already
  were (GPU-596).** On the state of deepseek-1b (11.3 GB of float32 weights
  and AdamW moments) a full takes 9.10 GB instead of 10.13 GB at zstd 3, and
  comes back bit for bit. A checkpoint goes to a bucket at about 10 MB/s on
  the nodes we rent, where that GB is 100 s of upload at every full and as
  many of download at every fork or resume. Fulls written before read as
  they always did: their entries say they are not shuffled.
- **Stores are format 5.** A Moonclip of format 4 (0.4.8 and before) would
  read a shuffled full as it is stored, so it refuses a store of format 5
  instead; Ravex and the nodes have to move to this version together.

## 0.4.8 — 2026-12-07

### Added

- **A link to the bucket that does not keep up says so, once, with its
  numbers (GPU-578).** When a checkpoint takes longer to upload than the time
  between two, the bucket falls further behind at every one and a lost
  machine resumes from an older step than the run believes. The syncer now
  measures each checkpoint's bytes and upload time and warns once per run:
  MB/s, how long a checkpoint takes, how often one is saved, and which step
  the bucket holds. At the end, a last sync waiting on an upload, or with
  more than 256 MiB left to send, says what is left and how long it should
  take, so a node idle while it uploads does not read as stuck.

### Changed

- **A trial delta that weighs as much as a full is written as a full
  (GPU-583).** When the first delta a store writes costs more than
  `DELTA_WORTH` of a full, the cadence already switched to fulls, but that delta
  stayed in the store, and a fork from its step downloaded the full and the
  delta: 17.5 GiB instead of 9.3 on deepseek-1b. That step is now written
  again as a full while the state is still in memory, and the delta dropped.

## 0.4.7 — 2026-12-04

### Changed

- **The thread pool takes at most four threads unless `MOONCLIP_THREADS` says
  otherwise (GPU-571).** It took the node's cores divided by
  `LOCAL_WORLD_SIZE`: sixteen on a sixteen-core node with one rank. A save is
  no faster past four (0.73 s against 0.69 s for 512 MB, 4.90 s against
  4.60 s for 2 GB), and the extra threads spent twice the CPU, taken from the
  training: a step overlapping a background save, beside a dataloader of 14
  processes on 16 cores, took 74-76 ms with eight or sixteen threads and
  71 ms with four, as with no save at all.

## 0.4.6 — 2026-12-03

### Fixed

- **The save cadence counts the whole save (GPU-568).** The writer's time
  stopped before the manifest record was written. With a small state that
  record is most of a save, so the cadence fell to a save at every step and
  the training loop waited 96% of its time.

## 0.4.5 — 2026-12-01

### Fixed

- **A store rebuilt from its packs keeps its order, and its deltas
  (GPU-565).** When `manifest.json` is missing or behind, the snapshots are
  read back from their packs, and they were admitted and listed by step.
  After a resume from an older step a delta can stand on a full at a larger
  step: sorted by step it came first, found no base, and its files were
  deleted. And a step the rewind kept because it was pinned came last, so
  the next resume went back to it. They are now taken in the order they were
  saved, and a merged snapshot carries the time of the newest delta it
  stands in for.
- **float16 subnormals load back at their value, and ties round to even
  (GPU-565).** With `save_dtype` float16, every subnormal - a magnitude
  below 6.1e-5 - came back at half its value. And an fp32 exactly halfway
  between two float16 values always rounded up, where torch's `.half()`
  rounds to the even one. Both conversions are now checked against every one
  of their inputs.
- **A checkpoint holding NumPy arrays restores on Python 3.14 (GPU-565).**
  Python 3.14 pickles at protocol 5 by default, and NumPy writes an array
  there through `numpy._core.numeric._frombuffer`, which the restricted
  unpickler of 0.4.3 refused: a run whose state held NumPy's RNG state could
  not be restored. It builds an array from its bytes and nothing else, and
  is now allowed.
- **A store reopened without rollback snapshots stops protecting the old
  ones (GPU-566).** The manager opening a store set its retention over the
  store's (GPU-418), but not its lineage: a run resumed with another
  `rollback_interval_steps`, or none, went on keeping the rollback snapshots
  of the run that made the store, over every cap. The opener's lineage now
  governs too, at open and at every re-read.
- **A save costs the same with 40 snapshots or 4000, and the manifest
  carries checksums (GPU-566).** The index was written whole at every save,
  one entry per snapshot: 1.25 MB at 4000, and a save went from 4.7 ms to
  7.8 ms as the store grew (8 KiB tensors, measured on one disk). A save now
  writes one small journal record, and the index again only when the journal
  reaches half the store's size, or when the manager closes; it stays at
  about 5 ms. The index, every `ranks.json` and every record end with a
  checksum line: one flipped bit in them used to rename a tensor or change
  its shape without an error. Format 4: this version opens every older
  store, and an older Moonclip fails on a store this one wrote rather than
  reading it without its journal. The bucket never holds a journal; a sync
  sends the index with it applied.
- **A sync beside a rewind or a merge no longer takes the bucket back to an
  older point (GPU-567).** With `window_steps`, a save at a checkpoint
  starts a sync on its own, while the next saves go on. When the next one
  went back a step, or the merger folded the newest snapshots, the sync
  could put up a manifest naming an older point than the bucket held and
  delete the newer one: its point had gone while it was copied, its copy had
  failed, or the newest snapshot read as unreadable because its files went
  while the manifest was being read. A resume from the bucket then started
  two points back. A sync now puts nothing up unless its point is whole on
  the bucket, reads the manifest again when its newest was left out, and
  never reads an index whose journal a compaction removed under it.

## 0.4.4 — 2026-12-01

### Fixed

- **A pin no longer costs the run its newest checkpoint (GPU-564).**
  Retention caps the fulls by removing the oldest one nothing protects, and
  with the older fulls pinned that was the one just saved:
  `max_full_snapshots=1`, step 1 pinned, a save of step 2 left step 1 alone.
  The newest snapshot and the full it is computed against are no longer
  candidates, as they already were not for the cap on the total.
- **`load_latest()` no longer fails while the merger runs (GPU-564).** It
  chose the newest snapshot and then loaded it, and a full merge finishing
  in between published it under a new id: the load answered "Snapshot not
  found" for a checkpoint that was there. A choice the merger took away is
  now made again.
- **A merge keeps the order snapshots were saved in (GPU-564).** A full
  merge sorted the manifest by step, and the newest snapshot is the last one
  in it. After a resume from an older step, a step the rewind kept because
  it was pinned is newer by step than every new save, and once sorted it
  came last: every resume after the merge went back to the abandoned
  history. The merged snapshot now takes the place of the newest delta it
  folds.
- **A pin set while a merge runs holds (GPU-564).** A full merge checked for
  pins when it started, wrote the merged snapshot without the lock, and
  published it: a `pin()` that returned true in between was folded away with
  the rest. The merge now checks again before it publishes, and stands down,
  removing what it wrote.
- **The retention window measures from the newest save (GPU-564).** It
  measured from the largest unpinned step, and a resume from an older step
  can leave a larger one behind: the full a kept delta is computed against.
  Once the pin that had kept it was lifted, every new save fell outside the
  window and was evicted as it was written.

## 0.4.3 — 2026-11-27

### Security

- **Restoring no longer runs code from the checkpoint (GPU-538).** The
  non-tensor part of a checkpoint was read with an unrestricted
  `pickle.loads`, so whoever could write to the store could run code in the
  process that resumed. It is now read by an unpickler that builds plain
  data, torch dtypes and NumPy arrays only, and fails with `UnsafeCheckpoint`
  on anything else. The `<prefix>._blob` form the first versions wrote is
  refused. Checkpoints whose state dicts are stored as `<prefix>._metadata`,
  the form every recent version writes, read as before.

## 0.4.2 — 2026-11-27

### Fixed

- **A forced sync that fails deletes nothing in the bucket (GPU-530).**
  `sync_now()`, which runs at the end of every run, preemption included,
  used to send its queued deletes even when the upload had failed: the
  remote manifest could still name a full checkpoint the local retention
  had evicted, and a failed PUT left that manifest naming files that were
  gone, so the next restore started from step 0. The deletes now wait for
  an upload that succeeded, and stay queued otherwise.
- **The forced sync sends the newest checkpoint first (GPU-530).** As the
  periodic sync does: the newest snapshot and its base, then a manifest
  naming them, then the rest of the store. On a slow link the provider's
  SIGKILL used to come before the manifest, and the exit checkpoint was
  lost. When that first step cannot be done (a manifest this build cannot
  read whole), it is said and the whole store still goes up.
- **Saving an older step drops the history the run left (GPU-530).** A run
  resumed from an older step used to see every new save evicted by window
  retention, which measured from the largest step, and `load_latest()`
  returned the abandoned history. Saving a step now first drops the
  finalized, non-pinned snapshots at or after it (keeping any base a kept
  snapshot needs), and the window measures from the newest non-pinned
  step. Saving out of order therefore counts as going back.

## 0.4.1 — 2026-11-25

### Changed

- **Listing the snapshots no longer waits for a save in flight (GPU-517).**
  `list_snapshots()` returns what is written: a snapshot enters the manifest
  only once all of it is on disk, so the save still going is simply not in
  the list yet. It used to wait for that save, and a caller listing at a
  checkpoint waited for the checkpoint's own write - for Ravex sending the
  platform its list, the 80 s of a 9.5 GB full, with training stopped behind
  it. Call `flush()` first to include the save just made;
  `CheckpointManager.stats()` does.

## 0.4.0 — 2026-11-25

### Added

- **The store chooses how often to save between two checkpoints
  (GPU-517).** `MoonclipManager(window_steps=N)` with `wants(step)` asked
  at every step: a checkpoint, every `N` steps, is always taken, and
  between two the store saves as often as what saving costs leaves room
  for. At each checkpoint the window that just closed says how much of its
  wall clock went into the shadow copy and the writer, or into the upload
  if that was longer, and the gap between saves moves so that this is half
  the window - down to a save at every step, up to one per checkpoint, at
  most twice as far per window after the first. It starts at one per
  checkpoint. The first delta is weighed against its base: under half,
  deltas go on and the next save is a full held in memory as their base;
  at half or more the store saves fulls, and holds no base. A window holds
  at most `max_full_snapshots` fulls' worth of bytes, however cheap its
  saves: on a fast disk and link a state saved in fulls otherwise came down
  to a full every step. Retention keeps the last `N` steps by age and the
  two newest fulls, and the sync runs at each checkpoint.
  `cadence()` says the gap as it stands. Until now the caller decided all
  of this from outside, by reading the store's snapshots and
  `remote_step()`.

## 0.3.9 — 2026-11-23

### Changed

- **Every file on PyPI comes with a PEP 740 attestation (GPU-491).** The
  sdist and each wheel are signed with Sigstore under the release
  workflow's own identity and uploaded beside it, so `pip` users can check
  that a moonclip file was built by this repository's CD from the tagged
  commit, not uploaded from elsewhere with a stolen token. No change to
  the library itself.

## 0.3.8 — 2026-11-21

### Fixed

- **Saves and loads hold one copy of the state, and give the rest back
  (GPU-443).** A save of a 1B-parameter run with its Adam state was killed
  for memory. Measured on 576 MB of float32 state, resident memory over the
  state went, at the peak and after four saves: a full every step from 4.4x
  and 2.5x to 1.1x and nothing; deltas with the base kept from 4.6x and 2.2x
  to 2.2x and the base alone (1.0x); without it from 4.6x and 2.7x to 1.3x
  and nothing. A load went from 2.4x to 1.1x for a full and from 4.2x to 1.2x for
  a delta. The causes, each fixed: the next shadow copy was taken while the
  previous save was still being written (the copy now waits for it, and
  `last_queue_wait()` reports the wait); the pack's blobs were all compressed
  before any was written (they now go to the file in 64 MiB batches, the same
  bytes in the same order); the base was kept under a full every step, where
  no delta can use it, and the old base lived on through the next full; the
  compressor and the delta path held tensor-sized buffers twice; a load read
  large packs, and its base's, whole. What glibc keeps of freed buffers is
  the caller's to bound, with its mmap and trim thresholds; Ravex holds them
  at glibc's default for the whole run, and the figures above are measured
  that way.
  `Coordinator::wait_for_previous_save` and `StorageBackend::put_streamed`
  are new; formats on disk are unchanged.
- **A merge reads each snapshot with its own compression and checks the
  hashes before it replaces the originals (GPU-462).** A merge across
  snapshots saved with different compressions no longer decodes one with
  the other's codec, and a merged file whose hash does not match leaves the
  originals in place. `max_full_snapshots=0`, which kept nothing to restore
  from, is refused.
- **Pins survive merges, a killed write is cleaned up at start, a delta's
  checksum is checked before it is decompressed, and the storage stays
  under its root (GPU-468).**
- **A delete the remote refuses goes back in the queue (GPU-477)** and is
  retried at the next sync, instead of leaving the object behind for good.
- **A snapshot no rank finished leaves the manifest at restart (GPU-479)**,
  so it no longer blocks every later merge.

## 0.3.7 — 2026-11-18

### Changed

- **The README says what an outside reader got wrong (GPU-413).** The
  benchmark table names its second column for what it is, the background
  write left after the last save, which does not stop training, and
  `examples/compare_savers.py` prints the same columns; one line says how
  Moonclip is used with Lightning, Accelerate and the Hugging Face Trainer;
  versions and platforms of past releases are gone. No change to the code.

## 0.3.6 — 2026-11-16

### Fixed

- **A periodic sync no longer spends most of its time on small files
  (GPU-422).** Each snapshot's `ranks.json` was left to the manifest's write,
  which put them on the remote one at a time after the packs: measured from a
  vast.ai node to R2, ~80 requests and ~45 s of a ~70 s sync, while the sync
  thread held up the metrics and every later sync. They now go with their
  packs, among the copies that run side by side.

## 0.3.5 — 2026-11-14

### Added

- **`MoonclipManager.remote_step()` (GPU-418)**: the newest step the remote
  holds a whole checkpoint of, as this process last put it up, or `None`
  before the first sync. Against the step being saved it says whether the
  link keeps up with what is written, which nothing on the save path sees:
  Ravex moves a run to fulls when the bucket keeps falling behind.
- **`MoonclipManager.remote_steps()` (GPU-422)**: every step the remote
  holds a whole checkpoint of, the points a resume or a fork from it can
  start at. The local disk can hold many more, a window of deltas the link
  has not carried, and Ravex offered those as resume points.

## 0.3.4 — 2026-11-14

### Fixed

- **A remote slower than the saves always holds a checkpoint a resume can
  load (GPU-422).** The periodic sync copied the snapshots it had listed, then
  sent the deletes the window had queued meanwhile, then the manifest of that
  moment. With a delta at every step and a bucket slower than the saves -
  19 MB a step at fourteen a second, to R2 - the deletes took off the remote
  everything just copied and the manifest named a window never copied:
  seventeen minutes of training left no checkpoint in the bucket, and the
  resume started from nothing. Now a periodic sync reads the manifest once,
  copies its newest snapshot and the full it stands on first and alone, puts
  up that manifest kept to the snapshots the remote holds, then copies what
  else of the window is still there and puts it up again. Measured through a
  link of 3 MB/s, a run killed at step 1030 resumed from step 671 on a machine
  with an empty disk; 0.3.3 left it nothing, as on the node. Deletes go only for what that manifest does not
  name, and never alongside an upload of a metrics file. A sync with nothing
  whole to show leaves the remote on its last point.

## 0.3.3 — 2026-11-14

### Fixed

- **A store opened again is kept by the retention it is opened with
  (GPU-418).** The manifest records the retention it was written under, and an
  existing store kept that one whatever the manager opening it was given: a
  run resumed with another `max_total_snapshots` or `full_every_steps` went on
  by the numbers of the run that made the store, and said nothing. Now the
  manager's own settings govern the store it opens, at construction and at
  every re-read of the manifest.
- **A role whose credentials come back already due is not asked again on
  every request (GPU-360).** A metadata service that hands out keys inside
  the five-minute refresh window, or past their expiry, has nothing fresher
  a moment later; Moonclip asked it once per object written. It now signs
  with what it got for ten seconds before asking again. Credentials fetched
  long ago that become due are still fetched again at once.

## 0.3.2 — 2026-10-30

### Added

- **Wheels for Linux aarch64 and macOS on Apple silicon (GPU-311).** Until
  now only Linux x86_64 had wheels, so on a GH200, Grace or Graviton node, or
  on a Mac, `pip install moonclip` built from source and needed Rust, and
  Ravex fell back to `torch_save`. The release builds aarch64 wheels on an ARM
  runner in the manylinux_2_28 image, and macOS arm64 wheels (CPython
  3.11-3.14, macOS 11 and later); every wheel is installed and imported by its
  interpreter before it is uploaded.
- **`examples/compare_savers.py` (GPU-310)**, the benchmark behind the
  README's new "Measured" table: how long a save holds the training loop and
  what it writes, for `torch.save`, torch DCP and Moonclip, on the same model,
  printed with the machine it ran on. The README's "1.6-3.0× faster and 1.9×
  smaller" said neither the hardware nor the model, and is replaced by it.
- The README says how Moonclip sits next to DCP, Lightning, Accelerate, the
  Hugging Face Trainer and W&B, and what the version numbers promise about
  the format on disk. `CONTRIBUTING.md`, `SECURITY.md` and issue templates.
- **A bucket without keys: profiles and roles (GPU-309).** Without keys given
  or in the environment, Moonclip now reads a profile from the shared
  credentials file (`AWS_PROFILE`, `~/.aws/credentials`), and then the
  machine's role: a web identity (`AWS_WEB_IDENTITY_TOKEN_FILE` and
  `AWS_ROLE_ARN`, as on EKS), the container's credentials (ECS, EKS Pod
  Identity), or the EC2 instance profile through IMDSv2. A role's credentials
  are fetched again five minutes before they expire, so a run longer than
  their life keeps writing. Before, a machine with a role and no key could
  not reach its bucket at all. A machine with neither fails as before, with
  both reasons in the error; off EC2 the metadata service is given one
  second, and `AWS_EC2_METADATA_DISABLED=true` skips it.
- The README says how credentials are found, that the bucket's default
  encryption is what applies, what a sync costs in requests, and the trust
  model of a restore: part of a checkpoint is unpickled, so whoever can write
  to the bucket can run code in the process that restores from it.

### Changed

- `examples/s3_training.py` no longer takes `--s3-access-key` and
  `--s3-secret-key`: keys on a command line end up in `ps` and the shell's
  history. It reads them from the environment, a profile or a role.

- **Syncs that went well say nothing (GPU-309).** Every periodic sync printed
  `[Moonclip sync] Copied 188 files...` to stderr, the most frequent line in a
  job's log at Ravex's defaults, and a resume from a bucket printed "98
  snapshot(s) in the manifest have no readable ranks.json ... left out" in the
  ordinary case of a manifest synced ahead of its files. Both are printed only
  with `MOONCLIP_LOG=debug` now; failures are printed as before.

### Fixed

- **The manager that saved could not load on a rank other than 0
  (GPU-316).** In a store shared by several ranks, rank 0 finalizes each
  snapshot, and the other ranks kept the manifest they had read before it
  did; the read paths do not re-read it, so `save()` followed by
  `load_latest()` on the same `CheckpointManager` failed on rank 1 with
  "Rank 1 not found in snapshot". A load now re-reads the manifest when the
  copy in memory does not know the snapshot finished for this rank, and a
  multi-rank `load_latest` asks the manifest as it is now which snapshot is
  newest. A load the copy can answer costs nothing more, and a single-rank
  store is unchanged. `examples/ddp_integration.py` uses one manager again.
- **The README's quickstart and `examples/ddp_integration.py` did not run
  (GPU-295).** The quickstart trained a `model` with a `train_step` it never
  defined, so copied as printed it raised `NameError`; it is now a script that
  runs on a CPU in seconds and resumes when run again. The DDP example stopped
  at the topology check 0.0.9 added (`the launcher says this is rank 1 of 2,
  and CheckpointManager was not told which topology to use`); it now states
  `world_size` and `rank`, honours a `MASTER_PORT` already set, and loads with
  a fresh manager, as a restarted process would (the same manager can, since
  the fix above). `tests/test_examples.py`
  now runs the quickstart and three of the examples.
- **`stats()` put the cost of saving everything in full below the raw size
  (GPU-295).** It took the first full snapshot's size times the number of
  snapshots, which falls short whenever the first save is the smallest - before
  the optimizer has any state, as in `transformer_implementation.py`, which
  printed 13.8 MB raw against a "naive cost" of 8.5 MB. Each snapshot's raw
  size already is that cost, so `estimated_naive_bytes` is now
  `total_raw_bytes`, the savings are measured against it, and `print_stats()`
  no longer prints the two as separate lines.
- `examples/model_integration.py` described itself as a replacement for a
  file of a project it was taken from; it now says what it shows.

## 0.3.1 — 2026-10-23

### Added

- **`moonclip.Bucket`: a bucket's objects by path (GPU-267).** `get`, `put`
  and `list` of whole files, keys given or read from the environment, the GIL
  released on every call. Not a checkpoint store: it is for whoever keeps
  plain files in a bucket - smith's cache of compiled wheels and kernels,
  which until now went through a second S3 client that Ravex carried for
  that one use.

### Changed

- **Moonclip reads a bucket's keys from the environment itself (GPU-267).**
  With `s3_bucket` set and no `s3_access_key` / `s3_secret_key`, the keys
  come from `MOONCLIP_S3_ACCESS_KEY` / `MOONCLIP_S3_SECRET_KEY` (and
  `MOONCLIP_S3_SESSION_TOKEN`), or else from the `AWS_*` names. Before, both
  had to be passed, and every runtime on top of Moonclip carried its own copy
  of that lookup. A pair is taken whole from one source; half a pair passed
  is refused rather than completed from the environment.

## 0.3.0 — 2026-10-22

### Changed

- **A save no longer rewrites the whole manifest (GPU-261).** Each snapshot's
  tensor entries go to `snapshots/<id>/ranks.json`, written once, when the
  snapshot is finalised; `manifest.json` is now a compact index of one short
  entry per snapshot. The manifest was written whole, pretty-printed, at every
  save, and with a delta per step its size followed the window: on
  2026-10-22 a model of four parameters with a window that kept everything
  went from 0.8 s to 20 s per 250 steps as it reached 13 MB, the training
  loop waiting on the writer at every step. A save now writes its own
  snapshot's file and the index. **Format version 3**: stores written before
  open as they are and move to the new layout at their next save; a store
  written by this version cannot be opened by an older Moonclip.
  `restore_from_remote` brings down every snapshot's `ranks.json`, which the
  index needs, besides what it brought before. A snapshot whose
  `ranks.json` is lost is rebuilt from its packs at startup, as a snapshot
  missing from the manifest always was.

### Fixed

- **The local store does not list a file still being written (GPU-262).**
  The remote sync lists the store while the saver writes to it, and a pack
  still under its temporary name was uploaded as `.tmpXXXXXX`: a file nothing
  names, deletes or needs, billed for as long as the bucket, and brought back
  down by the next restore. Temporary files are now named
  `.moonclip-partial-*`, and listings leave them out, along with the
  `.tmpXXXXXX` a crash may have left before.

## 0.2.4 — 2026-10-18

### Changed

- **`restore_from_remote` brings down what a resume needs (GPU-239)**: the
  manifest, every file beside the snapshots, and the newest snapshot with
  its base. It brought down the whole bucket: with a delta per step that is
  the whole window, 101 snapshots where a resume reads 2, 290 MB against
  5.8 MB on the bench of 2026-10-18. Every other snapshot stays named in the
  manifest, and `load` and `load_tensors` fetch one when it is asked for, so
  a fork from any step of the window still works. A snapshot is dropped from
  the restored manifest only when its files are in neither the bucket nor
  the local store, where before anything not yet downloaded counted as
  missing. A store with a merger still restores everything, since a merge
  reads from the local disk.

## 0.2.3 — 2026-10-18

### Changed

- **The remote sync copies eight files at once, and asks the destination
  what it holds in one listing (GPU-235).** It copied one file at a time,
  each after an `exists` request, so a sync cost the bucket's latency times
  its files: on 2026-10-18 a toy run of 600 steps on a RunPod node spent
  three and a half minutes closing against R2, and two and a half restoring.
  The files in flight share a budget of 1 GiB in memory; a file that large,
  or one whose size the listing does not give, is copied alone, as before.
  The manifest still goes last. Restores go the same way, and so do the
  deletes the sync mirrors to the remote.
- **`StorageBackend::list_sized`**, the listing with each file's size where
  the backend learns it for free: S3 from its listing, the local store from
  the entry walked. The default answers `None`.
- **The S3 client keeps a connection open per transfer**, not one per host.

## 0.2.2 — 2026-10-15

### Changed

- **A caller's `sync_prefix` no longer prints a line when it goes well
  (GPU-208).** Ravex syncs every metrics chunk this way, every 15 s, and
  each sync wrote `[Moonclip sync] Copied 1 files ...` to stderr: some 240
  lines an hour that buried the job's own. Errors are still printed, every
  time, and the periodic checkpoint sync keeps its one line per checkpoint.
  `MOONCLIP_LOG=debug` brings the quiet lines back.

## 0.2.1 — 2026-10-14

### Fixed

- **A store written with temporary credentials can be restored on R2
  (GPU-217).** R2 refuses the session token in the query of a listing
  ("ListObjectsV2 search parameter X-Amz-Security-Token not implemented"),
  and takes it as a signed header of a presigned URL on no request, so a
  store saved with keys scoped to its bucket could not be listed, restored
  or pruned. With a session token, a listing of the bucket is now signed in
  the `Authorization` header with the token as `x-amz-security-token`;
  every other request is still a presigned URL. `rusty-s3` 0.10 signs only
  those, so this SigV4 is our own, checked against AWS's example and on R2.
  `hmac` and `sha2` are dependencies again, at the versions `rusty-s3`
  already brings.

### Security

- **The TLS stack is current.** `ureq` 2.12 with `rustls` 0.23,
  `rustls-webpki` 0.103 and `ring` 0.17: the versions before carried
  advisories on certificate name constraints and an unmaintained `ring`.
  `cargo audit` reports nothing.

## 0.2.0 — 2026-10-13

### Changed

- **S3 requests are signed by `rusty-s3`, not by a SigV4 of our own
  (GPU-203).** It signs and does nothing else - no I/O, no checksum
  headers, which GCS and R2 refuse - so retries, multipart uploads and
  their abort, range reads and listing stay as they were. Every request is
  now a presigned URL with an unsigned payload; integrity is the manifest's
  hashes, as before. `hmac`, `sha2` and `hex` are no longer dependencies.
- **Breaking for Rust callers:** `S3Config` has a new field,
  `session_token`, so a struct literal needs it (`None` for a long-lived
  key).
- The minimum Rust is 1.85, `rusty-s3`'s.

### Added

- **Temporary credentials.** `S3Config::session_token`, and
  `s3_session_token` from Python (the last argument, so no other moves):
  the token goes into every signature, which is what short-lived
  credentials scoped to a prefix - R2's temporary credentials, S3's
  `AssumeRole` - need.

### Removed

- `tests/debug_s3_signing.py`, which replayed the old signing in Python.

## 0.1.6 — 2026-10-08

### Fixed

- **A delta whose full is missing is not offered as a checkpoint (GPU-206).**
  A store pulled back from the remote keeps only the snapshots whose packs
  arrived, and a delta could pass that check with its own pack there and its
  full's not: it was then listed, taken as the newest step, and failed at the
  first load - the failure the check exists to prevent. A delta is now kept
  only if the full it was taken against is kept too.

## 0.1.5 — 2026-10-08

### Added

- **Wheels for Python 3.14t, the free-threaded build (GPU-189).** The
  extension declares itself safe without the GIL, so importing it on 3.14t
  leaves the GIL off; until now a 3.14t install had no wheel to pick and
  compiled from the source distribution, which needs a Rust toolchain. CI
  runs the test suite on 3.14t as well.

### Changed

- The author contact in `pyproject.toml` no longer points at the old minya.ai
  domain, and the README and workflow comments no longer describe the CI as
  Forgejo/Codeberg.

### Fixed

- **A file deleted while a sync walks the store no longer aborts the sync
  (GPU-209).** The sync lists the files and then reads them one by one, while
  retention and the merger delete on their own threads. A file gone between
  the two was an error that stopped the walk: every file after it stayed off
  the remote until the next sync, while the manifest, queued on its own, went
  up naming them. With a save per step and the merger folding the deltas, 20
  syncs of 50 failed this way. The file is skipped now - nothing references
  it, and its remote copy is already queued for deletion - and the line the
  sync logs counts it.

## 0.1.4 — 2026-09-30

### Fixed

- **`restore_from_remote` brings a caller's files back as they were
  (GPU-159).** The local store pads every file it writes to a 4 KiB page
  with zeros, and Moonclip's own readers strip them; a restore wrote the
  files it brought down the same way, so everything a caller keeps beside
  the checkpoints - Ravex's `run.json`, `status.json`, its metrics - came
  back with a tail of zeros and stopped parsing. A fork on a machine that
  never held its parent lost the parent's id, and a resume there its run's.
  Copies made by the sync are now written byte for byte
  (`StorageBackend::put_exact`); what the store writes for itself is padded
  as before.

## 0.1.3 — 2026-09-25

### Added

- **`pin(step)` / `unpin(step)`: keep a snapshot whatever retention says
  (GPU-154).** Retention counts; it does not ask why a snapshot matters, and
  the one that matters most is exactly the one a long run's cap is about to
  reach - the checkpoint a fork starts from, or the step somebody asked to
  come back to. Rollback protection does not cover this: it is periodic, and a
  fork's step lands where it lands. A pin is recorded in the manifest, so it
  outlives the process that made it, and it covers the base a pinned delta is
  computed against, because a delta without its base is bytes nothing can
  read. `pinned_steps()` lists them. Pinning a step the store does not hold
  returns `False` rather than raising.

  **Pins hold across processes**, which is where they are needed: a fork pins
  its parent's step from its own process while the parent keeps training. The
  pin used to live only in the manifest, and every process holds the manifest
  in memory and writes it whole at its next save - so the parent's next save
  erased a pin it had never seen, and retention could then take the fork's
  base. Pins are now also kept in `pins.json` beside the manifest, re-read
  before every retention pass; when it exists it decides, so an `unpin` from
  another process counts too. A store from before the file keeps using the
  manifest's flags.

## 0.1.2 — 2026-09-22

### Added

- **`MoonclipManager.sync_prefix(prefix)`: upload files the caller wrote into
  the store directory (GPU-152).** The periodic sync walks `snapshots/` and the
  manifest and nothing else, so files placed beside the checkpoints reached the
  remote only at a forced `sync_now()`, usually the end of the run. Ravex writes
  its metrics there, and a dashboard reading the bucket needs them while the
  run goes on. The upload is queued on the existing sync thread and the call
  returns at once. A file already on the remote is skipped by name, so this is
  for files that are never rewritten, and a path naming one file costs one
  request.

### Fixed

- **A tight snapshot cap no longer removes the newest snapshot (GPU-141).**
  Retention's total cap removed the *oldest delta* first, whatever its age.
  With a cap of one the store is a full and one delta against it, and that
  delta is the newest step: it went, and the run's **first** checkpoint was
  what survived, so a resume went back to it silently. With a larger cap the
  same happened after every scheduled full (`[old full, new full, delta]`):
  each new delta was removed as it landed, until the next full. No error in
  either case.

  The cap now removes the oldest snapshot that can go without orphaning a
  delta, never the newest and never a rollback-protected one. A cap of one
  writes every snapshot full, since a delta cannot outlive the base retention
  is about to remove. From Ravex this is `keep_last: 1`, and `keep_last: 2` or
  more on runs past `full_snapshot_every_steps`.

## 0.1.1 — 2026-09-20

### Added

- **`describe()` reports each tensor's `hash_raw`.** The xxHash3-128 of the
  tensor's raw bytes, exactly as the manifest records it — the value skip
  detection already compares — and the same whether the tensor was stored
  whole, as a delta, skipped or aliased, since it hashes what the tensor holds.
  Also on `TensorDescription` in Rust.

  The caller is Ravex's audit trail (GPU-93), which fingerprints a checkpoint
  by its content. Its first version read `manifest.json` to get these hashes,
  and on Windows that cost checkpoints: Moonclip persists the manifest by
  renaming a new version over it, the rename fails while anyone holds the file
  open — even opened sharing delete — and the save being written was lost.
  `describe()` waits for the writer and reads under Moonclip's own lock, so the
  hashes are now available without anyone opening the file. The underlying
  fragility, that any reader of `manifest.json` on Windows can make a save
  fail, is its own issue (GPU-128) and is not fixed by this.

  Not cryptographic, and said so on the field: it detects corruption and an
  accidental swap, not a collision constructed on purpose.

### Fixed

- **On Windows, a reader holding `manifest.json` open no longer costs the
  save being written (GPU-128).** Moonclip persists the manifest — and every
  pack — by renaming a temp file over the old one, and Windows refuses a rename
  over a file someone has open: *Access denied*, even when the reader shared
  read, write and delete, which was measured with `CreateFileW` directly. The
  background writer reported "Background save failed" and the checkpoint was
  gone. Nothing a reader does differently avoids it, and the readers are not
  all ours: an antivirus scanning a file that just changed is one, a search
  indexer another.

  The rename is now retried while Windows gives that refusal, with a pause
  that doubles up to 100 ms, for at most five seconds. Past that the error is
  the one the rename gave, the temp file is removed, and the old file is
  untouched. A write that is not refused pays nothing.

  The trade, stated: a real permission problem also answers *Access denied*,
  and from here the two cannot be told apart, so such a write now fails after
  five seconds instead of at once. Elsewhere a rename over an open file
  succeeds and nothing changes. Covered by a test that holds the manifest open
  while a save goes through the whole pipeline and then reopens the store to
  find it — Windows-only, so Linux CI does not run it.

## 0.1.0 — 2026-08-31

Two of the three background threads could take the whole process down with
them, and now none of them can. A panic in the save pipeline used to poison
the manifest lock and turn every later call into a `PanicException` raised
somewhere unrelated; a panic in the merger or the syncer killed the thread
outright and nothing said so, which for the syncer meant a run believing it
had remote backups and finding out otherwise at resume time. Both are fixed,
and the death of a background thread is now something `flush()` reports.

Alongside them, a checkpoint can be asked what it holds without being read.
`describe()` answers off the manifest with no storage access at all, and
`load_tensors()` reads only the byte ranges the named tensors occupy. The
caller this was written for is a reshard, which has to know how long every old
shard is before it can plan a single slice and until now loaded each old
checkpoint in full to find out.

**Why 0.1.0 and not 0.0.10.** The read API needed a way to say "this tensor's
span, not the whole pack", and `Option<&[u8]>` cannot say it. Two public items
in `moonclip::tensor` changed signature as a result — see *Changed —
breaking*. Cargo treats every `0.0.z` as incompatible with every other, so
0.0.10 would have been technically sufficient; a minor bump says out loud what
the version number would otherwise only imply. **The Python API is unaffected
and nothing there needs changing.**

### Added

- **`describe()`, `describe_latest()` and `load_tensors()`**, on
  `MoonclipManager` and `CheckpointManager`: read what a checkpoint holds, and
  read parts of it, without reading all of it.

  There was nothing between `list_snapshots`, which reports totals, and
  `load`, which materializes everything. A caller that needed a tensor's
  *shape* had to load the tensor to find out — and the caller that pays for
  that is a reshard, which has to know how long every old shard is before it
  can plan a single slice. From N ranks to M that is N complete reads of data
  it then discards, tens of gigabytes on a real model.

  - `describe(snap_id)` returns the snapshot's metadata and, for every tensor
    this rank wrote, `name`, `shape`, `dtype`, `stored_dtype`, `storage`
    (`full` / `delta` / `skipped` / `alias`), `raw_size` and
    `compressed_size`. **It touches no storage at all** — everything it
    reports is already in the manifest in memory. `dtype` is what a load hands
    back and `stored_dtype` is what is on disk; they differ exactly when
    `save_dtype` cast the tensor, and conflating them would have a caller size
    an fp32 buffer for what it reads as bf16. A skipped tensor stores no bytes
    and still reports its shape, which is what makes this usable past the
    first checkpoint of a run.

  - `load_tensors(snap_id, names)` reads only the byte ranges those tensors
    occupy, rather than pulling the rank's pack and decompressing all of it.
    Deltas and skips resolve against a base it also declines to read whole —
    the case that matters, since a small unchanging tensor is stored `skipped`
    from step two onwards, and resolving that through a full base read would
    give back everything the ranged read saved. A name that is not in the
    snapshot is an error naming it, not a missing key.

- **`describe_state_dict()` and `TensorStub`**, beside `unflatten_state_dict`.
  Same reading of the same pickle, materializing nothing: every tensor comes
  back as a `TensorStub` with its `name`, `shape` and `dtype`, and everything
  that was never a tensor is there unchanged.

  That last part is what makes the pair complete. Moonclip does not model
  placements, layout tags or whatever else a caller wrapped around its
  tensors — but they were in the template all along, so
  `load_tensors(snap, ["model._metadata"])` plus `describe_state_dict` hands
  back the whole structure, with shapes, for a few kilobytes. The stubs carry
  the flat names, so having measured, a caller fetches exactly the tensors it
  turned out to want.

  A `<prefix>._blob` prefix is left out rather than half-described: a blob is
  one pickle holding the tensors themselves, and there is no describing it
  short of loading it.


### Changed — breaking

Rust callers only. Nothing in the Python API moves.

- **`moonclip::tensor::load_tensor` and `BaseEntry` changed shape**, to make a
  ranged read expressible:

  ```rust
  -pub type BaseEntry = (TensorEntry, CompressionAlgo, Option<Arc<Vec<u8>>>);
  +pub type BaseEntry = (TensorEntry, CompressionAlgo, OwnedPack);

  -pub fn load_tensor(…, pack_data: Option<&[u8]>, …)
  +pub fn load_tensor(…, pack: PackSource<'_>, …)
  ```

  `Option<&[u8]>` had exactly two meanings — the whole pack in memory, or
  nothing and fall back to per-file storage — and `load_tensors` needs a third:
  the pack is on storage and only one tensor's span is wanted. `PackSource`
  spells the three out; `OwnedPack` is the owning form the base-entry resolver
  hands back.

  Migration is mechanical. `None` becomes `PackSource::PerFile`, and
  `Some(&bytes)` becomes `PackSource::Whole(&bytes)`; a resolver returning
  `None` for the pack returns `OwnedPack::PerFile`, and one returning
  `Some(arc)` returns `OwnedPack::Whole(arc)`.

### Changed

- **CI builds on Rust 1.97.1, and `rust-toolchain.toml` pins the same version
  locally.** The two used to differ without saying so: the workflows pinned
  `rust:1.90-bookworm` while development ran 1.97, so a red `cargo clippy`
  locally did not mean anything was broken — it could be the version gap — and
  a green CI did not mean the next image bump would pass. The crate spent a
  while in exactly that state, red locally on four findings that were lints
  1.90 did not have. All four are fixed, and three of the four `-A` allowances
  in `checks.yml` are gone with them; `too_many_arguments` remains.

  The pin carries the patch number on both sides on purpose. Inside
  `rust:1.97.1-bookworm` the installed toolchain is named `1.97.1-…`, so a
  `channel = "1.97"` does not match it and rustup downloads a second copy of
  the same compiler on every job — 31s against 1.4s, measured in that
  container.

  **This does not change the MSRV.** `rust-version` stays 1.83 and a
  `rust-toolchain.toml` applies only inside the repository, so nothing changes
  for anyone depending on the crate. What it does mean is that CI no longer
  verifies the 1.83 claim.


### Fixed

- **A panic while saving no longer walls off the manager for the rest of the
  process.** The background saver already caught panics, and that fix was
  right as far as it went: it restored the *thread*, so a failed save stopped
  hanging the training loop. It did nothing about the poison flag a `Mutex`
  sets when a guard is dropped mid-unwind — and the save pipeline holds the
  manifest lock across retention, which persists through the caller's
  `StorageBackend`. That trait is public, so a panic inside that critical
  section is reachable without touching a line of Moonclip.

  What it cost: every later `save`, `load`, `flush` and `list_snapshots`
  raised `PanicException`, on the caller's thread, from somewhere unrelated to
  what had actually failed. One bad checkpoint took the run with it, and the
  message named the wrong place. Every access to the manifest now recovers the
  lock instead — the in-memory copy is re-readable from storage, so refusing
  to hand it out buys nothing that re-reading does not.

  The re-read is the second half, and it is not cosmetic: a save that panics
  in retention has already pushed its snapshot into the in-memory manifest, so
  recovering the lock alone would carry an entry that never reached storage
  into the next manifest written. The two write paths that do not already
  re-read now do so before trusting what is in memory.

  Unchanged: what a failed checkpoint costs is still that checkpoint. The
  failure is still reported by the next `save` or `flush`, with the panic's
  own message.

- **The merger and the remote syncer no longer die in silence.** Moonclip runs
  three background threads and only one of them — the async saver — was
  protected from panics. A panic on either of the other two killed the thread
  outright: `for cmd in rx` ended, the receiver dropped, and every later
  `notify` failed into a `let _ =`. Nothing was poisoned and nothing was
  raised, because the worker held the receiving end and the callers hold the
  sending one, so the calls went on succeeding at nothing for the rest of the
  process.

  What that cost, silently:

  - **Merger gone** — delta chains stop being consolidated. Loads degrade
    without limit and no message says why.
  - **Syncer gone** — nothing reaches S3 or R2 again. For a durability feature
    this is the worst failure available: the run believes it has remote
    backups, and finds out it does not when the machine dies and a resume is
    attempted.

  Both loops now catch panics per command, the same treatment and for the same
  reason as the saver: a panic becomes what a storage failure already was — an
  error, with the loop still running. A forced merge and `sync_now`, which have
  a caller waiting on a reply, get that error returned rather than logged.

  Catching is only half. A thread can still go for a reason no `catch_unwind`
  reaches, so **`flush()` now reports a background thread that is gone**, and
  reports it every time rather than once: it is not an event that happened but
  a state that will not improve, since nothing restarts those threads. The
  error names which thread and what has stopped, and says the checkpoints on
  local disk are still being written and still readable.

- **`merge_now()` no longer reports success when there was no thread to do the
  merge.** A failed send to a departed merger returned `Ok(())`, on the grounds
  that shutdown could be racing it — but `shutdown` takes `&mut self` and
  cannot be. `save_final` is the caller this mattered for: it merges and then
  uploads, so a fold reported as done that never happened is how a run's final
  checkpoint reaches the bucket unmerged.


## 0.0.9 — 2026-08-30

Float8, which turned out to be two features wearing one name. A tensor that
arrives already float8 could not be stored at all — `save_tensors` raised
`ValueError: unsupported dtype torch.float8_e4m3fn`, so a run doing FSDP2 or
torchao float8 training had no way to checkpoint but converting every
parameter back to bf16 by hand. That is a bug, and the fix is lossless.
`save_dtype="fp8"` is the other half, and it is a trade: a quarter of the size
for four significant bits.

Alongside it, two pieces of the Python surface stop being surprising:
`CheckpointManager` no longer works out its own topology from the launcher's
environment variables, and `flatten_state_dict` finally has a public inverse.
The first is a behaviour change and the migration is one line — see below.

### Added

- **`unflatten_state_dict`**, the inverse of `flatten_state_dict` and public
  for the same reason it is. A caller that flattened its own state and handed
  the result to `save_tensors` had no supported way back: the only
  implementation lived inside `CheckpointManager._apply_loaded`, welded to the
  step that calls `load_state_dict` on live objects. Anything holding the
  bytes but no objects — a converter, a checkpoint inspector, Ravex — had to
  either reimplement it or accept the applying it did not want. It reads both
  shapes that get written, `<prefix>._blob` and `<prefix>._metadata`, and
  `_apply_loaded` is now that function plus the loop that applies.


- **Float8 tensors can be stored.** `torch.float8_e4m3fn`, `torch.float8_e5m2`
  and the four variants this torch exposes (`e4m3fnuz`, `e5m2fnuz`, `e8m0fnu`,
  `e4m3b11fnuz`) are accepted on the direct tensor path and come back with the
  identical bits. Nothing else was needed to store them — Moonclip reads the
  tensor's own buffer, and the buffer is bytes — only for `get_element_size`
  to know they are one byte wide. It did not, and the failure was a hard
  `ValueError` in the middle of a training run rather than a degraded save.
  No configuration: a float8 tensor is stored as float8 whatever `save_dtype`
  says, because that setting names what fp32 is cast *down* to and applying it
  here would have cast it back *up*, doubling the size of the one dtype chosen
  to make things smaller.
- **`save_dtype="fp8"` and `save_dtype="fp8_e5m2"`.** fp32, fp16, bf16 and
  fp64 quantize to one byte per element against a per-tensor scale, recorded
  as `quant_scale` on the manifest entry and multiplied back in on load, so
  training gets its original dtype back the same way `save_dtype="bf16"`
  already worked. Bare `"fp8"` means e4m3, matching torchao and Transformer
  Engine.

  **This one is lossy, and more so than it looks.** e4m3 keeps four
  significant bits, which is a few percent of relative error on every element
  — twenty times what bf16 costs. It is a reasonable trade for an archived
  copy or for analysis, and a poor one for a checkpoint a run will resume
  from; optimizer moments in particular do not survive it. The manifest
  records the scale per tensor, so a quantized checkpoint says what it is
  rather than looking like a full-precision one that went wrong.

  The conversion agrees with torch bit for bit. Checked on torch 2.12 across
  all 256 patterns of both formats and roughly 22000 values chosen to sit on
  the rounding ties, the subnormals and the specials: every in-range value
  encodes to the identical byte, and the decode tables match
  `.view(torch.float8_*).float()` exactly. The one deliberate difference is at
  the top of the range, where a value pushed past `max_finite` by rounding
  saturates instead of becoming a NaN — turning the largest weight of every
  tensor into a NaN would be a poor price for matching torch there. A real
  infinity still becomes a NaN in e4m3fn, which has no infinity to put it in,
  and stays an infinity in e5m2, which does.

  A tensor whose finite values are all zero, or so small that the scale would
  not be a normal float, is stored against a scale of 1.0 rather than dividing
  by nothing. Non-finite elements are left out of the scale entirely: with one
  infinity counted, the scale is infinite and every other value in the tensor
  quantizes to zero, so a single diverged element would erase the tensor
  around it. The infinity itself still survives as a NaN, so nothing is
  hidden.

- **`last_queue_wait()`**, on `MoonclipManager` and `CheckpointManager`: how
  long the last save spent waiting for the previous one to drain, in seconds.

  One save is allowed in flight, so a writer that has not finished stops the
  next `save_tensors` before any of its own work begins. From outside Moonclip
  that is indistinguishable from the shadow copy having been slow — one call,
  one duration — and the two have nothing to do with each other: the copy is
  memory bandwidth and grows with the model, the wait is backpressure and
  grows with the checkpoint cadence and the speed of the storage. Summed, they
  point at neither. Ravex reports them as separate phases on the strength of
  this.

  The number already existed and `MOONCLIP_PROFILE=1` already printed it. What
  it could not do is reach a program, and a caller that has to turn on a
  profiler and read stderr does not have the number at the moment the question
  comes up, which is mid-run on a machine being billed by the hour.

  Read it on the thread that just called `save_tensors` and it describes that
  call. Zero when nothing was in flight, and always zero with `async_save`
  off, where the write happens on the calling thread and is the write rather
  than a queue in front of it.

- **`save_dtype` may now be chosen per tensor**, as an ordered dict of glob
  pattern to dtype:

  ```python
  CheckpointManager(save_dtype={"optimizer/*": "bf16"})
  ```

  `*` matches any run of characters, everything else is literal, and **the
  first matching rule wins** — so an exception is written by putting it first,
  `{"model/*": "none", "*": "bf16"}`. A tensor matching no rule is stored as
  it arrived. A plain string is unchanged in meaning and still casts
  everything, so no existing configuration moves.

  One dtype for a whole snapshot was the wrong shape, and the measurement says
  how wrong. On a 1.5B model under FSDP2, per rank: the weights are about a
  third of the bytes and delta well, −70%; `exp_avg` and `exp_avg_sq` are the
  other two thirds and delta essentially not at all, −1.1% and −4.0%. Two
  consecutive Adam moments differ across nearly every mantissa bit — with
  β₁ = 0.9 a tenth of the value is replaced each step — so there is nothing in
  the XOR for a compressor to find. **85% of the bytes written are the part
  that does not compress**, and it is also the part that tolerates the least
  precision: `exp_avg_sq` enters Adam through `sqrt(v)`, which halves the
  relative error, which is why 8-bit optimizers are ordinary practice. Casting
  only the moments to bf16 halves 85% of the volume and leaves the model
  alone.

  Nothing in Moonclip knows what an optimizer is, and that is the design: the
  structure separating the components already exists in the names the caller
  passes, so a second channel to carry it could only add a way for the two to
  disagree. `model/` and `optimizer/` are what Moonclip's own PyTorch layer
  writes; a caller that names its tensors differently writes its own patterns.

  A pattern matching none of a rank's tensors is reported on stderr, once. It
  is this feature's quiet failure — `{"weight": "bf16"}` reads as if it did
  something and matches nothing, because names arrive as `model/weight` — and
  it is the same shape as the `save_dtype` typo that has always been refused.
  A complaint rather than a refusal, because on a sharded save a pattern
  matching nothing *on this rank* is legitimate.

- **`save_dtype="fp64"`.** A widening target, and the only one: it recovers no
  precision the source did not have, it writes twice the bytes. It is here for
  reference runs and numerical bisection, which want a whole snapshot in one
  width to diff against a reference implementation and otherwise have to make
  a second full copy of the state outside Moonclip. A tensor that is already
  float64 is untouched, as before.

### Changed

- **Python 3.9 and 3.10 are no longer supported.** The floor is 3.11, and no
  cp39 or cp310 wheel is published.

  The list is [the Python devguide's](https://devguide.python.org/versions/)
  rather than a judgement of our own about who is still out there. 3.9 reached
  end-of-life on 31 October 2025, ten months before this release. 3.10 is
  still in security-only maintenance, but it reaches end-of-life in **October
  2026** — two months from now — so stopping there would have meant doing this
  again almost immediately. 3.11 runs to October 2027.

  Three lists move together here and all three were changed: the test matrix
  in `ci.yml`, the classifiers in `pyproject.toml`, and the wheel build list
  in `release.yml`. The last is the one that matters at tag time — it was
  still building `cp39` and `cp310`, so a tag would have published wheels for
  two interpreters the package no longer claims to support.

  3.15 is deliberately absent rather than watched. Moonclip ships a compiled
  wheel per interpreter, so a version it tests is a version it can publish,
  and there is no cp315 manylinux to build against yet.

- **`keep_base_in_memory` is now decided per tensor rather than per
  snapshot.** It used to be switched off entirely whenever `save_dtype` cast
  anything, because what a later delta is computed against is the bytes on
  disk and for a cast tensor those are not the bytes that arrived. That is
  still true, and the test is now `original_dtype`, which is set exactly when
  the stored bytes and the incoming bytes differ. So the ordinary
  configuration — moments to bf16, weights untouched — keeps the weights in
  memory, which is the third of the state where the delta actually pays, and
  where the retained base removes 36% of the write path's CPU.

  Nothing downstream needed changing for a partial base: `BaseCache` looks
  each tensor up by name and falls back to storage on a miss.

- **`shuffle::element_size` knows `complex128`, `complex32` and the six
  float8 names.** A dtype missing from that table falls back to one byte,
  which turns the byte-plane filter into a no-op — safe, never a corruption,
  and completely silent. `complex128` was in exactly that position: stored
  correctly at 16 bytes an element and shuffled as if it were bytes, so its
  deltas compressed worse than they had to with nothing anywhere to say so.
  Extending the table does not affect checkpoints already written; the load
  path unshuffles only when the entry's `shuffled` flag is set, and a delta
  written under the old width did not set it.

- **`torch.uint32`, `torch.uint64` and `torch.complex32` are accepted** on the
  direct tensor path, which was refusing them with a hard `ValueError`
  mid-run. The quantized dtypes (`qint8`, `quint8`, `qint32`, `quint4x2`,
  `quint2x4`) are still refused, and deliberately: their scale and zero-point
  are properties of the tensor rather than of the buffer, and a `TensorEntry`
  has nowhere to keep them, so storing the bytes would produce a checkpoint
  that loads without complaint and holds integers nobody can turn back into
  numbers.


- **`CheckpointManager` no longer decides its own topology.** It used to read
  `RANK`/`WORLD_SIZE` from the environment whenever it was not told, and adopt
  them. That looked like a convenience and behaved like a trap, because
  adopting a detected world size can only ever take capability away: `save()`
  refuses outright when `world_size != 1`, directing the caller to the
  explicit `create_snapshot`/`save_rank`/`finalize_snapshot` flow. So the same
  code saved fine under `python train.py` and raised under `torchrun`, decided
  by nothing the code could see.

  Ravex is where that bill came due. It builds a manager per rank against a
  directory per rank — every store single-rank by construction — caught the
  refusal in the `except` around backend construction, and fell back to
  `torch.save` with a single log line. Every distributed run quietly lost
  Moonclip checkpointing and kept training.

  The environment is now consulted only to decide whether the question is
  ambiguous. **A single process is unaffected**: nothing to disagree with is
  still `(1, 0)`, no configuration, exactly as before. Under a launcher saying
  otherwise, with nothing stated, construction raises and the message names
  both detected numbers and all three ways forward. `world_size="auto",
  rank="auto"` is the old behaviour, still available and now asked for by
  name.

  Migration is one line, and there is no silent path: any run affected gets an
  error telling it what to write.

- `_env.py` claimed "No PyTorch dependency" while importing
  `torch.distributed` in its first detection step. The import was always
  optional and local, and the module only ever loads under `moonclip.pytorch`
  — which is the layer allowed to know about torch — so the code was fine and
  the sentence was not.


- `TensorEntry` gained `quant_scale`, optional and defaulted. Manifests
  written before this deserialize unchanged — they hold no float8 entries, so
  the absent value is the correct one rather than a missing one. The format
  version is unmoved at 2.


## 0.0.8 — 2026-08-21

S3 stopped being a one-way street. A gathered checkpoint of a 1B model with
Adam is around 11 GiB, and every write was a single `PUT` — which S3 refuses
over 5 GiB. What did arrive could not be read back either, because the remote
support only ever pushed. Both were found on a six-node bench rather than in
the tests, which run against MinIO: it accepts what S3 does not, and that is
the whole reason neither showed up in 0.0.7.

### Added

- **Very large objects reach S3.** Every write was a single `PUT`, and S3
  refuses one over 5 GiB — the size an ordinary gathered checkpoint reaches on
  its own, since a 1B model with Adam is around 11 GiB. Past a threshold a
  write now becomes a multipart upload: create, one request per part, complete,
  and — the part that is easy to leave out — `AbortMultipartUpload` on every
  way out other than success, because parts belonging to an upload that was
  neither completed nor aborted stay in the bucket, invisible to a listing and
  still billed. The part size grows with the object so the count stays under
  S3's ceiling of 10000. Not caught earlier because the integration tests run
  against MinIO, which accepts single `PUT`s far larger than S3 does.
- **A store can be pulled back from the remote.** Remote support was push-only:
  `sync_now()` sent local to remote and nothing read the other way, so the step
  to resume from came from the *local* manifest and a bucket was a backup you
  could not resume from. Measured on a six-node bench: a node whose disk had
  been replaced started from scratch with its own data sitting in the bucket,
  and took every other rank with it. `restore_from_remote` fills an empty store
  from the remote, and brings back the whole store rather than only its
  snapshots — a caller's sidecar files come back with it.
- **The multipart threshold is configurable**, `S3Config::single_put_limit`,
  defaulting to `SINGLE_PUT_LIMIT` as before. It exists so the choice can be
  tested: at the default, the only way to watch `put` take the multipart path
  is to actually move four gigabytes, which on an ordinary uplink is over an
  hour. That the ceiling is real is the service's business and documented;
  that we dispatch on it is ours, and now a test says so for a few megabytes.
- **`list_multipart_uploads` and `abort_multipart_upload`.** Parts belonging
  to an unfinished upload do not appear in `ListObjectsV2`, so `list` cannot
  see them, retention never reclaims them, and the bill counts them the whole
  time. `put_multipart` has always aborted on every way out other than
  success — but nothing could check that it did, and an upload interrupted by
  a machine going away was nobody's to clean up. Now both are possible.
- **`etag`**, which reports what the service says about an object. The cheap
  way to tell how one was written: a multipart upload's ETag ends in
  `-<part count>` and a single `PUT`'s does not, on S3 and R2 alike, though
  the two compute the hash differently.

### Fixed — data loss

- **A merge could unlink a base a rank was still writing against.**
  `do_full_merge` correctly keeps unfinalized snapshots out of the fold — they
  belong to other ranks to finish — and then unlinked the base regardless. What
  survived was a delta naming a base no longer on disk: `load` answered
  NotFound and startup recovery discarded a checkpoint that was whole. The
  window is real between `create_snapshot` and the first rank reaching
  `save_rank_in_pool`, since no pin exists yet — and pins would not close it
  anyway, being per-process while co-located ranks are not.
- **The base pin was released too early.** It now covers the push, or a merge
  is free to fold the base away between the last byte of a pack and the
  snapshot appearing in the manifest. It is still released before retention,
  because a pin held there is one the same thread would wait on itself.

### Fixed

- **A forced merge could go quiet for twenty minutes.** The claim retries and
  the unlink each had their own 300-second budget, taken back to back, and this
  path also runs at process exit — where a scheduler's grace period is already
  counting. They are now **one** budget covering both, with the unlink coming
  out of whatever the claim left.
- **A forced sync could leave the bucket holding a checkpoint that does not
  load.** The manifest names snapshots by id, and `sync_now()` handed the whole
  store to one walk, so the backend's listing order decided what went up first.
  A manifest that arrived before the packs it named made the bucket present
  itself as a checkpoint and fail on the first read — seen on the bench as
  `Checkpoint not found: snapshots/cdc000df-.../rank_0.pack`. The manifest now
  goes last, always, which makes an interrupted sync leave the remote *behind*
  rather than *inconsistent*: an older checkpoint costs some progress, a
  manifest naming absent data costs the run. The periodic path already had this
  order; the forced one did not.

## 0.0.7 — 2026-08-18

Retention and merging stopped being able to pull a snapshot out from under a
reader, and the save path stopped being able to wedge the interpreter. Both are
things that had to go wrong at the wrong moment to be seen at all, which is why
neither showed up in 0.0.6.

### Fixed — data loss

- **A merge could unlink a snapshot somebody was still reading.** `InFlight`
  tracked what was being read, but nothing made the unlink *wait* for it: the
  window between deciding to fold a snapshot and removing its files was open,
  and a load that had already resolved its paths would find them gone.
  `unlink_snapshots` now waits for readers to leave before it removes anything,
  and `InFlight` grew the claim and wait primitives to make that expressible
  rather than a sleep. A reader that arrives after the claim is made does not
  get in.
- **Directories were created without being recorded or synced.** A crash between
  creating a directory and writing into it left a path that existed and a parent
  that did not know about it — recoverable on most filesystems, not on all of
  them, and never detectably. `create_dirs_recording_new` tracks what it made
  and fsyncs the parents, so the tree a snapshot lives in is as durable as the
  snapshot.
- **Retention unlinked while holding the lock.** `apply_retention` now returns
  the evicted snapshots and lets the caller remove them after releasing the
  lock, which is both shorter to hold and the only order in which the wait above
  can work.

### Fixed — deadlock

- **`save` and `save_rank` could wedge the interpreter, roughly one run in
  three.** `MoonclipManager::save_tensors` wrapped both the shadow copy *and*
  `inner.save` in `crate::pool::install`. `inner.save` reaches
  `AsyncSaver::submit`, which **blocks** until the previous save drains — so the
  wait happened on one of our own rayon workers. That worker is one the pool has
  lost, and it can be holding a stolen piece of the `process_tensors_parallel`
  whose completion is exactly what would release it: the save waits for work
  only the waiter could finish.

  The copy stays in the pool; the blocking call moved out. `AsyncSaver::submit`
  now carries a `debug_assert!(rayon::current_thread_index().is_none())` so the
  pattern cannot come back unnoticed.

  Measured before the fix: 10 of 30 isolated repros wedged, 3 of 6 full suites.
  After, on a 128-core box — a wider pool than the one where it was found, so
  more workers and more ways to interleave — 0 of 60 and 0 of 10.

### Changed

- **`PendingDeletes` is only built when a remote is configured.** Without one
  there was nothing to eventually delete remotely, and the structure grew for
  the life of the process anyway.
- **`MergeOutcome`** replaces the boolean a merge used to return, so "nothing to
  do", "folded" and "declined because a reader is inside" stop being the same
  answer to the caller.

### Notes

Nothing here changes the pack format: a 0.0.6 checkpoint reads unchanged.

The Rust suite goes from 162 to 167 tests, the new ones covering the reader/merge
interaction and retention with no remote configured.


## 0.0.6 — 2026-08-17

Everything an external review of the 0.0.4 artifacts found, plus the four things
that turned up while fixing them. Each entry below has a regression test that
fails on 0.0.4.

**There is no 0.0.5.** It was prepared, merged and never published: the review
that produced the rest of this list arrived first, and shipping the small half
on its own would have meant a release whose headline fix was a warning about a
bug that is now fixed. Its entries are folded in below.

Nothing here changes the pack format. A 0.0.4 checkpoint reads unchanged, and
one written by 0.0.6 is readable by 0.0.4 — with the same bugs.

### Fixed — data loss

- **Merging dropped tensors the model gained and resurrected ones it lost.**
  `do_full_merge` rebuilt the merged snapshot from the **base** snapshot's
  tensor list, so the model's shape at the base decided what survived the fold.
  An adapter added mid-run, a growing head, a pruned layer: the merged
  checkpoint loaded without complaint, holding the wrong set of parameters. It
  walks the newest delta now — that list *is* the state dict at the step the
  merge stands in for, and it is what a load of that snapshot would return.
  Two more defects came with it: intermediate deltas were replayed in sequence,
  which corrupted any tensor that changed and changed back (the newest delta
  says "identical to the base" and the replay left the intermediate value), and
  `original_dtype` was dropped, so merging a `save_dtype="bf16"` checkpoint
  quietly stopped uncasting it on load. Merging is off by default
  (`merge_stride=0`), so this only ever reached people who turned it on.
- **A merge could delete the base a save was reading.** `save_sync` takes its
  base from the manifest and releases the lock before reading it; the merger
  holds the lock only while deciding what to fold. Overlapping those windows
  failed the save outright (`Checkpoint not found: snapshots/…/rank_0.pack`)
  or, worse, published a delta pointing at a base the merge had already
  removed — broken on the next `load_latest`, and discarded by startup recovery
  as an orphan. There is now a registry of what is being read
  (`crate::inflight`): a merge does not consume a snapshot somebody is inside,
  and a save does not pick up a base a merge has claimed. Neither side waits
  for the other — the merge stands down and runs on the next notify, the save
  writes a full snapshot for that one step.
- **Multi-rank saves lost each other's shards.** Every rank reloaded
  `manifest.json`, inserted its own entry and wrote the whole file back — a
  read-modify-write with no lock, across processes. The Python layer hid it by
  serialising the ranks behind a barrier, which made the README's "each rank
  saves its own shard independently" false and a multi-GPU save sequential. A
  rank now writes only its own pack; `finalize_snapshot` assembles the snapshot
  from the descriptors in those packs. One writer, no lock, and the shards go
  in parallel.

### Fixed — checkpoints that could not be read or recovered

- **Tied weights became unreadable when the tensor order changed.**
  Deduplication stores the first of a set of identical tensors and records the
  rest as aliases of it. Which one comes first is the state dict's iteration
  order, and wrapping a model differently is enough to swap them: the tensor
  that used to be the alias then carries the bytes, is unchanged since the
  base, and is written `Skipped` — and resolving that skip landed on the base's
  alias entry, which holds no bytes. `Tensor 'head' is an alias of 'emb' and
  must be resolved after the snapshot's other tensors`, on a checkpoint that
  was completely intact. The base lookup follows the reference now.
- **A checkpoint where nothing changed could not be recovered.** With every
  tensor skipped there are no bytes to write, so no pack was written — and the
  pack is what carries the descriptor that startup recovery rebuilds a lost
  snapshot from. A process killed between the save and the manifest write left
  that checkpoint unrecoverable, in the case that is ordinary rather than
  exotic: fine-tuning, where whole stretches of the model do not move. A pack
  holding just the descriptor is always written now, a few hundred bytes.
- **No `fsync` anywhere in the write path.** The temp-file-then-rename was
  atomic for readers and said nothing about power: the rename could reach the
  disk while the data was still in the page cache, leaving a pack of exactly
  the right length full of zeros, vouched for by the manifest. `flush()`
  documented "durably on disk" and did not deliver it. The data is now synced
  before the rename and the directory after it. `MOONCLIP_FSYNC=0` restores the
  old behaviour where the checkpoint is not the thing being protected.

### Fixed — quietly wrong

- **The fp32→bf16 cast could turn a NaN into +Inf.** bf16 keeps the top 7
  mantissa bits, so a NaN whose payload sits below bit 16 — `0x7F800001`, which
  is what comparisons against a corrupted tensor tend to produce — reached the
  truncation with a zero mantissa under an all-ones exponent, and that is
  infinity. The quiet NaN `0x7FC00000` was never affected, which is why no test
  caught it. NaN is mapped to a NaN explicitly now, sign and the surviving
  payload bits kept. It only ever affected `save_dtype="bf16"`, and what it
  cost was the evidence: a diverged run saved looking finite.
- **`max_rollback_snapshots` was never read.** Defined, defaulted, documented
  and passed in from Python, and no code consulted it — so every snapshot that
  ever landed on `rollback_interval_steps` kept its exemption from retention
  forever and the store grew without bound. Only the newest N are protected
  now; past that they become ordinary snapshots again and retention prunes them
  in its own order. `0` disables rollback protection, as it already did for the
  interval.
- **`save_final()` uploaded before the merge finished.** `merge_now()` queued a
  merge on another thread and returned; `sync_now()` waited only for the save
  thread, so the final merged snapshot — the one every earlier checkpoint had
  just been folded into — could still be being written when the upload listed
  the files. `merge_now()` blocks until the merge is done and reports its
  failure.
- **Deletions never reached the remote.** Retention and the merger deleted
  locally and stopped there, so `keep_last` bounded the SSD while the bucket
  kept every pack the run ever wrote. Deleted keys are now queued and removed
  on the syncer's next pass. Only keys this process deleted: listing the remote
  and removing whatever is not local would erase a backup the first time a
  fresh machine pointed at it.
- **A typo in `save_dtype` was silently ignored.** `DType::from_str` mapped
  anything it did not recognise to "do not cast", so `save_dtype="bfloat"`
  produced full-precision checkpoints and said nothing. It is `DType::parse`
  now and returns an error.
- **`save_dtype` skipped float64, float16 and bfloat16 sources.**
  `is_castable_float` declared them castable and `cast_tensor` had no arm for
  them, so those tensors were stored untouched at the size the setting was
  chosen to avoid. Every float dtype now converts to every other, through fp32.
- **An unknown dtype on load became float32.** `_DTYPE_MAP.get(dtype,
  torch.float32)` reinterpreted the bytes under a dtype that was not theirs
  whenever the element sizes divided — right shape, plausible numbers, no
  relationship to what was saved. It raises now, and `complex64`/`complex128`,
  which the byte path had always been able to *save*, can finally be read back.

### Fixed — S3 backend

- 404 was recognised by looking for the substring `"404"` in an error message,
  which also matched any object whose key contained those digits. The status is
  carried in the error type now.
- No retries at all: one 503, one reset connection or one DNS hiccup failed a
  checkpoint upload. Three attempts with backoff, for 5xx, 429 and transport
  errors only — a bad signature or a missing bucket still fails immediately.
- `ListObjectsV2` keys were used without unescaping XML entities, so a key
  containing `&` came back as `a&amp;b`. Every later read or delete used a key
  that does not exist: the object was unreachable and still billed.
- `get_range` fell through to the trait default, which downloads the whole
  object and slices it — the entire checkpoint over the network, once per
  tensor. It sends a `Range` header now.

### Fixed — packaging

- **`requirements.txt` was UTF-16LE**, so `pip install -r requirements.txt`
  failed to parse it. UTF-8 now.
- **Wheels carried `__pycache__`.** Every 0.0.4 wheel shipped cp314 bytecode
  from a working tree where the tests had already run: harmless, and six wheels
  for six interpreters holding one interpreter's `.pyc` files.
- **The `Development Status` classifier claimed `5 - Production/Stable`** on a
  0.0.x release. It is `4 - Beta`.

### Added

- **A source distribution on PyPI.** Wheels are still Linux x86_64 only, so
  until now `pip install moonclip` on macOS, Windows or aarch64 answered "no
  matching distribution found" — which reads as "this package does not exist"
  rather than "there is no wheel for your platform". pip can build from the
  sdist instead, given a Rust toolchain.

### Changed

- `merge_now()` blocks and returns a result instead of returning immediately.
- `DType::from_str` is `DType::parse` and returns `Result<DType>`.
- `RemoteSyncer::new` takes a `PendingDeletes` queue.
- `DeltaMerger::new` is crate-internal: a merger has to share the coordinator's
  in-flight registry or it deletes snapshots out from under readers, and there
  is no way to hand one in from outside.
- `is_castable_float` includes float64 again — this time because the cast
  exists.

## 0.0.4 — 2026-08-17

First release on PyPI (`pip install moonclip`) and crates.io. Until now the only
way in was `pip install git+…`, so the entries below are written for whoever did
that — and the first one is a reason to move.

### Fixed

- **`keep_last` erased the history instead of pruning it.** The total cap could
  only remove a whole snapshot *group* — a full plus every delta hanging off it.
  Since every delta is computed against the last full, a normal run has one
  group for thousands of steps, so any `keep_last` smaller than that group did
  not prune: it emptied the store. Found on real hardware with `keep_last: 2`,
  three checkpoints delivered and nothing left after shutdown. The cap now drops
  the oldest *delta*, one at a time; a full survives as long as some delta needs
  it as a base, which means the oldest surviving step can be older than the cap
  suggests. That is the honest answer instead of an unreadable checkpoint.
- **Merged snapshots were not recoverable.** `do_full_merge` wrote individual
  files with no pack descriptor, so a snapshot produced by the merger could not
  be recovered at startup — and the merge is exactly the moment when a run's
  whole history is concentrated into one snapshot.
- **Loading a multi-rank snapshot could read another rank's shard.** The rank was
  inferred from the tensor name, and under sharding every rank uses the same
  names. It is passed explicitly now.
- **`print_stats()` could take down the process.** It drew a rule with U+2500,
  which raises `UnicodeEncodeError` on a cp1252 console: a reporting call
  interrupted training that was checkpointing perfectly well.
- **`merge_stride` did not do what its name says**, and the chain-depth limit was
  checked after the stride, so a stride larger than `max_chain_depth` never hit
  the ceiling.
- Type stubs were out of sync with the code (`flush` missing from
  `CheckpointManager`, `keep_base_in_memory` undeclared) — which counts double
  now that the package ships `py.typed`.

### Added

- **A private thread pool**, sized `cores / LOCAL_WORLD_SIZE`, with
  `MOONCLIP_THREADS` overriding it. Previously every parallel pass used rayon's
  global pool at one thread per core, so eight ranks on a 128-core node ran 128
  threads each and competed with the application's own rayon. This is hygiene
  rather than speed: capping the threads to the per-process quota measured
  *slightly slower* on 8× RTX 5060 Ti (11.6 s against 10.6 s per handoff), and
  the time turned out not to be inside this crate at all.
- `MOONCLIP_PROFILE=1` now also reports how long a save waited for the previous
  one to drain. Moonclip keeps one write in flight, so from outside that wait is
  indistinguishable from a slow copy.
- `py.typed`, so installed type checkers honour the shipped stubs.

### Known limits

- **Wheels are Linux x86_64 (manylinux_2_28) only**, CPython 3.9-3.14. Other
  platforms have to build from source, which needs a Rust toolchain.
- **The speedup is 1.6-3.0×, not the 10-50× an early estimate suggested.** That
  number was projected before anything was measured. On dense pre-training with
  Adam every parameter changes at every step, so there is nothing to skip: what
  is left is 1.6-3.0× faster than `torch.save` and 1.9× smaller. The 6-10× size
  reduction remains plausible on fine-tuning, LoRA and adapters, where most
  tensors are identical between snapshots — it has not been measured yet.
- Pack files written before 0.0.3 have no magic bytes: they stay readable through
  the manifest, but cannot be recovered without it.
