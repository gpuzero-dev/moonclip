use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyString, PyTuple};
use std::collections::HashMap;
use std::sync::Arc;

use crate::cast::DTypePolicy;
use crate::coordinator::{Coordinator, CoordinatorConfig};
use crate::manifest::{CompressionAlgo, LineageConfig, RetentionPolicy, TensorStorage};
use crate::merger::MergerConfig;
use crate::remote_sync::RemoteSyncConfig;
use crate::s3::{S3Config, S3Storage};
use crate::storage::{LocalStorage, StorageBackend};
use crate::tensor::TensorData;

fn extract_metadata(metadata: Option<Bound<'_, PyDict>>) -> PyResult<HashMap<String, String>> {
    match metadata {
        Some(d) => {
            let mut m = HashMap::new();
            for (k, v) in d.iter() {
                m.insert(k.extract::<String>()?, v.extract::<String>()?);
            }
            Ok(m)
        }
        None => Ok(HashMap::new()),
    }
}

/// Turn the `save_dtype` argument into a policy.
///
/// A string is the uniform form and keeps meaning exactly what it always
/// meant: cast everything. A mapping is `{pattern: dtype}`, ordered — and
/// ordered is not incidental, because the first matching rule is the one that
/// applies. Python dicts have preserved insertion order since 3.7, and
/// iterating the `PyDict` here is what carries that order across, so
/// `{"model/*": "none", "*": "bf16"}` means what it reads as.
///
/// Anything else is refused rather than coerced: `save_dtype=torch.bfloat16`
/// is the plausible mistake, and it has a `__str__` that would parse.
fn parse_save_dtype(value: Option<&Bound<'_, PyAny>>) -> PyResult<DTypePolicy> {
    // Absent and `None` both mean "cast nothing", which is what the old
    // default string `"none"` meant. `Py_None` reaches here as a value, so it
    // is answered here rather than falling through to the type error.
    let Some(value) = value.filter(|v| !v.is_none()) else {
        return Ok(DTypePolicy::none());
    };
    if let Ok(s) = value.cast::<PyString>() {
        return Ok(DTypePolicy::parse(&s.extract::<String>()?)?);
    }
    if let Ok(d) = value.cast::<PyDict>() {
        let mut rules: Vec<(String, String)> = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            let pattern = k.cast::<PyString>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "save_dtype keys must be strings: they are glob patterns \
                     matched against tensor names, e.g. 'optimizer/*'",
                )
            })?;
            let dtype = v.cast::<PyString>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "save_dtype['{}'] must be a string such as 'bf16' or \
                     'none', not a torch.dtype",
                    pattern
                ))
            })?;
            rules.push((pattern.extract()?, dtype.extract()?));
        }
        return Ok(DTypePolicy::from_rules(rules)?);
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "save_dtype must be a string ('bf16') or a dict of glob pattern to \
         dtype ({{'optimizer/*': 'bf16'}}), not {}",
        value.get_type().name()?
    )))
}

fn get_element_size(dtype: &str) -> PyResult<usize> {
    match dtype {
        "torch.float32" | "torch.int32" => Ok(4),
        "torch.float64" | "torch.int64" => Ok(8),
        "torch.float16" | "torch.bfloat16" => Ok(2),
        "torch.int16" | "torch.uint16" => Ok(2),
        "torch.uint32" => Ok(4),
        "torch.uint64" => Ok(8),
        "torch.int8" | "torch.uint8" => Ok(1),
        "torch.bool" => Ok(1),
        // The byte path stores these fine — it reads the tensor's own buffer
        // — so refusing them only on the direct path would be an arbitrary
        // difference between two routes to the same bytes.
        "torch.complex32" => Ok(4),
        "torch.complex64" => Ok(8),
        "torch.complex128" => Ok(16),
        // Float8, one byte each. Until 0.0.9 these fell to the arm below, so
        // a model doing FSDP2 or torchao float8 training could not checkpoint
        // through the direct tensor path at all — it got "unsupported dtype
        // torch.float8_e4m3fn" and no way forward but converting every
        // parameter back to bf16 by hand. Nothing else was needed to store
        // them: Moonclip reads the tensor's buffer, and the buffer is bytes.
        //
        // All six are listed rather than the two anyone uses, because the
        // cost of a name is one match arm and the cost of a missing one is
        // that same hard failure, on the day someone runs on AMD (`fnuz`) or
        // turns on MX scaling (`e8m0fnu`).
        "torch.float8_e4m3fn"
        | "torch.float8_e5m2"
        | "torch.float8_e4m3fnuz"
        | "torch.float8_e5m2fnuz"
        | "torch.float8_e8m0fnu"
        | "torch.float8_e4m3b11fnuz"
        | "torch.float8_e5m3fnu" => Ok(1),
        // The quantized dtypes (`qint8`, `quint8`, `qint32`, `quint4x2`,
        // `quint2x4`) are absent on purpose, and unlike the float8 case that
        // absence is not an oversight waiting to be filled in. Their scale
        // and zero-point are properties of the *tensor*, not of the buffer,
        // and a `TensorEntry` has nowhere to put them. Storing the bytes
        // would produce a checkpoint that loads without complaint and holds
        // integers nobody can turn back into numbers. The refusal below is
        // the honest answer; dequantize before saving.
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported dtype {}",
            dtype
        ))),
    }
}

/// Tensor data captured under the GIL. Anything large is kept as a raw
/// pointer + length so the actual byte copy happens in parallel with the
/// GIL released, instead of serially inside the collect loop.
enum PendingBytes {
    Owned(Vec<u8>),
    Borrowed { ptr: usize, len: usize },
}

struct PendingTensor {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    bytes: PendingBytes,
}

/// Borrow a Python buffer without copying it, if that is safe to do.
///
/// Only `bytes` qualifies: it is immutable, so nothing can resize or free it
/// while the GIL is released, and the caller's dict holds it alive for the
/// whole call. `bytearray` and everything else fall back to a copy taken here
/// under the GIL — a mutable buffer could be reallocated out from under the
/// borrowed pointer.
fn borrow_or_copy(value: &Bound<'_, PyAny>) -> PyResult<PendingBytes> {
    if let Ok(b) = value.cast::<PyBytes>() {
        let slice = b.as_bytes();
        return Ok(PendingBytes::Borrowed {
            ptr: slice.as_ptr() as usize,
            len: slice.len(),
        });
    }
    Ok(PendingBytes::Owned(value.extract::<Vec<u8>>()?))
}

fn collect_tensors(tensors: &Bound<'_, PyDict>) -> PyResult<Vec<PendingTensor>> {
    let mut result = Vec::new();
    for (key, value) in tensors.iter() {
        let name: String = key.extract()?;
        // Old form: a (shape, dtype, bytes) tuple.
        if let Ok(tuple) = value.cast::<PyTuple>() {
            let shape: Vec<usize> = tuple.get_item(0)?.extract()?;
            let dtype: String = tuple.get_item(1)?.extract()?;
            let bytes = borrow_or_copy(&tuple.get_item(2)?)?;
            result.push(PendingTensor {
                name,
                shape,
                dtype,
                bytes,
            });
        }
        // New form: a PyTorch tensor straight through. `value` is already a
        // Bound<PyAny>, so the presence of `data_ptr` is the only test that
        // distinguishes a tensor here.
        else if value.hasattr("data_ptr")? {
            let shape: Vec<usize> = value.getattr("shape")?.extract()?;
            let dtype_full = value.getattr("dtype")?.str()?.to_string();
            let dtype = dtype_full
                .strip_prefix("torch.")
                .unwrap_or(&dtype_full)
                .to_string();

            // Both checks guard the raw read below, and neither is paranoia:
            // `data_ptr()` on a CUDA tensor is a device address, and reading it
            // as host memory is a segfault at best. A non-contiguous tensor's
            // elements are not the `numel * element_size` bytes that follow the
            // pointer, so the read would silently store the wrong data — and
            // could run past the end of the storage. Refuse both; the caller
            // gets a message naming the fix.
            let device = value.getattr("device")?.getattr("type")?.extract::<String>()?;
            if device != "cpu" {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "tensor '{}' is on device '{}'; move it to CPU first \
                     (t.detach().cpu()) — Moonclip reads host memory directly",
                    name, device
                )));
            }
            if !value.call_method0("is_contiguous")?.extract::<bool>()? {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "tensor '{}' is not contiguous; call .contiguous() first — \
                     Moonclip reads the bytes that follow data_ptr()",
                    name
                )));
            }

            let numel: usize = value.call_method0("numel")?.extract()?;
            let data_ptr: usize = value.call_method0("data_ptr")?.extract()?;
            let element_size = get_element_size(&format!("torch.{}", dtype))?;
            let nbytes = numel * element_size;
            result.push(PendingTensor {
                name,
                shape,
                dtype,
                bytes: PendingBytes::Borrowed {
                    ptr: data_ptr,
                    len: nbytes,
                },
            });
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Value for '{}' is not a supported type (must be tuple or torch.Tensor)",
                name
            )));
        }
    }
    Ok(result)
}

/// Copy pending tensor bytes into owned buffers, in parallel.
///
/// This is the shadow copy, and it is the only full copy of the state that
/// the save path takes: it exists so the training loop can mutate its tensors
/// again the moment `save` returns, while the writer works from these buffers.
///
/// SAFETY: borrowed pointers come either from CPU-contiguous torch tensors
/// (checked in `collect_tensors`) or from immutable `bytes` objects. Both are
/// held alive by the caller's dict for the whole duration of the call, and
/// this runs — with the GIL released, so the training thread is still blocked
/// inside the call — strictly within that window, reading and never writing.
///
/// **That argument covers the calling thread and no other.** With the GIL
/// released, a second Python thread can run, and one holding a reference to
/// the same tensor can `resize_()` or `set_()` it — which reallocates the
/// storage and leaves these pointers dangling — or assign into it, which
/// races the read and stores a mixture of two states. Neither is detectable
/// from here: `data_ptr()` was valid when it was taken.
///
/// So it is a contract rather than a guarantee, and it is written where users
/// can find it: `MoonclipManager.save_tensors` in `moonclip.pyi` says the
/// tensors must not be mutated for the duration of the call, and points at the
/// `(shape, dtype, bytes)` path for anyone whose EMA updater, pruning callback
/// or evaluation loop touches the model from another thread.
fn materialize_tensors(pending: Vec<PendingTensor>) -> Vec<TensorData> {
    use rayon::prelude::*;

    pending
        .into_par_iter()
        .map(|p| {
            let data = match p.bytes {
                PendingBytes::Owned(v) => v,
                // An empty tensor's `data_ptr()` may be null, and
                // `from_raw_parts` requires a non-null pointer even for a
                // zero length.
                PendingBytes::Borrowed { len: 0, .. } => Vec::new(),
                PendingBytes::Borrowed { ptr, len } => {
                    unsafe { std::slice::from_raw_parts(ptr as *const u8, len) }.to_vec()
                }
            };
            TensorData {
                name: p.name,
                shape: p.shape,
                dtype: p.dtype,
                data,
            }
        })
        .collect()
}

/// A `SnapshotDescription` as a plain dict.
///
/// Plain dicts rather than a `#[pyclass]`, matching `list_snapshots`: what
/// comes back here is data to read, not an object with behaviour, and a dict
/// pickles, prints and compares without anyone importing a type to do it.
fn description_dict<'py>(
    py: Python<'py>,
    described: &crate::coordinator::SnapshotDescription,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", described.id.to_string())?;
    d.set_item("step", described.step)?;
    d.set_item("created_at", described.created_at.to_rfc3339())?;
    d.set_item("is_delta", described.is_delta)?;
    d.set_item(
        "base_snapshot_id",
        described.base_snapshot_id.map(|id| id.to_string()),
    )?;
    d.set_item("rank", described.rank)?;
    d.set_item("ranks", described.ranks)?;

    let meta = PyDict::new(py);
    for (k, v) in &described.metadata {
        meta.set_item(k, v)?;
    }
    d.set_item("metadata", meta)?;

    let mut tensors = Vec::with_capacity(described.tensors.len());
    for t in &described.tensors {
        let e = PyDict::new(py);
        e.set_item("name", &t.name)?;
        e.set_item("shape", t.shape.clone())?;
        e.set_item("dtype", &t.dtype)?;
        e.set_item("stored_dtype", &t.stored_dtype)?;
        e.set_item(
            "storage",
            match t.storage {
                TensorStorage::Full => "full",
                TensorStorage::DeltaXor => "delta",
                TensorStorage::Skipped => "skipped",
                TensorStorage::Alias => "alias",
            },
        )?;
        e.set_item("alias_of", t.alias_of.clone())?;
        e.set_item("raw_size", t.raw_size)?;
        e.set_item("compressed_size", t.compressed_size)?;
        e.set_item("hash_raw", &t.hash_raw)?;
        tensors.push(e);
    }
    d.set_item("tensors", tensors)?;
    Ok(d)
}

/// High-performance checkpoint manager for ML training.
#[pyclass]
pub struct MoonclipManager {
    inner: Coordinator,
}

#[pymethods]
impl MoonclipManager {
    #[new]
    #[pyo3(signature = (
        storage_root = "./checkpoints",
        compression_level = 3,
        max_full_snapshots = 5,
        max_deltas_per_full = 10,
        full_every_steps = 5000,
        delta_max_ratio = 0.95,
        world_size = 1,
        rank = 0,
        merge_stride = 0,
        merge_max_chain = 10,
        rollback_interval_steps = 10000,
        max_rollback_snapshots = 3,
        max_total_snapshots = None,
        s3_bucket = None,
        s3_region = "us-east-1",
        s3_prefix = "",
        s3_endpoint = None,
        s3_access_key = None,
        s3_secret_key = None,
        s3_path_style = false,
        sync_every_n_saves = 100,
        save_dtype = None,
        async_save = true,
        keep_base_in_memory = true,
        s3_session_token = None,
        window_steps = None,
        keep_every = None,
    ))]
    fn new(
        storage_root: &str,
        compression_level: i32,
        max_full_snapshots: usize,
        max_deltas_per_full: usize,
        full_every_steps: u64,
        delta_max_ratio: f64,
        world_size: u32,
        rank: u32,
        merge_stride: usize,
        merge_max_chain: usize,
        rollback_interval_steps: u64,
        max_rollback_snapshots: usize,
        max_total_snapshots: Option<usize>,
        s3_bucket: Option<&str>,
        s3_region: &str,
        s3_prefix: &str,
        s3_endpoint: Option<&str>,
        s3_access_key: Option<&str>,
        s3_secret_key: Option<&str>,
        s3_path_style: bool,
        sync_every_n_saves: u64,
        save_dtype: Option<&Bound<'_, PyAny>>,
        async_save: bool,
        keep_base_in_memory: bool,
        s3_session_token: Option<&str>,
        window_steps: Option<u64>,
        keep_every: Option<u64>,
    ) -> PyResult<Self> {
        let compression = if compression_level == 0 {
            CompressionAlgo::None
        } else {
            CompressionAlgo::Zstd {
                level: compression_level,
            }
        };

        let mut config = CoordinatorConfig {
            world_size,
            rank,
            compression,
            retention: RetentionPolicy {
                max_full_snapshots,
                max_deltas_per_full,
                full_snapshot_every_steps: full_every_steps,
                max_total_snapshots,
                window_steps,
            },
            lineage: LineageConfig {
                rollback_interval_steps,
                max_rollback_snapshots,
            },
            delta_max_ratio,
            merger: if merge_stride > 0 {
                Some(MergerConfig {
                    stride: merge_stride,
                    max_chain_depth: merge_max_chain,
                })
            } else {
                None
            },
            keep_every,
            remote_storage: None,
            remote_sync: None,
            save_dtype: parse_save_dtype(save_dtype)?,
            async_save,
            keep_base_in_memory,
        };

        let storage: Arc<dyn crate::storage::StorageBackend> = if let Some(bucket) = s3_bucket {
            // Keys not given are found here, not by the caller (GPU-267): in
            // the environment, a profile, or the machine's role (GPU-309).
            // See `crate::s3::signing`.
            let (access_key, secret_key, session_token, role) =
                crate::s3::signing(s3_access_key, s3_secret_key, s3_session_token)
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
                    .into_parts();

            let remote: Arc<dyn crate::storage::StorageBackend> = Arc::new(S3Storage::new(
                S3Config {
                    bucket: bucket.into(),
                    prefix: s3_prefix.into(),
                    region: s3_region.into(),
                    endpoint: s3_endpoint.map(|s| s.into()),
                    access_key,
                    secret_key,
                    session_token,
                    role,
                    path_style: s3_path_style,
                    timeout_secs: 30,
                    single_put_limit: crate::s3::SINGLE_PUT_LIMIT,
                }
                .with_auto_path_style(),
            )?);

            let local: Arc<dyn crate::storage::StorageBackend> =
                Arc::new(LocalStorage::new(storage_root)?);

            config.remote_storage = Some(Arc::clone(&remote));
            config.remote_sync = Some(RemoteSyncConfig { sync_every_n_saves });
            local
        } else {
            Arc::new(LocalStorage::new(storage_root)?)
        };

        let inner = Coordinator::new(storage, config)?;
        Ok(MoonclipManager { inner })
    }

    /// Save a checkpoint (single-rank mode).
    ///
    /// Values may be `(shape, dtype, bytes)` tuples or `torch.Tensor` objects.
    /// A tensor is read through `data_ptr()` with the GIL released, so its
    /// storage must not be mutated, resized or freed for the duration of this
    /// call — the calling thread is blocked inside it, so only another Python
    /// thread can do that. See the stub in `moonclip.pyi` for the contract as
    /// users see it.
    #[pyo3(signature = (step, tensors, metadata = None, full = false))]
    fn save_tensors(
        &self,
        py: Python<'_>,
        step: u64,
        tensors: Bound<'_, PyDict>,
        metadata: Option<Bound<'_, PyDict>>,
        full: bool,
    ) -> PyResult<String> {
        // The previous save drains before this copy is taken, not after:
        // otherwise two shadow copies of the state are alive at once
        // (GPU-443). And before the tensors' pointers are read, not after,
        // so the window in which another thread could change them stays one
        // copy long rather than one whole save.
        py.detach(|| self.inner.wait_for_previous_save());
        let pending = collect_tensors(&tensors)?;
        let meta = extract_metadata(metadata)?;
        // The shadow copy is Moonclip's work, so it belongs in Moonclip's pool
        // (see `crate::pool`) — the save pipeline installs it again downstream,
        // but this copy happens on the calling thread, before any of that.
        let id = py.detach(|| {
            let copying = std::time::Instant::now();
            let tensor_data = crate::pool::install(move || materialize_tensors(pending));
            self.inner.spent_copying(copying.elapsed());
            // `save` stays outside the pool. It blocks until the previous save
            // drains, and a blocked pool worker is a worker the pool has lost
            // — one that can be holding a stolen piece of the very
            // `process_tensors_parallel` whose completion would release it.
            // The save then waits for work only the waiter could finish, and
            // the training loop stops for good. See `AsyncSaver::submit`.
            self.inner.save_as(step, tensor_data, meta, full)
        })?;
        Ok(id.to_string())
    }

    /// Seconds the last `save_tensors` spent waiting for the previous save.
    ///
    /// Call it straight after `save_tensors`, on the same thread, and it
    /// describes that call. See `Coordinator::last_queue_wait` for what the
    /// number is and why it is worth having apart: a caller timing its own
    /// save sees the shadow copy and this wait as one duration, and they have
    /// different causes and different remedies. `MOONCLIP_PROFILE=1` prints it
    /// too, but a log line is not available to a program.
    fn last_queue_wait(&self) -> f64 {
        self.inner.last_queue_wait().as_secs_f64()
    }

    /// The newest step the remote holds a whole checkpoint of, as this
    /// process last put it up; None with no remote, or before the first sync
    /// (GPU-418). Against the step being saved it says whether the link keeps
    /// up with what is written.
    fn remote_step(&self) -> Option<u64> {
        self.inner.remote_step()
    }

    /// Every step the remote holds a whole checkpoint of, as this process
    /// last put them up; None with no remote, or before the first sync
    /// (GPU-422): the points a resume or a fork from the remote can start at.
    fn remote_steps(&self) -> Option<Vec<u64>> {
        self.inner.remote_steps()
    }

    /// Whether to save `step`, in a store opened with `window_steps`
    /// (GPU-517): ask for every step, checkpoints included, and save the ones
    /// it says yes to. Always True without a window. Cheap: no I/O, no wait.
    fn wants(&self, step: u64) -> bool {
        self.inner.wants(step)
    }

    /// Steps between two saves inside a window as the store last chose,
    /// or None without a window (GPU-517).
    fn cadence(&self) -> Option<u64> {
        self.inner.cadence()
    }

    /// Create a new snapshot (multi-rank: rank 0 only).
    #[pyo3(signature = (step, metadata = None))]
    fn create_snapshot(
        &self,
        py: Python<'_>,
        step: u64,
        metadata: Option<Bound<'_, PyDict>>,
    ) -> PyResult<String> {
        let meta = extract_metadata(metadata)?;
        // Writes the manifest, behind its lock (GPU-615): a save holding it
        // kept every Python thread waiting with this one.
        let id = py.detach(|| self.inner.create_snapshot(step, meta))?;
        Ok(id.to_string())
    }

    /// Save this rank's tensors into an existing snapshot (multi-rank).
    fn save_rank(&self, py: Python<'_>, snap_id: &str, tensors: Bound<'_, PyDict>) -> PyResult<()> {
        let uuid = uuid::Uuid::parse_str(snap_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let pending = collect_tensors(&tensors)?;
        py.detach(|| {
            let tensor_data = crate::pool::install(move || materialize_tensors(pending));
            // Same rule as `save_tensors`: the copy is pool work, the call
            // that waits on the queue is not.
            self.inner.save_rank(uuid, tensor_data)
        })?;
        Ok(())
    }

    /// Finalize a snapshot (multi-rank: rank 0 only).
    fn finalize_snapshot(&self, py: Python<'_>, snap_id: &str) -> PyResult<()> {
        let uuid = uuid::Uuid::parse_str(snap_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        // Waits for the saves in flight, applies retention and deletes what
        // it drops, which waits up to 30 s on a reader of those files: all of
        // it with the GIL released (GPU-615).
        py.detach(|| self.inner.finalize_snapshot(uuid))?;
        Ok(())
    }

    /// Block until any in-flight background save completes.
    /// Raises if the background save failed.
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.flush())?;
        Ok(())
    }

    /// Load a snapshot. Returns dict of tensor_name → bytearray.
    fn load<'py>(&self, py: Python<'py>, snap_id: &str) -> PyResult<Bound<'py, PyDict>> {
        let uuid = uuid::Uuid::parse_str(snap_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let tensors = py.detach(|| self.inner.load(uuid))?;
        let dict = PyDict::new(py);
        for (name, data) in tensors {
            dict.set_item(name, PyByteArray::new(py, &data))?;
        }
        Ok(dict)
    }

    /// Load the latest snapshot.
    fn load_latest<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyString>, Bound<'py, PyDict>)> {
        let (id, tensors) = py.detach(|| self.inner.load_latest())?;
        let dict = PyDict::new(py);
        for (name, data) in tensors {
            dict.set_item(name, PyByteArray::new(py, &data))?;
        }
        let id_str = PyString::new(py, &id.to_string());
        Ok((id_str, dict))
    }

    /// Load only the named tensors. Returns dict of tensor_name → bytearray.
    fn load_tensors<'py>(
        &self,
        py: Python<'py>,
        snap_id: &str,
        names: Vec<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let uuid = uuid::Uuid::parse_str(snap_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let tensors = py.detach(|| self.inner.load_tensors(uuid, &names))?;
        let dict = PyDict::new(py);
        for (name, data) in tensors {
            dict.set_item(name, PyByteArray::new(py, &data))?;
        }
        Ok(dict)
    }

    /// What a snapshot holds, without reading any of it.
    fn describe<'py>(&self, py: Python<'py>, snap_id: &str) -> PyResult<Bound<'py, PyDict>> {
        let uuid = uuid::Uuid::parse_str(snap_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let described = py.detach(|| self.inner.describe(uuid))?;
        description_dict(py, &described)
    }

    /// The newest finalized snapshot, described rather than loaded.
    fn describe_latest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let described = py.detach(|| self.inner.describe_latest())?;
        description_dict(py, &described)
    }

    /// List all finalized snapshots.
    fn list_snapshots<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let snaps = py.detach(|| self.inner.list_snapshots());
        let mut result = Vec::new();
        for s in snaps {
            let d = PyDict::new(py);
            d.set_item("step", s.step)?;
            d.set_item("id", s.id.to_string())?;
            d.set_item("is_delta", s.is_delta)?;
            d.set_item("total_compressed", s.total_compressed)?;
            d.set_item("total_raw", s.total_raw)?;
            d.set_item("skipped_tensors", s.skipped_tensors)?;
            d.set_item("delta_tensors", s.delta_tensors)?;
            d.set_item("full_tensors", s.full_tensors)?;
            d.set_item("ranks", s.ranks)?;
            let meta = PyDict::new(py);
            for (k, v) in &s.metadata {
                meta.set_item(k, v)?;
            }
            d.set_item("metadata", meta)?;
            result.push(d);
        }
        Ok(result)
    }

    /// Force merge all pending deltas.
    fn merge_now(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.merge_now())?;
        Ok(())
    }

    /// Pull this store back from the remote. Returns whether anything came.
    ///
    /// For a machine that came up without the store it had — replaced after a
    /// preemption, or simply given a different rank than last time. Until
    /// 2026-08-19 the remote was push-only, so the bucket held the checkpoint
    /// and no path led back to it.
    ///
    /// Brings down the manifest, the files beside the snapshots and the newest
    /// snapshot with its base; any other snapshot comes down when it is loaded
    /// (GPU-239).
    fn restore_from_remote(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(py.detach(|| self.inner.restore_from_remote())?)
    }

    /// Push everything to remote storage and wait for it.
    ///
    /// Raises if the data did not reach the remote, rather than logging and
    /// returning: a run whose checkpoints are not leaving the machine should
    /// find out while it can still do something about it.
    fn sync_now(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.sync_now())?;
        Ok(())
    }

    fn sync_prefix(&self, prefix: &str) -> PyResult<()> {
        Ok(self.inner.sync_prefix(prefix)?)
    }

    /// Reduce a finished run's store to its newest snapshot, the pinned ones
    /// and those at the steps of `keep`, here and in the bucket (GPU-644).
    ///
    /// Returns the steps dropped. The newest is read back and uploaded first,
    /// and nothing is dropped unless both went well.
    #[pyo3(signature = (keep = Vec::new()))]
    fn compact(&self, py: Python<'_>, keep: Vec<u64>) -> PyResult<Vec<u64>> {
        Ok(py.detach(|| self.inner.compact(&keep))?)
    }

    // These three take the manifest's lock, and the first two write it - on
    // Windows retrying for up to 5 s while a reader holds it - so the GIL is
    // released for them as for every other call that waits (GPU-615).
    fn pin(&self, py: Python<'_>, step: u64) -> PyResult<bool> {
        Ok(py.detach(|| self.inner.pin(step))?)
    }

    fn unpin(&self, py: Python<'_>, step: u64) -> PyResult<bool> {
        Ok(py.detach(|| self.inner.unpin(step))?)
    }

    fn pinned_steps(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        Ok(py.detach(|| self.inner.pinned_steps()))
    }
}

/// A bucket's objects by path: whole files in, whole files out (GPU-267).
///
/// Not a checkpoint store - no manifest, no tensors - and here anyway,
/// because saving files is Moonclip's whatever they hold: smith keeps the
/// wheels and kernels a machine compiled in a bucket through this, where
/// before it went through a second S3 client that Ravex carried for that
/// one use. Three calls, and every one of them releases the GIL: they are
/// network round trips, made from several threads at once.
#[pyclass(module = "moonclip")]
pub struct Bucket {
    inner: S3Storage,
}

#[pymethods]
impl Bucket {
    #[new]
    #[pyo3(signature = (
        bucket,
        prefix = String::new(),
        endpoint = None,
        region = None,
        path_style = None,
        access_key = None,
        secret_key = None,
        session_token = None,
        timeout = 30,
    ))]
    fn new(
        bucket: String,
        prefix: String,
        endpoint: Option<String>,
        region: Option<String>,
        path_style: Option<bool>,
        access_key: Option<&str>,
        secret_key: Option<&str>,
        session_token: Option<&str>,
        timeout: u64,
    ) -> PyResult<Self> {
        let (access_key, secret_key, session_token, role) =
            crate::s3::signing(access_key, secret_key, session_token)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
                .into_parts();
        let config = S3Config {
            bucket,
            prefix,
            // `us-east-1`, as for a checkpoint's bucket: R2 takes it as its
            // `auto`, and S3-compatible servers that check the region expect
            // it, where they would refuse `auto`.
            region: region.unwrap_or_else(|| "us-east-1".into()),
            endpoint,
            access_key,
            secret_key,
            session_token,
            role,
            path_style: path_style.unwrap_or(false),
            timeout_secs: timeout,
            single_put_limit: crate::s3::SINGLE_PUT_LIMIT,
        };
        let config = if path_style.is_none() { config.with_auto_path_style() } else { config };
        // An endpoint that is not an address is the caller's mistake, said as
        // one, not a failed request later.
        let inner = S3Storage::new(config)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Bucket { inner })
    }

    /// The object's bytes, or None when there is none.
    fn get<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Option<Bound<'py, PyBytes>>> {
        match py.detach(|| self.inner.get(path)) {
            Ok(data) => Ok(Some(PyBytes::new(py, &data))),
            Err(crate::error::MoonclipError::NotFound(_)) => Ok(None),
            Err(error) => Err(pyo3::exceptions::PyOSError::new_err(error.to_string())),
        }
    }

    /// Write the whole object: `bytes`, or anything with a buffer of bytes.
    ///
    /// `bytes` is sent as it is, never copied (GPU-615): it is immutable and
    /// the caller holds it for the call, so nothing can change or free it
    /// while the GIL is released. Taken as a `Vec`, a cache file of a few
    /// hundred megabytes was a second copy held through the upload. Anything
    /// else - a `bytearray`, a `memoryview` - is copied once from its buffer,
    /// since a mutable one could change under the upload; a `memoryview` used
    /// to be copied an element at a time.
    fn put(&self, py: Python<'_>, path: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let copied;
        let bytes: &[u8] = match data.cast::<PyBytes>() {
            Ok(b) => b.as_bytes(),
            Err(_) => {
                copied = pyo3::buffer::PyBuffer::<u8>::get(data)?.to_vec(py)?;
                &copied
            }
        };
        py.detach(|| self.inner.put(path, bytes))
            .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
    }

    /// Write the file at `source` as the whole object, read as it is sent, so
    /// one of many gigabytes takes no memory of its size (GPU-644).
    fn put_file(&self, py: Python<'_>, path: &str, source: std::path::PathBuf) -> PyResult<()> {
        py.detach(|| crate::storage::put_file(&self.inner, path, &source))
            .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
    }

    /// Remove the object; one that is not there is no error.
    fn delete(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        py.detach(|| self.inner.delete(path))
            .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
    }

    /// Every path under `prefix`, as given to `put`.
    fn list(&self, py: Python<'_>, prefix: &str) -> PyResult<Vec<String>> {
        py.detach(|| self.inner.list(prefix))
            .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
    }
}

#[pymodule]
fn moonclip(m: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    m.add_class::<MoonclipManager>()?;
    m.add_class::<Bucket>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
