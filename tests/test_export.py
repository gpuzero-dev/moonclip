"""A store's tensors written out as files other tools read (GPU-644)."""

import json
import struct

import pytest

torch = pytest.importorskip("torch")

from moonclip import CheckpointManager, MoonclipManager, describe_state_dict, write_tensors  # noqa: E402
from moonclip.pytorch import _tensor_to_bytes  # noqa: E402


def _store(tmp_path, **more):
    """A store with one state, and what `write_tensors` is asked for."""
    weights = {
        "head.weight": torch.randn(3, 5),
        "norm.scale": torch.randn(7, dtype=torch.bfloat16),
        "steps": torch.tensor(12),
        "mask": torch.tensor([True, False, True]),
        "empty": torch.empty(0, 4),
        **more,
    }
    manager = CheckpointManager(storage_root=str(tmp_path / "store"), async_save=False)
    snap = manager.save(step=1, extra={"state": {"models": {"m": weights}, "other": torch.ones(2)}})
    manager.flush()
    low = MoonclipManager(storage_root=str(tmp_path / "store"))
    tree = describe_state_dict(low.load_tensors(snap, ["extra/state._metadata"]))["extra/state"]
    return low, snap, weights, tree["models"]["m"]


def _read_safetensors(path):
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    return json.loads(raw[8:8 + size]), raw[8 + size:]


def test_safetensors_holds_the_same_bits(tmp_path):
    low, snap, weights, stubs = _store(tmp_path)
    path = tmp_path / "model.safetensors"
    write_tensors(low, snap, stubs, str(path), metadata={"format": "pt"})
    header, data = _read_safetensors(path)
    assert header.pop("__metadata__") == {"format": "pt"}
    assert set(header) == set(weights)
    end = 0
    for name, entry in header.items():
        start, stop = entry["data_offsets"]
        assert start == end, "no hole and no overlap"
        end = stop
        tensor = weights[name]
        assert entry["shape"] == list(tensor.shape)
        assert data[start:stop] == _tensor_to_bytes(tensor), name
    assert end == len(data)


def test_the_library_reads_it(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    low, snap, weights, stubs = _store(tmp_path)
    write_tensors(low, snap, stubs, str(tmp_path / "m.safetensors"))
    back = safetensors.load_file(str(tmp_path / "m.safetensors"))
    assert set(back) == set(weights)
    for name, tensor in weights.items():
        assert back[name].dtype == tensor.dtype and torch.equal(back[name], tensor), name


def test_pt_holds_the_same_bits(tmp_path):
    low, snap, weights, stubs = _store(tmp_path)
    write_tensors(low, snap, stubs, str(tmp_path / "model.pt"), format="pt")
    back = torch.load(tmp_path / "model.pt", weights_only=True)
    assert set(back) == set(weights)
    for name, tensor in weights.items():
        assert back[name].dtype == tensor.dtype and torch.equal(back[name], tensor), name


def test_nothing_is_left_when_it_cannot_be_written(tmp_path):
    low, snap, _, stubs = _store(tmp_path, odd=torch.zeros(2, dtype=torch.complex128))
    path = tmp_path / "model.safetensors"
    with pytest.raises(ValueError, match="complex128"):
        write_tensors(low, snap, stubs, str(path))
    with pytest.raises(ValueError, match="gguf"):
        write_tensors(low, snap, stubs, str(path), format="gguf")
    assert not list(tmp_path.glob("model*"))


def test_compact_leaves_the_newest(tmp_path):
    manager = CheckpointManager(storage_root=str(tmp_path), async_save=False)
    for step in range(1, 6):
        manager.save(step=step, extra={"x": torch.full((64,), float(step))})
    low = MoonclipManager(storage_root=str(tmp_path))
    dropped = low.compact()
    kept = [snapshot["step"] for snapshot in low.list_snapshots()]
    assert kept[-1] == 5 and sorted(dropped + kept) == [1, 2, 3, 4, 5]
