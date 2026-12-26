"""Writing part of a snapshot out as a file other tools read (GPU-644).

``save_to_safetensors`` and ``save_to_pt`` write a model that is in memory. A
run that is over has only its store, so this takes the tensors from there: the
caller says which, by the names :func:`moonclip.describe_state_dict` gives
them, because what is a model's weights in a store is not Moonclip's to know.
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any, Dict, Mapping, Optional

FORMATS = ("safetensors", "pt")

#: safetensors' name of each dtype it has, and the bytes of one element.
_SAFETENSORS = {
    "float64": ("F64", 8), "int64": ("I64", 8), "uint64": ("U64", 8), "complex64": ("C64", 8),
    "float32": ("F32", 4), "int32": ("I32", 4), "uint32": ("U32", 4),
    "float16": ("F16", 2), "bfloat16": ("BF16", 2), "int16": ("I16", 2), "uint16": ("U16", 2),
    "int8": ("I8", 1), "uint8": ("U8", 1), "bool": ("BOOL", 1),
    "float8_e4m3fn": ("F8_E4M3", 1), "float8_e5m2": ("F8_E5M2", 1),
}


def write_tensors(
    manager: Any,
    snap_id: str,
    tensors: Mapping[str, Any],
    path: str,
    format: str = "safetensors",
    metadata: Optional[Mapping[str, str]] = None,
) -> None:
    """Write tensors of a snapshot to ``path``, bit for bit as they are stored.

    Args:
        manager: The store's ``MoonclipManager``.
        snap_id: The snapshot to read.
        tensors: ``{name in the file: TensorStub}``.
        path: The file to write. Nothing is there until it is whole.
        format: ``"safetensors"``, or ``"pt"`` for a dict that
            ``torch.load(path, weights_only=True)`` reads.
        metadata: Strings for safetensors' own ``__metadata__``.
    """
    if format not in FORMATS:
        raise ValueError(f"format {format!r} is not one of {', '.join(FORMATS)}")
    part = path + ".part"
    try:
        if format == "safetensors":
            _write_safetensors(manager, snap_id, tensors, part, metadata)
        else:
            _write_pt(manager, snap_id, tensors, part)
        os.replace(part, path)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise


def _write_safetensors(manager, snap_id, tensors, path, metadata) -> None:
    unknown = sorted({stub.dtype for stub in tensors.values()} - set(_SAFETENSORS))
    if unknown:
        raise ValueError(f"safetensors has no dtype for {', '.join(unknown)}")
    # The widest first, as the library writes them, so every tensor starts at
    # a multiple of its element's size.
    order = sorted(tensors, key=lambda name: (-_SAFETENSORS[tensors[name].dtype][1], name))
    header: Dict[str, Any] = {"__metadata__": dict(metadata)} if metadata else {}
    offset = 0
    for name in order:
        stub = tensors[name]
        code, size = _SAFETENSORS[stub.dtype]
        for dim in stub.shape:
            size *= dim
        header[name] = {"dtype": code, "shape": list(stub.shape), "data_offsets": [offset, offset + size]}
        offset += size
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(head)) + head)
        for name in order:
            start, end = header[name]["data_offsets"]
            # One at a time, so the memory taken is the largest tensor's.
            data = manager.load_tensors(snap_id, [tensors[name].name])[tensors[name].name]
            if len(data) != end - start:
                raise ValueError(f"{name}: the store holds {len(data)} bytes, not the {end - start} of its shape")
            out.write(data)


def _write_pt(manager, snap_id, tensors, path) -> None:
    import torch

    from moonclip.pytorch import _tensor_from_raw

    # shortcut: every tensor is in memory at once, as torch.save wants them;
    # write the archive by hand when a model does not fit the machine's RAM.
    state = {}
    for name, stub in tensors.items():
        data = manager.load_tensors(snap_id, [stub.name])[stub.name]
        state[name] = _tensor_from_raw(stub.shape, stub.dtype, data)
    torch.save(state, path)
