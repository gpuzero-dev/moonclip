"""The restricted unpickler (GPU-538), as two properties over random inputs.

Restoring reads the non-tensor part of a checkpoint with
``moonclip.pytorch._loads``, which builds plain data and refuses any other
global. Two things must hold whatever a store holds:

- whatever plain data a training run puts there - nested containers of
  numbers, strings, bytes, torch's ``Size``, ``device`` and dtypes, NumPy
  arrays - comes back equal, at protocol 3 and up. Moonclip writes the
  default protocol (4, or 5 from Python 3.14). Protocol 2 spells ``set``,
  ``frozenset`` and ``complex`` as ``__builtin__.<name>``, which the
  whitelist refuses; nothing writes it, and ``INVARIANTS.md`` records it;
- a pickle that names any other global, dotted names and lookalikes of the
  allowed ones included, is refused with ``UnsafeCheckpoint`` and the global
  is never called.

Seeded loops rather than hypothesis, which this package does not depend on:
``MOONCLIP_PROPERTY_ROUNDS`` raises the count, and a failure prints its seed.
"""

import math
import os
import pickle
import random
import sys
import types
from collections import OrderedDict

import pytest

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")

from moonclip.pytorch import UnsafeCheckpoint, _loads  # noqa: E402

ROUNDS = int(os.environ.get("MOONCLIP_PROPERTY_ROUNDS", "300"))
DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.int64, torch.bool, torch.uint8]


def plain(rng: random.Random, depth: int = 0):
    """A random value of the kind a state dict's structure holds."""
    leaves = [
        lambda: rng.randint(-(2**70), 2**70),
        lambda: rng.choice([0.0, -0.0, 1.5, float("inf"), -float("inf"), rng.uniform(-1e9, 1e9)]),
        lambda: "".join(rng.choice("abcxyz._/ é") for _ in range(rng.randint(0, 8))),
        lambda: bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 8))),
        lambda: rng.choice([None, True, False]),
        lambda: complex(rng.uniform(-5, 5), rng.uniform(-5, 5)),
        lambda: torch.Size([rng.randint(0, 9) for _ in range(rng.randint(0, 4))]),
        lambda: rng.choice(DTYPES),
        lambda: torch.device(rng.choice(["cpu", "cuda:0", "meta"])),
        lambda: numpy.arange(rng.randint(0, 6), dtype=rng.choice(["uint32", "int64", "float64"])),
    ]
    if depth >= 3 or rng.random() < 0.4:
        return rng.choice(leaves)()
    kind = rng.choice(["list", "tuple", "dict", "odict", "set", "frozenset"])
    n = rng.randint(0, 4)
    if kind in ("set", "frozenset"):
        items = {rng.randint(-50, 50) for _ in range(n)} | {str(rng.random()) for _ in range(n)}
        return set(items) if kind == "set" else frozenset(items)
    children = [plain(rng, depth + 1) for _ in range(n)]
    if kind == "list":
        return children
    if kind == "tuple":
        return tuple(children)
    pairs = [(f"k{i}", c) for i, c in enumerate(children)]
    return dict(pairs) if kind == "dict" else OrderedDict(pairs)


def same(a, b) -> bool:
    if isinstance(a, numpy.ndarray):
        return isinstance(b, numpy.ndarray) and a.dtype == b.dtype and numpy.array_equal(a, b)
    if isinstance(a, float):
        return isinstance(b, float) and (a == b or (math.isnan(a) and math.isnan(b))) and math.copysign(1, a) == math.copysign(1, b)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return type(a) is type(b) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def test_plain_data_comes_back_equal():
    for seed in range(ROUNDS):
        rng = random.Random(seed)
        value = plain(rng)
        for protocol in range(3, pickle.HIGHEST_PROTOCOL + 1):
            back = _loads(pickle.dumps(value, protocol=protocol), "test")
            assert same(value, back), f"seed {seed}, protocol {protocol}: {value!r} came back {back!r}"


#: A module of our own, so that "never called" can be checked: each of its
#: functions records the call.
CALLED = []
canary = types.ModuleType("moonclip_canary")
for _name in ("system", "Popen", "load", "eval", "Size", "device", "float32", "OrderedDict", "_reconstruct", "Float32DType"):
    setattr(canary, _name, lambda *a, _n=_name, **k: CALLED.append(_n))
sys.modules["moonclip_canary"] = canary

#: Globals an attacker would reach for, and lookalikes of the allowed ones:
#: an allowed name in another module, an allowed module with a dotted name,
#: a dtype path with something after the dtype.
HOSTILE = [
    ("os", "system"), ("posix", "system"), ("nt", "system"), ("subprocess", "Popen"),
    ("builtins", "eval"), ("builtins", "exec"), ("builtins", "getattr"), ("builtins", "__import__"),
    ("builtins", "open"), ("torch", "load"), ("torch.serialization", "load"), ("numpy", "load"),
    ("numpy", "frombuffer"), ("torch", "Tensor"), ("torch._utils", "_rebuild_tensor_v2"),
    ("torch", "float32.__class__"), ("torch", "Size.__new__"), ("numpy.dtypes", "Float32DType.__init__"),
    ("numpy.dtypes", "os.system#DType"), ("collections", "OrderedDict.fromkeys"),
    ("moonclip_canary", "system"), ("moonclip_canary", "Size"), ("moonclip_canary", "float32"),
    ("moonclip_canary", "OrderedDict"), ("moonclip_canary", "_reconstruct"), ("moonclip_canary", "Float32DType"),
]


def calling(module: str, name: str, protocol: int) -> bytes:
    """A pickle that calls ``module.name()``, as protocol 2 or 4 spells it."""
    if protocol < 4:
        return b"\x80\x02c" + module.encode() + b"\n" + name.encode() + b"\n)R."
    def unicode(s: str) -> bytes:
        raw = s.encode()
        return b"\x8c" + bytes([len(raw)]) + raw
    return b"\x80\x04" + unicode(module) + unicode(name) + b"\x93)R."


def test_any_other_global_is_refused_and_never_called():
    rng = random.Random(0)
    names = HOSTILE + [
        ("moonclip_canary", rng.choice(["system", "Size", "load"]) + rng.choice(["", ".x", "DType"])) for _ in range(ROUNDS // 10)
    ]
    for module, name in names:
        for protocol in (2, 4):
            CALLED.clear()
            with pytest.raises(UnsafeCheckpoint):
                _loads(calling(module, name, protocol), "test")
            assert not CALLED, f"{module}.{name} was called at protocol {protocol}"
