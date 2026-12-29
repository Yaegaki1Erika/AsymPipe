"""Dispatch optional inference kernels. All tensors use logical BHSD layout."""

import math
import warnings
from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _backend(device):
    if torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        from . import _spa_triton
    except (ImportError, OSError):
        return None
    return _spa_triton


@lru_cache(maxsize=None)
def _hopper(device):
    return torch.cuda.get_device_capability(device)[0] == 9


def _eligible(x, tensors):
    if not x.is_cuda or x.ndim != 4 or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    batch, heads, m, d = x.shape
    if d not in (64, 128) or min(x.shape) == 0 or max(batch, heads) > 65535:
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    return all(t.device == x.device for t in tensors)


def _partial(x, lse, ref):
    return (
        x.shape == ref.shape
        and x.dtype == ref.dtype
        and x.stride(-1) == 1
        and lse.dtype == torch.float32
        and lse.shape == ref.shape[:-1]
    )


# Never retry a failed JIT on every layer. Execution errors still propagate.
_disabled = set()


def _launch(backend, mode, fn, x, *args):
    key = (x.device, fn)
    if mode == "auto" and key in _disabled:
        return None
    try:
        return fn(x, *args)
    except backend.COMPILE_ERRORS as exc:
        if mode != "auto":
            raise
        _disabled.add(key)
        warnings.warn(f"Disabling SPA {fn.__name__} on {x.device}: {exc}", RuntimeWarning)
        return None


def try_attention(q, k, v, cached, lse, scale, mode, *, seq_first=False):
    """Fold the static cache into attention, or return (O, LSE) when refreshing it."""
    if mode not in ("auto", "triton") or not q.is_cuda or q.ndim != 4 or k.ndim != 4:
        return None
    if mode == "auto" and (
        k.shape[2] < 1024 or q.shape[0] * q.shape[1] < 16 or not _hopper(q.device)
    ):
        return None
    if cached is None:
        if lse is not None or k.shape[2] < 1024 or not _eligible(q, (q, k, v)):
            return None
    elif lse is None or not _eligible(q, (q, k, v, cached, lse)) or not _partial(cached, lse, q):
        return None
    if (
        k.shape != v.shape
        or k.shape[:2] != q.shape[:2]
        or k.shape[2] == 0
        or k.shape[3] != q.shape[3]
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or not isinstance(scale, (float, int))
        or not 0 < scale < math.inf
    ):
        return None
    backend = _backend(q.device)
    if backend is None:
        return None
    splits = 1
    if mode == "auto":
        batch, heads, m, d = q.shape
        # On H20 a short tile grid can leave most SMs idle. Limit the extra
        # FP32 scratch to short sequences with long KV and few query tiles.
        tiles = batch * heads * ((m + 63) // 64)
        if d == 128 and k.shape[2] >= 3072 and tiles <= 96:
            splits = 2 if 64 < tiles <= 78 else 3
        elif m <= 64:
            return None
    return _launch(
        backend, mode, backend.attention, q, k, v, cached, lse, float(scale), seq_first, splits
    )


def try_merge(a, la, b, lb, mode, *, seq_first=False, write_lse=False):
    """Merge two normalized partials and optionally retain the combined log mass."""
    if mode == "native" or not _eligible(a, (a, la, b, lb)):
        return None
    if not _partial(a, la, a) or not _partial(b, lb, a):
        return None
    backend = _backend(a.device)
    if backend is None:
        return None
    return _launch(backend, mode, backend.merge, a, la, b, lb, seq_first, write_lse)
