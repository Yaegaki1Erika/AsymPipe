"""Source-Partitioned Attention Caching (SPA).

SPA sits underneath the two-zone attention layer.  On non-first generation
steps the K/V tensors of the joint attention are split along the sequence
dimension into semantic source segments

    [ text | cond_edit | cond_nonedit | special | gen_edit | gen_nonedit ]

For each source we decide independently whether to recompute the partial
attention output ``(O_b, LSE_b)`` or to reuse a cached partial from a
previous step, controlled by per-source refresh intervals.  The selected
partials are merged via the log-sum-exp identity. Reusing a previous step's partial
output approximates the current attention.

The three-source path can fold the cached static partial directly into
generation attention. Sources with independent refresh schedules retain
their outputs and LSE statistics for subsequent reuse.

``apply_spa_attention(model, cache, cfg)`` patches
``torch.nn.functional.scaled_dot_product_attention`` at module level; the
dispatcher reads the runtime context from the cache attached to each
attention module.  Calls that do not originate from the patched attention
modules fall back to the original implementation.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, Any, List

from asympipe.core.spa_kernels import try_attention, try_merge


THREE_SOURCE_NAMES = (
    'text_ext',
    'cond_all',
    'gen_all',
)
THREE_STATIC_SOURCES = ('text_ext', 'cond_all')
THREE_DYNAMIC_SOURCES = ('gen_all',)

SOURCE_NAMES = (
    'text_ext',
    'cond_edit',
    'cond_nonedit',
    'gen_edit',
    'gen_nonedit',
)
STATIC_SOURCES = ('text_ext', 'cond_edit', 'cond_nonedit')
DYNAMIC_SOURCES = ('gen_edit', 'gen_nonedit')


@dataclass
class SPAConfig:
    enabled: bool = True
    text_interval: int = 50
    cond_edit_interval: int = 20
    cond_nonedit_interval: int = 20
    special_interval: int = 50
    gen_edit_interval: int = 1
    gen_nonedit_interval: int = 1
    q_chunk: int = 1024
    min_q_tokens: int = 128
    min_saved_kv_tokens: int = 512
    store_dtype: Optional[torch.dtype] = None
    kernel: str = "auto"
    compact_kv: bool = True

    def interval_of(self, name: str) -> int:
        """Effective interval for a logical SPA source."""
        if name == 'text_ext':
            return int(min(self.text_interval, self.special_interval))
        if name == 'cond_all':
            return int(self.cond_edit_interval)
        if name == 'gen_all':
            return int(self.gen_edit_interval)
        return int(getattr(self, f'{name}_interval'))

    def can_use_three_source(self) -> bool:
        """The 3-source path is exact when paired edit/nonedit intervals
        are identical.
        """
        return (int(self.cond_edit_interval) == int(self.cond_nonedit_interval)
                and int(self.gen_edit_interval) == int(self.gen_nonedit_interval))

    def all_intervals_one(self) -> bool:
        return all(int(self.interval_of(n)) <= 1 for n in THREE_SOURCE_NAMES)


_LSE_BACKEND_CACHE = {}


def _pick_lse_backend(q: torch.Tensor) -> str:
    key = (q.device.index if q.device.type == "cuda" else -1, q.dtype)
    hit = _LSE_BACKEND_CACHE.get(key)
    if hit is not None:
        return hit
    backend = "manual"
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        try:
            _ = torch.ops.aten._scaled_dot_product_flash_attention
            backend = "flash"
        except (AttributeError, RuntimeError):
            pass
    if backend == "manual":
        try:
            _ = torch.ops.aten._scaled_dot_product_efficient_attention
            backend = "efficient"
        except (AttributeError, RuntimeError):
            pass
    _LSE_BACKEND_CACHE[key] = backend
    return backend


def _attn_with_lse(q: torch.Tensor,
                   k: torch.Tensor,
                   v: torch.Tensor,
                   scale: float,
                   q_chunk: int = 1024,
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused attention returning (out, lse). Same kernel SDPA uses.

    q, k, v: [B, H, N, D]
    Returns
        out: [B, H, Nq, D] in q dtype
        lse: [B, H, Nq]    fp32  (natural log)
    """
    backend = _pick_lse_backend(q)
    key = (q.device.index if q.device.type == "cuda" else -1, q.dtype)

    if backend == "flash":
        try:
            ret = torch.ops.aten._scaled_dot_product_flash_attention(
                q, k, v, 0.0, False, False, scale=scale)
            return ret[0], ret[1].to(torch.float32)
        except Exception:
            _LSE_BACKEND_CACHE[key] = "efficient"
            backend = "efficient"

    if backend == "efficient":
        try:
            ret = torch.ops.aten._scaled_dot_product_efficient_attention(
                q, k, v, None, True, 0.0, False, scale=scale)
            return ret[0], ret[1].to(torch.float32)
        except Exception:
            _LSE_BACKEND_CACHE[key] = "manual"

    return _attn_with_lse_manual(q, k, v, scale, q_chunk=q_chunk)


def _attn_with_lse_manual(q, k, v, scale, q_chunk=1024):
    """CPU / unsupported-dtype fallback."""
    B, H, Nq, D = q.shape
    dev = q.device
    out = torch.empty(B, H, Nq, D, device=dev, dtype=v.dtype)
    lse = torch.empty(B, H, Nq, device=dev, dtype=torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    kt = k_f.transpose(-2, -1)
    for i in range(0, Nq, q_chunk):
        j = min(i + q_chunk, Nq)
        q_c = q[:, :, i:j, :].to(torch.float32)
        scores = torch.matmul(q_c, kt) * scale
        m = scores.max(dim=-1, keepdim=True).values
        exp_s = torch.exp(scores - m)
        s = exp_s.sum(dim=-1, keepdim=True)
        lse_c = (torch.log(s) + m).squeeze(-1)
        attn = exp_s / s
        out_c = torch.matmul(attn, v_f)
        out[:, :, i:j, :] = out_c.to(v.dtype)
        lse[:, :, i:j] = lse_c
        del scores, exp_s, s, attn, out_c
    return out, lse


_attn_with_lse_chunked = _attn_with_lse


def _merge_lse(outs: List[torch.Tensor], lses: List[torch.Tensor]) -> torch.Tensor:
    """Incremental LSE-weighted merge of K partial attention outputs.

    Args:
        outs: list of length K, each ``[B, H, Nq, D]`` in ``v``'s dtype.
        lses: list of length K, each ``[B, H, Nq]`` in float32.

    Returns:
        Merged tensor ``[B, H, Nq, D]`` in ``outs[0]``'s dtype.
    """
    base_dtype = outs[0].dtype
    if len(outs) == 1:
        return outs[0]

    L_run = lses[0]
    O_run = outs[0].to(torch.float32)
    for i in range(1, len(outs)):
        L_i = lses[i]
        L_new = torch.logaddexp(L_run, L_i)
        w0 = torch.exp(L_run - L_new).unsqueeze(-1)
        w1 = torch.exp(L_i   - L_new).unsqueeze(-1)
        O_run = w0 * O_run + w1 * outs[i].to(torch.float32)
        L_run = L_new
    return O_run.to(base_dtype), L_run


def _merge_lse_out_only(outs: List[torch.Tensor],
                        lses: List[torch.Tensor]) -> torch.Tensor:
    """Same as _merge_lse but returns only the merged O (drops LSE_total)."""
    if len(outs) == 1:
        return outs[0]
    o, _ = _merge_lse(outs, lses)
    return o


def _merge_two_partials(o_a: torch.Tensor, lse_a: torch.Tensor,
                        o_b: torch.Tensor, lse_b: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge two (O, LSE) pairs into one. Returns (O_merged, LSE_merged).
    Used to build up the cached (O_static, LSE_static) from its components.
    """
    L_new = torch.logaddexp(lse_a, lse_b)
    w0 = torch.exp(lse_a - L_new).unsqueeze(-1)
    w1 = torch.exp(lse_b - L_new).unsqueeze(-1)
    base_dtype = o_a.dtype
    O_new = (w0 * o_a.to(torch.float32) + w1 * o_b.to(torch.float32)).to(base_dtype)
    return O_new, L_new


def _should_recompute(entry, step_idx: int, interval: int) -> bool:
    if entry['data'] is None:
        return True
    if interval <= 1:
        return True
    return (step_idx - entry['last_step']) >= interval


_ORIG_SDPA = None


class _SPARecoverable(Exception):
    """Signal that SPA can't safely run on this SDPA call (layout mismatch,
    missing detection data, etc.) and the dispatcher should fall through to
    plain SDPA. Any OTHER exception (shape bug, kernel error) propagates —
    silently swallowing those produces wrong images with no crash (e.g. the
    dreaded 'stack expects each tensor to be equal size' mask-desync bug).
    """
    pass


def _spa_dispatch(query, key, value,
                   attn_mask=None, dropout_p=0.0,
                   is_causal=False, scale=None, **extra_kwargs):
    """Drop-in replacement for torch.nn.functional.scaled_dot_product_attention.

    Accepts **extra_kwargs to stay compatible across PyTorch versions that
    add new keyword arguments (e.g. enable_gqa in torch >= 2.5).

    Routes to SPA 6-source path when all preconditions are met, otherwise
    falls through to the original SDPA so every other SDPA user in the repo
    (ERBSA verify, shadow analysis, etc.) stays untouched.
    """
    global _ORIG_SDPA
    ctx = _SPA_CTX

    if (ctx.cache is not None
            and ctx.attn is not None
            and ctx.cfg is not None
            and ctx.cfg.enabled
            and ctx.is_gen_non_first
            and ctx.cache._detection_done
            and ctx.cache._detect_lat_hw is not None
            and is_causal is False
            and dropout_p == 0.0):
        if ctx.cache.get_step_type(int(ctx.cache.current_step)) != "full":
            try:
                if extra_kwargs:
                    raise _SPARecoverable("SDPA options require the native implementation")
                return _spa_queries(query, key, value, attn_mask, scale, ctx)
            except _SPARecoverable:
                ctx.cache.fallbacks += 1

    return _ORIG_SDPA(query, key, value,
                      attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, scale=scale, **extra_kwargs)


class _SPAContext:
    __slots__ = ('cache', 'attn', 'cfg', 'layer_idx', 'is_gen_non_first',
                 'patch_key')

    def __init__(self):
        self.cache = None
        self.attn = None
        self.cfg = None
        self.layer_idx = -1
        self.is_gen_non_first = False
        self.patch_key = 0

    def clear(self):
        self.cache = None
        self.attn = None
        self.cfg = None
        self.layer_idx = -1
        self.is_gen_non_first = False
        self.patch_key = 0


_SPA_CTX = _SPAContext()


def try_compact_kv(attn, q, k, v, mask):
    """Use the original grouped KV heads on eligible edit-only steps."""
    ctx = _SPA_CTX
    if (ctx.attn is not attn or ctx.cfg is None or not ctx.cfg.compact_kv
            or not ctx.is_gen_non_first or _ORIG_SDPA is None
            or not ctx.cfg.can_use_three_source()
            or ctx.cache._detect_lat_hw is None
            or ctx.cache.get_step_type(ctx.cache.current_step) == "full"
            or ctx.patch_key in ctx.cache.query_splits
            or ctx.cache._n_special_tokens != 1
            or k.shape != v.shape or not k.shape[1] or q.shape[1] % k.shape[1]
            or (mask is not None and (mask.ndim != 4 or mask.shape[1] != 1))):
        return None
    try:
        return _spa_queries(q, k, v, mask, None, ctx, compact_kv=True)
    except _SPARecoverable:
        # The ordinary dispatcher handles restricted masks and counts fallbacks.
        return None


def _spa_queries(q, k, v, mask, scale, ctx, compact_kv=False):
    """Restrict unmasked source caching to eligible generated-image queries."""
    cache = ctx.cache
    n_special = cache._n_special_tokens
    n_query = q.shape[-2]
    split = cache.query_splits.get(ctx.patch_key)
    if split is not None:
        edit, dense = split
        if edit.numel() + dense.numel() != n_query:
            raise _SPARecoverable("Query layout differs from the detected patch")
        n_edit = edit.numel()
    else:
        # RDR already selected [special, edit] at the block input.
        n_edit = n_query - n_special
    h, w = cache._detect_lat_hw
    if (n_edit <= 0 or n_edit < ctx.cfg.min_q_tokens
            or k.shape[-2] - h * w < ctx.cfg.min_saved_kv_tokens
            or (ctx.cfg.can_use_three_source() and ctx.cfg.all_intervals_one())):
        raise _SPARecoverable("No useful source reuse")

    dense_mask = None
    if mask is not None:
        if mask.dtype != torch.bool or mask.ndim < 2 or mask.shape[-2] != n_query:
            raise _SPARecoverable("Additive or broadcast attention mask")
        # A causal timestep row is typical. Check the image rows once per
        # patch mask, shared across layers. An externally modified mask must
        # be checked again. Inference tensors have no version counter.
        prev = cache.mask_checks.get(ctx.patch_key)
        version = None if mask.is_inference() else mask._version
        if prev is not None and prev[0] is mask and version is not None and prev[1] == version:
            unrestricted = prev[2]
        else:
            unrestricted = bool(mask[..., n_special:, :].all())
            cache.mask_checks[ctx.patch_key] = (mask, version, unrestricted)
        if not unrestricted:
            raise _SPARecoverable("Restricted image queries require masked SDPA")
        dense_mask = (mask[..., :n_special, :] if split is None
                      else mask.index_select(-2, dense))

    if split is None:
        edit_q, dense_q = q[..., n_special:, :], q[..., :n_special, :]
    else:
        edit_q, dense_q = q.index_select(-2, edit), q.index_select(-2, dense)
    if compact_kv:
        # Queries in one group share the same KV. Each row has an independent
        # softmax. The single special row's mask broadcasts across its group.
        b, heads, _, d = q.shape
        kv_heads = k.shape[1]
        edit_q = edit_q.reshape(b, kv_heads, -1, d)
        dense_q = dense_q.reshape(b, kv_heads, -1, d)
    edit_out = _spa_compute(edit_q, k, v, None, scale, ctx)
    cache.calls += 1
    if not dense_q.shape[-2]:
        return edit_out
    dense_out = _ORIG_SDPA(dense_q, k, v, attn_mask=dense_mask, scale=scale)
    if compact_kv:
        dense_out = dense_out.reshape(b, heads, 1, d)
        edit_out = edit_out.reshape(b, heads, n_edit, d)
    if split is None:
        return torch.cat([dense_out, edit_out], dim=-2)
    out = torch.empty_like(q)
    out.index_copy_(-2, dense, dense_out)
    out.index_copy_(-2, edit, edit_out)
    return out


def _spa_compute_three(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        attn_mask, scale: Optional[float], ctx: _SPAContext
                        ) -> torch.Tensor:
    cache = ctx.cache
    cfg = ctx.cfg
    attn = ctx.attn
    layer_idx = ctx.layer_idx

    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])

    if cfg.all_intervals_one() and _ORIG_SDPA is not None:
        return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=0.0,
                          is_causal=False, scale=scale)

    _, _, Nq, _ = q.shape
    full_kv_len = k.shape[2]
    H_lat, W_lat = cache._detect_lat_hw
    n_img = H_lat * W_lat
    n_special = int(getattr(cache, '_n_special_tokens', 1) or 1)
    text_len = full_kv_len - 2 * n_img - n_special
    if text_len < 0:
        raise _SPARecoverable(
            f"KV layout mismatch: full_kv_len={full_kv_len} n_img={n_img} "
            f"n_special={n_special} → text_len={text_len}")

    cond_start = text_len
    special_start = cond_start + n_img
    gen_start = special_start + n_special

    saved_kv_tokens = text_len + n_img + n_special
    if (_ORIG_SDPA is not None
            and (Nq < int(cfg.min_q_tokens)
                 or saved_kv_tokens < int(cfg.min_saved_kv_tokens))):
        return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=0.0,
                          is_causal=False, scale=scale)

    streams = getattr(attn, '_spa_cache', None)
    if streams is None:
        streams = {}
        attn._spa_cache = streams
    # A folded query and a regular query can have the same row count.
    pkey = ('three', ctx.patch_key, int(Nq), q.shape[1])
    stream = streams.get(pkey)
    if stream is None:
        stream = {
            'entries': {name: {'data': None, 'last_step': -(10 ** 9)}
                        for name in THREE_SOURCE_NAMES},
            'static_merged': None,
            'static_step': -(10 ** 9),
        }
        streams[pkey] = stream
    entries = stream['entries']

    step_idx = int(getattr(cache, 'current_step', 0))
    store_dtype = cfg.store_dtype or v.dtype
    dbg_compute, dbg_reuse = [], []

    def _kv_static_all():
        parts_k, parts_v = [], []
        if text_len > 0:
            parts_k.append(k[:, :, :text_len, :])
            parts_v.append(v[:, :, :text_len, :])
        parts_k.append(k[:, :, special_start:special_start + n_special, :])
        parts_v.append(v[:, :, special_start:special_start + n_special, :])
        parts_k.append(k[:, :, cond_start:cond_start + n_img, :])
        parts_v.append(v[:, :, cond_start:cond_start + n_img, :])
        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)

    def _kv_gen_all():
        return (k[:, :, gen_start:gen_start + n_img, :],
                v[:, :, gen_start:gen_start + n_img, :])

    text_interval = cfg.interval_of('text_ext')
    cond_interval = cfg.interval_of('cond_all')
    static_interval = max(1, min(int(text_interval), int(cond_interval)))
    static_expired = []
    if stream['static_merged'] is None:
        static_expired = ['text_ext', 'cond_all']
    elif static_interval <= 1 or (step_idx - int(stream['static_step'])) >= static_interval:
        static_expired = ['text_ext', 'cond_all']
    static_cached_valid = (stream['static_merged'] is not None
                           and len(static_expired) == 0)

    if static_cached_valid:
        cache.static_hits += 1
    if not static_cached_valid:
        # For unmasked queries the static sources occupy one KV prefix.
        # Read it in place without concatenating text, special and condition KV.
        partial = None
        if attn_mask is None and cfg.kernel in ("triton", "auto"):
            partial = try_attention(q, k[:, :, :gen_start], v[:, :, :gen_start],
                                    None, None, scale, cfg.kernel)
        if partial is None:
            k_static, v_static = _kv_static_all()
            partial = _attn_with_lse(q, k_static, v_static, scale, q_chunk=cfg.q_chunk)
        O_static, LSE_static = partial
        stream['static_merged'] = (O_static.detach().to(store_dtype),
                                   LSE_static.detach().to(torch.float32))
        stream['static_step'] = step_idx
        for name in THREE_STATIC_SOURCES:
            entries[name]['last_step'] = step_idx
        dbg_compute.append('static_all')
    else:
        dbg_reuse.append('static_all')

    O_static, LSE_static = stream['static_merged']
    if O_static.device != q.device:
        O_static = O_static.to(q.device)
        LSE_static = LSE_static.to(q.device)
        stream['static_merged'] = (O_static, LSE_static)

    gen_entry = entries['gen_all']
    gen_interval = int(cfg.interval_of('gen_all'))
    if gen_entry['data'] is None or gen_interval <= 1 \
            or (step_idx - gen_entry['last_step']) >= gen_interval:
        k_gen, v_gen = _kv_gen_all()
        if gen_interval <= 1 and attn_mask is None and store_dtype == v.dtype:
            fused = try_attention(q, k_gen, v_gen, O_static, LSE_static,
                                  scale, cfg.kernel)
            if fused is not None:
                return fused
        O_gen, LSE_gen = _attn_with_lse(q, k_gen, v_gen, scale, q_chunk=cfg.q_chunk)
        if gen_interval > 1:
            gen_entry['data'] = (O_gen.detach().to(store_dtype),
                                 LSE_gen.detach().to(torch.float32))
            gen_entry['last_step'] = step_idx
            O_gen, LSE_gen = gen_entry['data']
        dbg_compute.append('gen_all')
    else:
        O_gen, LSE_gen = gen_entry['data']
        dbg_reuse.append('gen_all')

    if O_gen.device != q.device:
        O_gen = O_gen.to(q.device)
        LSE_gen = LSE_gen.to(q.device)
        if gen_interval > 1:
            gen_entry['data'] = (O_gen, LSE_gen)

    partials = (O_static, LSE_static, O_gen, LSE_gen)
    merged = try_merge(*partials, cfg.kernel)
    if merged is None:
        merged = _merge_two_partials(*partials)
    out, _ = merged

    if layer_idx == 0:
        flag_name = f'_spa_step_{step_idx}_logged'
        if not getattr(cache, flag_name, False):
            static_hit = "reuse" if static_cached_valid else f"rebuild({static_expired})"
            setattr(cache, flag_name, True)
    return out


def _spa_compute(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  attn_mask, scale: Optional[float], ctx: _SPAContext
                  ) -> torch.Tensor:
    """Source-partitioned attention.

    Args:
        q: ``[B, H, Nq, D]``.
        k, v: ``[B, H, Nk_full, D]`` post-GQA-repeat full KV.

    Returns:
        Output in ``q``'s dtype, shape ``[B, H, Nq, D]``.

    The static K sources (``text_ext``, ``cond_edit``, ``cond_nonedit``)
    are merged into a single cached ``(O_static, LSE_static)`` pair; when
    none of them expired the cached pair is reused and only the dynamic
    sources (``gen_edit``, ``gen_nonedit``) are recomputed and merged in
    via an LSE-weighted update.
    """
    cache = ctx.cache
    cfg = ctx.cfg
    attn = ctx.attn
    layer_idx = ctx.layer_idx

    if cfg.can_use_three_source():
        return _spa_compute_three(q, k, v, attn_mask, scale, ctx)

    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])

    B, H, Nq, D = q.shape
    full_kv_len = k.shape[2]

    H_lat, W_lat = cache._detect_lat_hw
    n_img = H_lat * W_lat
    n_special = int(getattr(cache, '_n_special_tokens', 1) or 1)
    text_len = full_kv_len - 2 * n_img - n_special
    if text_len < 0:
        raise _SPARecoverable(
            f"KV layout mismatch: full_kv_len={full_kv_len} n_img={n_img} "
            f"n_special={n_special} → text_len={text_len}")

    cond_start = text_len
    special_start = cond_start + n_img
    gen_start = special_start + n_special

    saved_kv_tokens = text_len + n_img + n_special
    if (_ORIG_SDPA is not None
            and (Nq < int(cfg.min_q_tokens)
                 or saved_kv_tokens < int(cfg.min_saved_kv_tokens))):
        return _ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=0.0,
                          is_causal=False, scale=scale)

    ci = getattr(cache, '_spa_cached_idx', None)
    if ci is None or ci.get('device', None) != k.device \
            or ci.get('n_img', None) != n_img:
        edit_mask = (cache.hot_mask | cache.warm_mask).to(k.device)
        edit_idx = edit_mask.nonzero(as_tuple=True)[0]
        nedit_idx = (~edit_mask).nonzero(as_tuple=True)[0]
        cache._spa_cached_idx = {
            'edit_idx': edit_idx,
            'nedit_idx': nedit_idx,
            'device': k.device,
            'n_img': n_img,
        }
        ci = cache._spa_cached_idx
    edit_idx = ci['edit_idx']
    nedit_idx = ci['nedit_idx']

    def _slice_range(start, end):
        if end <= start:
            return None
        return (k[:, :, start:end, :], v[:, :, start:end, :])

    def _slice_gather(start, idx):
        if idx.numel() == 0:
            return None
        return (k[:, :, start + idx, :], v[:, :, start + idx, :])

    if text_len > 0:
        k_text_ext = torch.cat([k[:, :, :text_len, :],
                                k[:, :, special_start:special_start + n_special, :]], dim=2)
        v_text_ext = torch.cat([v[:, :, :text_len, :],
                                v[:, :, special_start:special_start + n_special, :]], dim=2)
    else:
        k_text_ext = k[:, :, special_start:special_start + n_special, :]
        v_text_ext = v[:, :, special_start:special_start + n_special, :]

    src_kv = {
        'text_ext':     (k_text_ext, v_text_ext),
        'cond_edit':    _slice_gather(cond_start, edit_idx),
        'cond_nonedit': _slice_gather(cond_start, nedit_idx),
        'gen_edit':     _slice_gather(gen_start,  edit_idx),
        'gen_nonedit':  _slice_gather(gen_start,  nedit_idx),
    }

    streams = getattr(attn, '_spa_cache', None)
    if streams is None:
        streams = {}
        attn._spa_cache = streams
    pkey = (ctx.patch_key, int(Nq))
    stream = streams.get(pkey)
    if stream is None:
        stream = {
            'entries': {name: {'data': None, 'last_step': -(10 ** 9)}
                        for name in SOURCE_NAMES},
            'static_merged': None,
            'static_step': -1,
        }
        streams[pkey] = stream
    entries = stream['entries']

    step_idx = int(getattr(cache, 'current_step', 0))
    store_dtype = cfg.store_dtype or v.dtype
    dbg_compute, dbg_reuse = [], []

    def _need_recompute(name):
        interval = cfg.interval_of(name)
        entry = entries[name]
        return (entry['data'] is None
                or interval <= 1
                or (step_idx - entry['last_step']) >= interval)

    static_expired = [n for n in STATIC_SOURCES if _need_recompute(n)]
    static_cached_valid = (stream['static_merged'] is not None
                            and len(static_expired) == 0)

    if static_cached_valid:
        cache.static_hits += 1
    if not static_cached_valid:
        for name in STATIC_SOURCES:
            kv = src_kv[name]
            if kv is None:
                continue
            entry = entries[name]
            needs = name in static_expired or entry['data'] is None
            if needs:
                k_b, v_b = kv
                o_b, lse_b = _attn_with_lse(q, k_b, v_b, scale, q_chunk=cfg.q_chunk)
                entry['data'] = (o_b.detach().to(store_dtype),
                                 lse_b.detach().to(torch.float32))
                entry['last_step'] = step_idx
                dbg_compute.append(name)
            else:
                dbg_reuse.append(name)

        static_outs, static_lses = [], []
        for name in STATIC_SOURCES:
            e = entries[name]
            if e['data'] is None:
                continue
            o_e, l_e = e['data']
            if o_e.device != q.device:
                o_e = o_e.to(q.device)
                l_e = l_e.to(q.device)
                entries[name]['data'] = (o_e, l_e)
            static_outs.append(o_e)
            static_lses.append(l_e)

        if len(static_outs) == 0:
            raise _SPARecoverable("SPA: no static K source available.")
        if len(static_outs) == 1:
            O_static = static_outs[0]
            LSE_static = static_lses[0]
        else:
            O_static, LSE_static = static_outs[0], static_lses[0]
            for i in range(1, len(static_outs)):
                O_static, LSE_static = _merge_two_partials(
                    O_static, LSE_static, static_outs[i], static_lses[i])
        stream['static_merged'] = (O_static.detach().to(store_dtype),
                                   LSE_static.detach().to(torch.float32))
        stream['static_step'] = step_idx
    else:
        dbg_reuse.extend(STATIC_SOURCES)

    O_static, LSE_static = stream['static_merged']
    if O_static.device != q.device:
        O_static = O_static.to(q.device)
        LSE_static = LSE_static.to(q.device)
        stream['static_merged'] = (O_static, LSE_static)

    outs_to_merge: List[torch.Tensor] = [O_static]
    lses_to_merge: List[torch.Tensor] = [LSE_static]
    for name in DYNAMIC_SOURCES:
        kv = src_kv[name]
        if kv is None:
            continue
        entry = entries[name]
        if _need_recompute(name):
            k_b, v_b = kv
            o_b, lse_b = _attn_with_lse(q, k_b, v_b, scale, q_chunk=cfg.q_chunk)
            entry['data'] = (o_b.detach().to(store_dtype),
                             lse_b.detach().to(torch.float32))
            entry['last_step'] = step_idx
            o_use, lse_use = entry['data']
            dbg_compute.append(name)
        else:
            o_use, lse_use = entry['data']
            dbg_reuse.append(name)
        if o_use.device != q.device:
            o_use = o_use.to(q.device)
            lse_use = lse_use.to(q.device)
            entry['data'] = (o_use, lse_use)
        outs_to_merge.append(o_use)
        lses_to_merge.append(lse_use)

    if len(outs_to_merge) == 1:
        out = outs_to_merge[0]
    else:
        out, _ = _merge_lse(outs_to_merge, lses_to_merge)

    if layer_idx == 0:
        flag_name = f'_spa_step_{step_idx}_logged'
        if not getattr(cache, flag_name, False):
            static_hit = "reuse" if static_cached_valid else f"rebuild({static_expired})"
            setattr(cache, flag_name, True)
    return out


def _install_spa_hook_on_attn(attn, layer_idx, cache, cfg: SPAConfig):
    """Wrap self_attn.forward with a thin context manager that tags
    _SPA_CTX for the duration of the forward call. The SDPA dispatcher
    then knows whether it should take over.
    """
    if getattr(attn, '_spa_forward_wrapped', False):
        attn._spa_cfg = cfg
        attn._spa_cache_ref = cache
        attn._spa_cache = {}
        return

    attn._pre_spa_forward = attn.forward
    attn._spa_cfg = cfg
    attn._spa_cache_ref = cache
    attn._spa_layer_idx = layer_idx
    attn._spa_cache = {}

    def wrapped_forward(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        custom_pos_emb=None,
        **kwargs,
    ):
        mode = kwargs.get('mode', None)
        first_step = kwargs.get('first_step', None)
        is_gen_non_first = (mode == "gen_image" and first_step is False)

        _c = attn._spa_cache_ref
        _cfg = attn._spa_cfg
        spa_armed = (is_gen_non_first
                      and _c is not None
                      and _cfg is not None
                      and _cfg.enabled
                      and getattr(_c, '_spa_mode', False)
                      and _c._detection_done)

        prev_cache = _SPA_CTX.cache
        prev_attn = _SPA_CTX.attn
        prev_cfg = _SPA_CTX.cfg
        prev_layer = _SPA_CTX.layer_idx
        prev_gnf = _SPA_CTX.is_gen_non_first
        prev_pkey = _SPA_CTX.patch_key

        if spa_armed:
            _SPA_CTX.cache = _c
            _SPA_CTX.attn = attn
            _SPA_CTX.cfg = _cfg
            _SPA_CTX.layer_idx = attn._spa_layer_idx
            _SPA_CTX.is_gen_non_first = True
            _spa_pidx = getattr(attn, '_spa_patch_idx', None)
            if _spa_pidx is not None:
                _SPA_CTX.patch_key = int(_spa_pidx)
            else:
                _pf_patched = getattr(attn, '_pf_patched_mode', False)
                _pf_pidx = getattr(attn, '_pf_current_patch_idx', None)
                if _pf_patched and _pf_pidx is not None:
                    _SPA_CTX.patch_key = int(_pf_pidx)
                else:
                    _SPA_CTX.patch_key = 0

        try:
            return attn._pre_spa_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                custom_pos_emb=custom_pos_emb,
                **kwargs,
            )
        finally:
            if spa_armed:
                _SPA_CTX.cache = prev_cache
                _SPA_CTX.attn = prev_attn
                _SPA_CTX.cfg = prev_cfg
                _SPA_CTX.layer_idx = prev_layer
                _SPA_CTX.is_gen_non_first = prev_gnf
                _SPA_CTX.patch_key = prev_pkey

    attn.forward = wrapped_forward
    attn._spa_forward_wrapped = True


def _install_sdpa_monkey_patch():
    """Replace torch.nn.functional.scaled_dot_product_attention with the
    SPA dispatcher the first time SPA is enabled. Idempotent.
    """
    global _ORIG_SDPA
    if _ORIG_SDPA is not None:
        return
    _ORIG_SDPA = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _spa_dispatch
    try:
        torch.nn.functional.scaled_dot_product_attention = _spa_dispatch
    except Exception:
        pass


def apply_spa_attention(model, asympipe_cache, cfg: SPAConfig,
                         layer_start: Optional[int] = None,
                         layer_end: Optional[int] = None):
    """Enable SPA on every decoder-layer attention module.

    - Sets `asympipe_cache._spa_mode = True` so our dispatcher recognises
      attention forwards from decorated modules.
    - Installs the SDPA monkey-patch process-wide (idempotent).
    - Wraps every decoder layer's `self_attn.forward` with a context setter.

    In AsymPipe multi-GPU runs, each rank replaces layers outside its
    assigned range with `nn.Identity()` (to save memory + keep only the
    local layers on device). Pass `layer_start` / `layer_end` so SPA only
    touches the real decoder layers this rank owns.

    AsymPipe's layer-level cache (hot / warm q-subset + cold decoder-layer
    output reuse) is UNTOUCHED and keeps working — SPA operates on whatever
    Q the attention module sees (q_edit on cache step, full Q on full step).
    """
    if not cfg.enabled:
        return model

    asympipe_cache._spa_mode = True
    asympipe_cache._spa_cached_idx = None

    _install_sdpa_monkey_patch()

    transformer = model.model
    total = len(transformer.layers)
    if layer_start is None:
        layer_start = 0
    if layer_end is None:
        layer_end = total
    layer_start = max(0, int(layer_start))
    layer_end = min(total, int(layer_end))

    n_installed = 0
    n_skipped_identity = 0
    for layer_idx in range(layer_start, layer_end):
        layer = transformer.layers[layer_idx]
        if not hasattr(layer, 'self_attn'):
            n_skipped_identity += 1
            continue
        _install_spa_hook_on_attn(layer.self_attn, layer_idx,
                                   asympipe_cache, cfg)
        n_installed += 1

    if n_skipped_identity > 0:
        pass
    else:
        pass
    if cfg.can_use_three_source():
        for name in THREE_SOURCE_NAMES:
            interval = cfg.interval_of(name)
            tag = "reuse" if interval > 1 else "recompute every step"
            extra = ""
            if name == 'text_ext':
                extra = (f"  (= min(text={cfg.text_interval}, "
                         f"special={cfg.special_interval}))")
    else:
        for name in SOURCE_NAMES:
            interval = cfg.interval_of(name)
            tag = "static/reuse" if interval > 1 else "dynamic/recompute every step"
            extra = ""
            if name == 'text_ext':
                extra = (f"  (= min(text={cfg.text_interval}, "
                         f"special={cfg.special_interval}); special collapsed "
                         "into text_ext to save a Flash kernel launch)")
    return model
