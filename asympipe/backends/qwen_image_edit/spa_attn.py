"""Source-Partitioned Attention (SPA) for Qwen-Image-Edit.

The joint K/V on every gen attention layer in Qwen-Image-Edit is laid out
along the sequence dim as ``[ txt | img_gen | img_cond ]`` with sizes
``(txt_seq, gen_seq, cond_seq)``.  On every async (patch) step the Q side
carries only the current patch's image tokens.  SPA splits the attention
over the three K-segments, runs attention separately on each segment to
obtain ``(O_b, LSE_b)`` partial outputs, caches them per
``(patch, layer, source)``, and reuses cached partials whose refresh
interval has not elapsed.  The three partials are merged via the LSE
identity.
"""
from __future__ import annotations

import math
import torch
from dataclasses import dataclass
from typing import Optional, Tuple

from asympipe.core.spa_kernels import try_attention, try_merge
from asympipe.core.spa_attn import (
    _attn_with_lse,
    _merge_two_partials,
)


SOURCE_NAMES = ("txt", "img_gen", "img_cond")
STATIC_SOURCES = ("txt", "img_cond")


@dataclass
class QwenSPAConfig:
    enabled: bool = False
    text_interval: int = 10 ** 9
    cond_interval: int = 10 ** 9
    gen_interval: int = 1
    store_dtype: Optional[torch.dtype] = None
    verbose: bool = False
    kernel: str = "auto"

    def interval_of(self, name: str) -> int:
        return {
            "txt": int(self.text_interval),
            "img_cond": int(self.cond_interval),
            "img_gen": int(self.gen_interval),
        }[name]


class QwenSPAContext:
    __slots__ = (
        "cfg",
        "patch_key",
        "step_idx",
        "txt_seq",
        "gen_seq",
        "cond_seq",
        "module_cache",
        "layer_idx",
    )

    def __init__(self):
        self.cfg: Optional[QwenSPAConfig] = None
        self.patch_key: int = 0
        self.step_idx: int = 0
        self.txt_seq: int = 0
        self.gen_seq: int = 0
        self.cond_seq: int = 0
        self.module_cache = None
        self.layer_idx: int = -1

    def reset(self):
        self.cfg = None
        self.patch_key = 0
        self.step_idx = 0
        self.txt_seq = 0
        self.gen_seq = 0
        self.cond_seq = 0
        self.module_cache = None
        self.layer_idx = -1


def _kv_slice_for(name: str, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor,
                  txt_seq: int, gen_seq: int, cond_seq: int
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lazily slice K/V (in [B, H, S, D] layout) for the named source.

    Joint sequence layout:  [ txt | img_gen | img_cond ]
                            txt_seq, gen_seq, cond_seq.
    """
    if name == "txt":
        return k_bhsd[:, :, :txt_seq, :], v_bhsd[:, :, :txt_seq, :]
    if name == "img_gen":
        s = txt_seq
        e = txt_seq + gen_seq
        return k_bhsd[:, :, s:e, :], v_bhsd[:, :, s:e, :]
    if name == "img_cond":
        s = txt_seq + gen_seq
        e = s + cond_seq
        return k_bhsd[:, :, s:e, :], v_bhsd[:, :, s:e, :]
    raise KeyError(name)


def _attention_layout(x: torch.Tensor) -> torch.Tensor:
    # CUDA attention supports sequence-major views with a contiguous head
    # dimension. Copying each source here would duplicate the entire KV.
    if x.is_cuda and x.stride(-1) == 1:
        return x
    return x.contiguous()


def _need_recompute(entry: dict, step_idx: int, interval: int) -> bool:
    if entry["data"] is None:
        return True
    if interval <= 1:
        return True
    return step_idx < entry["last_step"] or (step_idx - entry["last_step"]) >= interval


def spa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    ctx: QwenSPAContext,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """3-source SPA gen-side attention for Qwen.

    Returns:
        out: [B, Nq, H, D] in q.dtype, equivalent to
             dispatch_attention_fn(q, k, v) modulo cached-source staleness.
    """
    cfg = ctx.cfg
    assert cfg is not None and cfg.enabled, "spa_attention called without enabled cfg"

    q_bhsd = _attention_layout(q.transpose(1, 2))
    k_bhsd = k.transpose(1, 2)
    v_bhsd = v.transpose(1, 2)
    B, H, Nq, D = q_bhsd.shape

    if scale is None:
        scale = 1.0 / math.sqrt(D)

    txt_seq = int(ctx.txt_seq)
    gen_seq = int(ctx.gen_seq)
    cond_seq = int(ctx.cond_seq)
    full_kv_len = k_bhsd.shape[2]
    expected = txt_seq + gen_seq + cond_seq
    if full_kv_len != expected:
        raise RuntimeError(
            f"[Qwen-SPA] KV layout mismatch: full_kv_len={full_kv_len} "
            f"!= txt({txt_seq})+gen({gen_seq})+cond({cond_seq})={expected}.")

    streams = ctx.module_cache
    if streams is None:
        ctx.module_cache = {}
        streams = ctx.module_cache
    pkey = (int(ctx.patch_key), int(Nq))
    stream = streams.get(pkey)
    if stream is None:
        stream = {
            "entries": {n: {"data": None, "last_step": -(10 ** 9)}
                        for n in SOURCE_NAMES},
            "static_merged": None,
        }
        streams[pkey] = stream
    entries = stream["entries"]

    step_idx = int(ctx.step_idx)
    store_dtype = cfg.store_dtype or v_bhsd.dtype

    static_expired = [
        n for n in STATIC_SOURCES
        if _need_recompute(entries[n], step_idx, cfg.interval_of(n))
    ]
    static_cached_valid = (stream["static_merged"] is not None
                           and len(static_expired) == 0)

    if not static_cached_valid:
        for name in STATIC_SOURCES:
            entry = entries[name]
            if name in static_expired or entry["data"] is None:
                k_b, v_b = _kv_slice_for(name, k_bhsd, v_bhsd,
                                         txt_seq, gen_seq, cond_seq)
                k_b = _attention_layout(k_b)
                v_b = _attention_layout(v_b)
                partial = None
                if name == "img_cond":
                    partial = try_attention(q_bhsd, k_b, v_b, None, None,
                                            scale, cfg.kernel)
                if partial is None:
                    partial = _attn_with_lse(q_bhsd, k_b, v_b, scale)
                o_b, lse_b = partial
                entry["data"] = (o_b.detach().to(store_dtype),
                                 lse_b.detach().to(torch.float32))
                entry["last_step"] = step_idx

        outs, lses = [], []
        for name in STATIC_SOURCES:
            o_e, l_e = entries[name]["data"]
            if o_e.device != q_bhsd.device:
                o_e = o_e.to(q_bhsd.device)
                l_e = l_e.to(q_bhsd.device)
                entries[name]["data"] = (o_e, l_e)
            outs.append(o_e)
            lses.append(l_e)
        if len(outs) == 1:
            O_static = outs[0]
            LSE_static = lses[0]
        else:
            partials = (outs[0], lses[0], outs[1], lses[1])
            merged = try_merge(*partials, cfg.kernel, write_lse=True)
            if merged is None:
                merged = _merge_two_partials(*partials)
            O_static, LSE_static = merged
        stream["static_merged"] = (O_static.detach().to(store_dtype),
                                   LSE_static.detach().to(torch.float32))

    O_static, LSE_static = stream["static_merged"]
    if O_static.device != q_bhsd.device:
        O_static = O_static.to(q_bhsd.device)
        LSE_static = LSE_static.to(q_bhsd.device)
        stream["static_merged"] = (O_static, LSE_static)

    entry = entries["img_gen"]
    interval = int(cfg.gen_interval)
    if _need_recompute(entry, step_idx, interval):
        k_b, v_b = _kv_slice_for("img_gen", k_bhsd, v_bhsd,
                                 txt_seq, gen_seq, cond_seq)
        k_b = _attention_layout(k_b)
        v_b = _attention_layout(v_b)
        # A fused call produces only the final output. Keep the partial
        # whenever a future step needs to reuse it independently.
        if interval <= 1 and store_dtype == v_b.dtype:
            out = try_attention(q_bhsd, k_b, v_b, O_static, LSE_static,
                                scale, cfg.kernel, seq_first=True)
            if out is not None:
                entry["data"] = None
                entry["last_step"] = step_idx
                return out.transpose(1, 2)
        o_b, lse_b = _attn_with_lse(q_bhsd, k_b, v_b, scale)
        o_use = o_b.detach().to(store_dtype)
        lse_use = lse_b.detach().to(torch.float32)
        entry["data"] = (o_use, lse_use) if interval > 1 else None
        entry["last_step"] = step_idx
    else:
        o_use, lse_use = entry["data"]
        if o_use.device != q_bhsd.device:
            o_use = o_use.to(q_bhsd.device)
            lse_use = lse_use.to(q_bhsd.device)
            entry["data"] = (o_use, lse_use)

    partials = (O_static, LSE_static, o_use, lse_use)
    merged = try_merge(*partials, cfg.kernel, seq_first=True)
    if merged is None:
        merged = _merge_two_partials(*partials)
    return merged[0].transpose(1, 2).contiguous().to(q.dtype)


def ensure_module_cache(attn_module) -> dict:
    """Lazily attach `attn._spa_cache_qwen = {}` and return the dict."""
    cache = getattr(attn_module, "_spa_cache_qwen", None)
    if cache is None:
        cache = {}
        attn_module._spa_cache_qwen = cache
    return cache
