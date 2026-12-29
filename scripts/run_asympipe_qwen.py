#!/usr/bin/env python3
"""Multi-GPU runner for Qwen-Image-Edit / Qwen-Image-Edit-Plus."""
from __future__ import annotations

import argparse
import base64
import csv
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image


_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_ASYMPIPE_PKG = _REPO_ROOT / "asympipe"
_BACKENDS = _ASYMPIPE_PKG / "backends"
for _p in (str(_REPO_ROOT), str(_BACKENDS), str(_ASYMPIPE_PKG)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


from asympipe.parallel.timing import finish_inference, start_inference


def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-GPU AsymPipe runner for Qwen-Image-Edit(-Plus).")
    p.add_argument("--variant", default="edit_plus", choices=["edit", "edit_plus"])
    p.add_argument("--model-id", required=True)
    p.add_argument("--image", default="",
                   help="Input image path; comma-separated for multi-image inputs.")
    p.add_argument("--prompt", default="",
                   help="Edit prompt.")
    p.add_argument("--negative-prompt", default=None,
                   help="If unset, classifier-free guidance is disabled.")
    p.add_argument("--save", default="./qwen_asympipe_output.png")
    p.add_argument("--manifest", default=None,
                   help="TSV manifest for batch processing.")
    p.add_argument("--bench-csv", default=None,
                   help="Optional rank-0 timing CSV for --manifest mode.")
    p.add_argument("--continue-existing", action="store_true",
                   help="In --manifest mode, skip rows whose output PNG already exists.")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bf16",
                   choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"])
    p.add_argument("--asympipe-warmup", type=int, default=9)
    p.add_argument("--asympipe-tail-warmup", type=int, default=3)
    p.add_argument("--middle-full-sync", nargs="?", const="auto", default="-1")
    p.add_argument("--asympipe-num-patches", type=int, default=None)
    p.add_argument("--kv-update-mode", default="asympipe",
                   choices=["deferred", "asympipe", "refresh_frozen"])
    p.add_argument("--disable-async", action="store_true")
    p.add_argument("--detect-method", type=str, default="velocity_cos",
                   choices=["velocity_cos"])
    p.add_argument("--detect-step", type=int, default=None,
                   help="Zero-based detection step (default: last warm-up step).")
    p.add_argument("--cos-thresh", type=float, default=0.96)
    p.add_argument("--detect-save", type=str, default=None,
                   help="Output path for the detection mask (grayscale PNG).")
    p.add_argument("--asympipe-cold-interval", type=int, default=3)
    p.add_argument("--row-reorder", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--row-reorder-mode", default="block_lpt",
                   choices=["lpt", "block_lpt"])
    p.add_argument("--row-block-size", type=int, default=4)
    spa = p.add_mutually_exclusive_group()
    spa.add_argument("--use-spa", dest="use_spa", action="store_true", default=True)
    spa.add_argument("--no-spa", dest="use_spa", action="store_false")
    p.add_argument("--spa-text-interval", type=int, default=5)
    p.add_argument("--spa-cond-interval", type=int, default=2)
    p.add_argument("--spa-gen-interval", type=int, default=1)
    p.add_argument("--spa-verbose", action="store_true", default=False)
    p.add_argument("--verbose", type=int, default=1)
    p.add_argument("--no-rdr", action="store_true", help="Refresh all image tokens every step.")
    args = p.parse_args()
    if args.no_rdr:
        args.asympipe_cold_interval = 1
    if args.detect_step is None:
        args.detect_step = max(0, args.asympipe_warmup - 1)
    if args.detect_step < 0 or args.asympipe_cold_interval < 0:
        p.error("Detection step and refresh interval must be nonnegative.")
    if args.asympipe_num_patches is not None and args.asympipe_num_patches < 1:
        p.error("--asympipe-num-patches must be positive")
    return args


def combine_cfg(positive, negative, scale):
    combined = negative + scale * (positive - negative)
    pos_norm = torch.norm(positive, dim=-1, keepdim=True)
    norm = torch.norm(combined, dim=-1, keepdim=True)
    return combined * (pos_norm / norm.masked_fill(norm == 0, 1))


def _resolve_dtype(name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        "fp16": torch.float16,  "float16": torch.float16,
        "fp32": torch.float32,  "float32": torch.float32,
    }[name.lower()]


class QwenKVCache:
    """Per-layer K/V cache for text and image streams.

    All tensors have shape ``[B, S, H, D_head]`` and live on the owning rank's
    GPU.  ``gen_len`` is the number of image tokens that belong to the
    generated latent; tokens in ``[gen_len:]`` belong to conditioning images
    and are not re-projected after warmup.
    """
    def __init__(self, num_layers: int, update_mode: str = "deferred"):
        if update_mode not in {"deferred", "asympipe", "refresh_frozen"}:
            raise ValueError(f"unknown QwenKVCache update_mode={update_mode!r}")
        self.entries: list[dict[str, Any] | None] = [None] * num_layers
        self.gen_len = None
        self.txt_seq_len = None
        self.update_mode = update_mode
        self._kv_refresh_step = True
        self.pending_img_patches: list[list[tuple[slice, Any, Any]]] = [list() for _ in range(num_layers)]
        self.block_output = {}
        # Entries belong to one sample and one CFG branch, just like KV.
        self.spa_by_layer = [{} for _ in range(num_layers)]

        self._joint_k_scratch = None
        self._joint_v_scratch = None

    def get_joint_scratch(self, shape: tuple[int, int, int, int],
                          dtype, device):
        """Return a pair of (joint_k, joint_v) scratch tensors with the given
        shape.  Buffers are reused across calls when the shape + dtype + device
        match; otherwise reallocated.  Not thread-safe (rank-local, serial).
        """
        k = self._joint_k_scratch
        v = self._joint_v_scratch
        needs_realloc = (
            k is None
            or k.shape != shape
            or k.dtype != dtype
            or k.device != device
        )
        if needs_realloc:
            k = torch.empty(shape, dtype=dtype, device=device)
            v = torch.empty(shape, dtype=dtype, device=device)
            self._joint_k_scratch = k
            self._joint_v_scratch = v
        return k, v

    def save(self, layer_idx: int, *, txt_k, txt_v, img_k, img_v):
        self.entries[layer_idx] = {
            "txt_k": txt_k.detach(),
            "txt_v": txt_v.detach(),
            "img_k": img_k.detach(),
            "img_v": img_v.detach(),
        }

    def set_kv_refresh_step(self, is_refresh_step: bool):
        """Tell refresh_frozen whether this async step may update img K/V.

        In refresh_frozen mode, non-refresh/edit-only steps can still splice
        fresh K/V for the *current* patch into the local joint attention, but
        they must not update the global image-KV cache. This keeps the cache
        as a single fixed refresh-anchor snapshot until the next refresh step.
        """
        self._kv_refresh_step = bool(is_refresh_step)

    def record_pending_patch(self, layer_idx: int, patch_slice: slice,
                             img_k_patch, img_v_patch):
        """Record a patch's fresh img K/V according to update_mode."""
        if self.update_mode == "refresh_frozen" and not self._kv_refresh_step:
            return
        if self.update_mode == "asympipe":
            entry = self.entries[layer_idx]
            if entry is None:
                return
            img_k = entry["img_k"].clone()
            img_v = entry["img_v"].clone()
            img_k[:, patch_slice] = img_k_patch.detach()
            img_v[:, patch_slice] = img_v_patch.detach()
            self.entries[layer_idx] = {
                "txt_k": entry["txt_k"],
                "txt_v": entry["txt_v"],
                "img_k": img_k,
                "img_v": img_v,
            }
            return

        self.pending_img_patches[layer_idx].append(
            (patch_slice, img_k_patch.detach(), img_v_patch.detach())
        )

    def commit_pending(self):
        """Flush deferred patch K/V into cache.entries at step end.

        Optimization: patches within a step have non-overlapping patch_slice,
        so we can write in-place into the cache tensor instead of cloning the
        entire img_k/img_v each layer (saves a per-step full cache clone).
        """
        if self.update_mode == "asympipe":
            return
        for layer_idx in range(len(self.entries)):
            pending = self.pending_img_patches[layer_idx]
            if not pending:
                continue
            entry = self.entries[layer_idx]
            if entry is None:
                self.pending_img_patches[layer_idx] = []
                continue
            img_k = entry["img_k"]
            img_v = entry["img_v"]
            for (p_slice, k_p, v_p) in pending:
                img_k[:, p_slice] = k_p
                img_v[:, p_slice] = v_p
            self.pending_img_patches[layer_idx] = []

    def get(self, layer_idx: int):
        return self.entries[layer_idx]

    def invalidate_partials(self):
        self.block_output.clear()
        for stream in self.spa_by_layer:
            stream.clear()

    def permute_generated(self, order):
        n = order.numel()
        for entry in self.entries:
            if entry is None:
                continue
            for name in ("img_k", "img_v"):
                x = entry[name]
                reordered = x[:, :n].index_select(1, order)
                if x.shape[1] > n:
                    reordered = torch.cat((reordered, x[:, n:]), dim=1)
                entry[name] = reordered
        self.invalidate_partials()

    def clear(self):
        self.invalidate_partials()
        for i in range(len(self.entries)):
            self.entries[i] = None
            self.pending_img_patches[i] = []


class AsymPipeQwenAttnProcessor:
    """Stateless processor; references a cache + runtime config via `attn._pf_*` attrs.

    Attributes attached to the parent `Attention` module before the block runs:
      attn._pf_layer_idx       : int — index into the KVCache
      attn._pf_cache           : QwenKVCache — rank-local, shared across all blocks
      attn._pf_patched_mode    : bool — False for warmup, True for patch async
      attn._pf_patch_img_slice : slice — which image rows the patch covers (async only)
      attn._pf_full_img_rope   : (cos, sin) or freq tensor for the FULL image grid
                                  (async only; warmup uses image_rotary_emb passed in)
    """
    _attention_backend = os.environ.get("QWEN_ATTN_BACKEND") or None

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        encoder_hidden_states_mask: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        image_rotary_emb: torch.Tensor = None,
    ):
        from diffusers.models.transformers.transformer_qwenimage import (
            apply_rotary_emb_qwen,
        )
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        if encoder_hidden_states is None:
            raise ValueError("AsymPipeQwenAttnProcessor requires encoder_hidden_states.")

        patched = bool(getattr(attn, "_pf_patched_mode", False))
        layer_idx = int(getattr(attn, "_pf_layer_idx", -1))
        cache: QwenKVCache | None = getattr(attn, "_pf_cache", None)

        if patched:
            stale = cache.get(layer_idx) if cache is not None else None
            if stale is None:
                raise RuntimeError(
                    f"AsymPipeQwenAttnProcessor async at layer {layer_idx} "
                    "but no cached K/V. Did warmup run?")

            img_query = attn.to_q(hidden_states)
            img_key = attn.to_k(hidden_states)
            img_value = attn.to_v(hidden_states)
            img_query = img_query.unflatten(-1, (attn.heads, -1))
            img_key   = img_key.unflatten(-1,   (attn.heads, -1))
            img_value = img_value.unflatten(-1, (attn.heads, -1))
            if attn.norm_q is not None:
                img_query = attn.norm_q(img_query)
            if attn.norm_k is not None:
                img_key = attn.norm_k(img_key)

            if image_rotary_emb is not None:
                img_freqs_q, _txt_freqs = image_rotary_emb
                img_query = apply_rotary_emb_qwen(img_query, img_freqs_q, use_real=False)
                img_key_fresh = apply_rotary_emb_qwen(img_key, img_freqs_q, use_real=False)
            else:
                img_key_fresh = img_key

            txt_key_cached   = stale["txt_k"]
            txt_value_cached = stale["txt_v"]

            _disable_viewcat = bool(int(os.environ.get("QWEN_DISABLE_VIEWCAT", "0")))

            patch_slice = attn._pf_patch_img_slice
            q_abs_idx = getattr(attn, "_pf_patch_img_slice_q", None)
            img_k_cache = stale["img_k"]
            img_v_cache = stale["img_v"]

            if _disable_viewcat:
                full_img_k = img_k_cache.clone()
                full_img_v = img_v_cache.clone()
                if q_abs_idx is None:
                    full_img_k[:, patch_slice] = img_key_fresh
                    full_img_v[:, patch_slice] = img_value
                    cache.record_pending_patch(layer_idx, patch_slice,
                                               img_key_fresh, img_value)
                else:
                    full_img_k[:, q_abs_idx] = img_key_fresh
                    full_img_v[:, q_abs_idx] = img_value
                    cache.record_pending_patch(
                        layer_idx, patch_slice,
                        full_img_k[:, patch_slice], full_img_v[:, patch_slice],
                    )
                joint_key   = torch.cat([txt_key_cached,   full_img_k], dim=1)
                joint_value = torch.cat([txt_value_cached, full_img_v], dim=1)
            else:
                _B = img_k_cache.shape[0]
                _txt_seq = txt_key_cached.shape[1]
                _full_img_seq = img_k_cache.shape[1]
                _H = img_k_cache.shape[2]
                _D = img_k_cache.shape[3]
                _joint_seq = _txt_seq + _full_img_seq
                _scratch_shape = (_B, _joint_seq, _H, _D)
                joint_key, joint_value = cache.get_joint_scratch(
                    _scratch_shape, img_k_cache.dtype, img_k_cache.device,
                )
                _off_img = _txt_seq
                _off_fresh = _off_img + patch_slice.start
                _off_post = _off_img + patch_slice.stop

                joint_key[:, :_off_img].copy_(txt_key_cached)
                joint_value[:, :_off_img].copy_(txt_value_cached)
                if patch_slice.start > 0:
                    joint_key[:, _off_img:_off_fresh].copy_(
                        img_k_cache[:, :patch_slice.start])
                    joint_value[:, _off_img:_off_fresh].copy_(
                        img_v_cache[:, :patch_slice.start])
                if q_abs_idx is None:
                    joint_key[:, _off_fresh:_off_post].copy_(img_key_fresh)
                    joint_value[:, _off_fresh:_off_post].copy_(img_value)
                    cache.record_pending_patch(layer_idx, patch_slice,
                                               img_key_fresh, img_value)
                else:
                    joint_key[:, _off_fresh:_off_post].copy_(
                        img_k_cache[:, patch_slice])
                    joint_value[:, _off_fresh:_off_post].copy_(
                        img_v_cache[:, patch_slice])
                    edit_idx_in_patch = q_abs_idx - patch_slice.start
                    _edit_slots = _off_fresh + edit_idx_in_patch
                    joint_key[:, _edit_slots] = img_key_fresh
                    joint_value[:, _edit_slots] = img_value
                    if cache.update_mode != "refresh_frozen" or cache._kv_refresh_step:
                        k_patch = joint_key[:, _off_fresh:_off_post]
                        v_patch = joint_value[:, _off_fresh:_off_post]
                        # Deferred entries must outlive the reusable scratch.
                        if cache.update_mode != "asympipe":
                            k_patch, v_patch = k_patch.clone(), v_patch.clone()
                        cache.record_pending_patch(layer_idx, patch_slice, k_patch, v_patch)
                if patch_slice.stop < _full_img_seq:
                    joint_key[:, _off_post:].copy_(
                        img_k_cache[:, patch_slice.stop:])
                    joint_value[:, _off_post:].copy_(
                        img_v_cache[:, patch_slice.stop:])

            _spa_ctx = getattr(attn, "_pf_spa_ctx", None)
            if _spa_ctx is not None and _spa_ctx.cfg is not None \
                    and _spa_ctx.cfg.enabled and attention_mask is None:
                from asympipe.backends.qwen_image_edit.spa_attn import spa_attention
                _spa_ctx.module_cache = cache.spa_by_layer[layer_idx]
                _spa_ctx.layer_idx = layer_idx
                _spa_ctx.txt_seq = int(txt_key_cached.shape[1])
                _spa_ctx.cond_seq = int(img_k_cache.shape[1]) - int(_spa_ctx.gen_seq)
                img_hidden = spa_attention(
                    img_query, joint_key, joint_value,
                    ctx=_spa_ctx,
                )
            else:
                img_hidden = dispatch_attention_fn(
                    img_query, joint_key, joint_value,
                    attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
                    backend=self._attention_backend,
                )
            img_hidden = img_hidden.flatten(2, 3).to(img_query.dtype)
            img_out = attn.to_out[0](img_hidden)
            if len(attn.to_out) > 1:
                img_out = attn.to_out[1](img_out)

            dummy_txt_out = torch.zeros(
                encoder_hidden_states.shape, device=img_out.device,
                dtype=img_out.dtype,
            )
            return img_out, dummy_txt_out

        seq_txt = encoder_hidden_states.shape[1]

        img_query = attn.to_q(hidden_states)
        img_key = attn.to_k(hidden_states)
        img_value = attn.to_v(hidden_states)
        txt_query = attn.add_q_proj(encoder_hidden_states)
        txt_key = attn.add_k_proj(encoder_hidden_states)
        txt_value = attn.add_v_proj(encoder_hidden_states)

        img_query = img_query.unflatten(-1, (attn.heads, -1))
        img_key   = img_key.unflatten(-1,   (attn.heads, -1))
        img_value = img_value.unflatten(-1, (attn.heads, -1))
        txt_query = txt_query.unflatten(-1, (attn.heads, -1))
        txt_key   = txt_key.unflatten(-1,   (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        if image_rotary_emb is not None:
            img_freqs_full, txt_freqs = image_rotary_emb
            img_query = apply_rotary_emb_qwen(img_query, img_freqs_full, use_real=False)
            img_key = apply_rotary_emb_qwen(img_key, img_freqs_full, use_real=False)
            txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
            txt_key   = apply_rotary_emb_qwen(txt_key,   txt_freqs, use_real=False)

        if cache is not None and layer_idx >= 0:
            cache.save(
                layer_idx,
                txt_k=txt_key, txt_v=txt_value,
                img_k=img_key, img_v=img_value,
            )
        joint_key   = torch.cat([txt_key,   img_key],   dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)
        joint_query = torch.cat([txt_query, img_query], dim=1)

        joint_hidden_states = dispatch_attention_fn(
            joint_query, joint_key, joint_value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
        )
        joint_hidden_states = joint_hidden_states.flatten(2, 3).to(joint_query.dtype)

        txt_out = joint_hidden_states[:, :seq_txt, :]
        img_out = joint_hidden_states[:, seq_txt:, :]
        img_out = attn.to_out[0](img_out)
        if len(attn.to_out) > 1:
            img_out = attn.to_out[1](img_out)
        txt_out = attn.to_add_out(txt_out)
        return img_out, txt_out


def install_asympipe_processor(transformer, cache: QwenKVCache):
    """Bind the AsymPipe attention processor and per-layer cache reference
    to every owned block, and replace each block's ``forward`` with the
    img-only variant used during async mode (text stream is frozen).
    """
    import types
    for idx, block in enumerate(transformer.transformer_blocks):
        if isinstance(block, torch.nn.Identity):
            continue
        block.attn.processor = AsymPipeQwenAttnProcessor()
        block.attn._pf_layer_idx = idx
        block.attn._pf_cache = cache
        block.attn._pf_patched_mode = False
        block.attn._pf_patch_img_slice = None
        block.attn._pf_spa_ctx = None

        if not hasattr(block, "_pf_orig_forward"):
            block._pf_orig_forward = block.forward
            block.forward = types.MethodType(_pf_block_forward, block)


def bind_spa_context(transformer, spa_ctx):
    """Attach a shared SPA context to every patchable block on this rank.
    Pass `spa_ctx=None` to clear (e.g. when falling back to non-SPA runs).
    """
    for block in transformer.transformer_blocks:
        if isinstance(block, torch.nn.Identity):
            continue
        block.attn._pf_spa_ctx = spa_ctx


def _pf_block_forward(
    self,
    hidden_states,
    encoder_hidden_states,
    encoder_hidden_states_mask,
    temb,
    image_rotary_emb=None,
    joint_attention_kwargs=None,
):
    """Drop-in replacement for QwenImageTransformerBlock.forward.

    In patched_mode=False it is numerically identical to the original (we
    just route through the same operations explicitly so both code paths
    share structure). In patched_mode=True it:
      - skips txt_mod / txt_norm1 / txt_norm2 / txt_mlp entirely
      - leaves `encoder_hidden_states` unchanged across the block
      - calls attention with a sentinel flag so the processor can skip
        projecting txt K/V from the live ehs and read them from cache instead.
    """
    patched = bool(getattr(self.attn, "_pf_patched_mode", False))

    img_mod_params = self.img_mod(temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)

    img_normed = self.img_norm1(hidden_states)
    img_modulated, img_gate1 = self._modulate(img_normed, img_mod1)

    if not patched:
        txt_mod_params = self.txt_mod(temb)
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)
        txt_normed = self.txt_norm1(encoder_hidden_states)
        txt_modulated, txt_gate1 = self._modulate(txt_normed, txt_mod1)
    else:
        txt_modulated = encoder_hidden_states

    joint_attention_kwargs = joint_attention_kwargs or {}
    attn_output = self.attn(
        hidden_states=img_modulated,
        encoder_hidden_states=txt_modulated,
        encoder_hidden_states_mask=encoder_hidden_states_mask,
        image_rotary_emb=image_rotary_emb,
        **joint_attention_kwargs,
    )
    img_attn_output, txt_attn_output = attn_output

    hidden_states = hidden_states + img_gate1 * img_attn_output

    if not patched:
        encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output

    img_normed2 = self.img_norm2(hidden_states)
    img_modulated2, img_gate2 = self._modulate(img_normed2, img_mod2)
    img_mlp_output = self.img_mlp(img_modulated2)
    hidden_states = hidden_states + img_gate2 * img_mlp_output

    if not patched:
        txt_normed2 = self.txt_norm2(encoder_hidden_states)
        txt_modulated2, txt_gate2 = self._modulate(txt_normed2, txt_mod2)
        txt_mlp_output = self.txt_mlp(txt_modulated2)
        encoder_hidden_states = encoder_hidden_states + txt_gate2 * txt_mlp_output

        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
    if hidden_states.dtype == torch.float16:
        hidden_states = hidden_states.clip(-65504, 65504)

    return encoder_hidden_states, hidden_states


def text_only_block_update(block, encoder_hidden_states, temb, image_rotary_emb,
                           cache, layer_idx):
    """Runs text-stream block forward ONLY, refreshing txt_K/V in the cache.

    Purpose: every async step must start with current-step fresh txt_K/V
    (anything else pollutes the joint attention with time-misaligned text).
    We do this by running a text-only update pass across all ranks' layers
    at the start of each async step, before the patch pipeline kicks in.

    Per-layer procedure:
      1. txt_mod(temb) → txt_norm1 + modulation → txt_modulated
      2. Project txt_Q/K/V from txt_modulated, head-split, norm, RoPE
      3. Text self-joint-attention:
            joint_K = [txt_K_fresh, cached img_K]   (img_K is last step's stale)
            joint_V = [txt_V_fresh, cached img_V]
            attn_txt = softmax(txt_Q @ joint_K.T / √d) @ joint_V
         We only produce the text side of the output — no img_Q needed.
      4. Write FRESH txt_K/V back to cache, keep img_K/V unchanged (still stale).
      5. Standard residual + MLP updates on `encoder_hidden_states`.

    Returns: updated encoder_hidden_states (fresh, post-attn-and-MLP).
    """
    from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    attn = block.attn

    txt_mod_params = block.txt_mod(temb)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

    txt_normed = block.txt_norm1(encoder_hidden_states)
    txt_modulated, txt_gate1 = block._modulate(txt_normed, txt_mod1)

    txt_query = attn.add_q_proj(txt_modulated)
    txt_key   = attn.add_k_proj(txt_modulated)
    txt_value = attn.add_v_proj(txt_modulated)
    txt_query = txt_query.unflatten(-1, (attn.heads, -1))
    txt_key   = txt_key.unflatten(-1,   (attn.heads, -1))
    txt_value = txt_value.unflatten(-1, (attn.heads, -1))
    if attn.norm_added_q is not None:
        txt_query = attn.norm_added_q(txt_query)
    if attn.norm_added_k is not None:
        txt_key = attn.norm_added_k(txt_key)

    if image_rotary_emb is not None:
        _img_freqs_full, txt_freqs = image_rotary_emb
        txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
        txt_key   = apply_rotary_emb_qwen(txt_key,   txt_freqs, use_real=False)

    stale = cache.get(layer_idx)
    if stale is None:
        joint_key   = txt_key
        joint_value = txt_value
    else:
        joint_key   = torch.cat([txt_key,   stale["img_k"]], dim=1)
        joint_value = torch.cat([txt_value, stale["img_v"]], dim=1)
    joint_hidden = dispatch_attention_fn(
        txt_query, joint_key, joint_value,
        attn_mask=None, dropout_p=0.0, is_causal=False,
        backend=None,
    )
    joint_hidden = joint_hidden.flatten(2, 3).to(txt_query.dtype)
    txt_attn_output = attn.to_add_out(joint_hidden)

    encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output
    txt_normed2 = block.txt_norm2(encoder_hidden_states)
    txt_modulated2, txt_gate2 = block._modulate(txt_normed2, txt_mod2)
    txt_mlp_output = block.txt_mlp(txt_modulated2)
    encoder_hidden_states = encoder_hidden_states + txt_gate2 * txt_mlp_output

    if encoder_hidden_states.dtype == torch.float16:
        encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

    cache.save(
        layer_idx,
        txt_k=txt_key, txt_v=txt_value,
        img_k=stale["img_k"] if stale is not None else torch.zeros_like(txt_key),
        img_v=stale["img_v"] if stale is not None else torch.zeros_like(txt_value),
    )

    return encoder_hidden_states


def set_patched_mode(transformer, patched: bool, patch_slice: slice | None = None):
    for block in transformer.transformer_blocks:
        if isinstance(block, torch.nn.Identity):
            continue
        block.attn._pf_patched_mode = patched
        block.attn._pf_patch_img_slice = patch_slice


def shard_transformer_blocks(transformer, rank: int, world_size: int, device: str):
    """Replace out-of-range blocks with Identity, move owned ones to GPU.

    Also zero out input/output submodules we don't use on this rank:
      - Non-rank-0 doesn't need img_in/txt_in/txt_norm/pos_embed/time_text_embed
        (it will *receive* ready-made hidden_states from rank-1).
      - Non-last-rank doesn't need norm_out/proj_out.
    """
    num_layers = len(transformer.transformer_blocks)
    layers_per = (num_layers + world_size - 1) // world_size
    layer_start = rank * layers_per
    layer_end = min((rank + 1) * layers_per, num_layers)

    for i in range(num_layers):
        if layer_start <= i < layer_end:
            transformer.transformer_blocks[i].to(device)
        else:
            transformer.transformer_blocks[i] = torch.nn.Identity()

    is_first = (rank == 0)
    is_last = (rank == world_size - 1)

    if not is_last:
        for name in ["norm_out", "proj_out"]:
            if hasattr(transformer, name):
                setattr(transformer, name, torch.nn.Identity())

    return layer_start, layer_end


def rank0_embed(transformer, hidden_states, timestep, guidance,
                encoder_hidden_states, encoder_hidden_states_mask,
                img_shapes, txt_seq_lens, device):
    """Runs img_in / txt_norm / txt_in / pos_embed / time_text_embed on rank 0.

    Returns:
      hidden_states          : [B, img_seq, inner_dim]
      encoder_hidden_states  : [B, txt_seq, inner_dim]
      temb                   : [B, inner_dim]
      image_rotary_emb       : (img_freqs, txt_freqs)
    """
    hidden_states = transformer.img_in(hidden_states)
    timestep = timestep.to(hidden_states.dtype)
    encoder_hidden_states = transformer.txt_norm(encoder_hidden_states)
    encoder_hidden_states = transformer.txt_in(encoder_hidden_states)
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
        temb = transformer.time_text_embed(timestep, guidance, hidden_states)
    else:
        temb = transformer.time_text_embed(timestep, hidden_states)
    image_rotary_emb = transformer.pos_embed(img_shapes, txt_seq_lens, device=device)
    return hidden_states, encoder_hidden_states, temb, image_rotary_emb


def last_rank_project(transformer, hidden_states, temb):
    hidden_states = transformer.norm_out(hidden_states, temb)
    return transformer.proj_out(hidden_states)


def run_local_blocks(transformer, layer_start, layer_end,
                     hidden_states, encoder_hidden_states,
                     encoder_hidden_states_mask, temb, image_rotary_emb,
                     attention_kwargs=None):
    for i in range(layer_start, layer_end):
        block = transformer.transformer_blocks[i]
        encoder_hidden_states, hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=attention_kwargs or {},
        )
    return hidden_states, encoder_hidden_states


def run_local_blocks_cold_skip(transformer, layer_start, layer_end,
                                hidden_states, encoder_hidden_states,
                                encoder_hidden_states_mask, temb,
                                image_rotary_emb,
                                *,
                                cache, patch_idx, patch_slice,
                                edit_idx_in_patch,
                                is_refresh_step,
                                attention_kwargs=None):
    """Cold-skip variant of run_local_blocks.

    On refresh steps OR when the block-output cache is unpopulated, runs each
    block on the full patch and writes the result into the per-block cache.
    On non-refresh steps with populated cache, only runs each block on the
    edit tokens; cold tokens keep their previously cached block output and
    are merged back into a full patch-sized hidden_states at each layer.

    Args:
      cache                 : QwenKVCache (block_output dict used)
      patch_idx             : int — index into the patch list (for cache key)
      patch_slice           : slice on the GEN token sequence
      edit_idx_in_patch     : LongTensor[int] of indices (0..patch_len-1)
                              marking which rows are edit within this patch.
                              Empty tensor → everything is cold (still do
                              full compute on refresh step).
      is_refresh_step       : if True, recompute full patch at every layer.

    Returns:
      (hidden_states_full, encoder_hidden_states) — hidden_states_full has
      patch-sized length (cold rows reused from cache).
    """
    img_freqs_full, txt_freqs = image_rotary_emb
    img_freqs_patch = img_freqs_full[patch_slice]
    if edit_idx_in_patch is not None and edit_idx_in_patch.numel() > 0:
        img_freqs_edit = img_freqs_patch[edit_idx_in_patch]
    else:
        img_freqs_edit = None
    rope_full = (img_freqs_patch, txt_freqs)
    rope_edit = (img_freqs_edit, txt_freqs) if img_freqs_edit is not None else None

    attention_kwargs = attention_kwargs or {}

    for i in range(layer_start, layer_end):
        block = transformer.transformer_blocks[i]
        key = (i, patch_idx)
        has_cached = key in cache.block_output
        if (not is_refresh_step and has_cached and edit_idx_in_patch is not None
                and edit_idx_in_patch.numel() == 0):
            hidden_states = cache.block_output[key]
            continue
        use_subset = (not is_refresh_step) and has_cached and (
            edit_idx_in_patch is not None and edit_idx_in_patch.numel() > 0
        )

        if use_subset:
            hs_subset = hidden_states[:, edit_idx_in_patch, :].contiguous()
            block.attn._pf_patch_img_slice_q = _compose_patch_edit_slice(
                patch_slice, edit_idx_in_patch,
            )
            _, hs_new = block(
                hidden_states=hs_subset,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                temb=temb,
                image_rotary_emb=rope_edit,
                joint_attention_kwargs=attention_kwargs,
            )
            block.attn._pf_patch_img_slice_q = None
            cache.block_output[key][:, edit_idx_in_patch, :] = hs_new
            hidden_states = cache.block_output[key]
        else:
            block.attn._pf_patch_img_slice_q = None
            _, hs_new = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                temb=temb,
                image_rotary_emb=rope_full,
                joint_attention_kwargs=attention_kwargs,
            )
            cache.block_output[key] = hs_new.detach()
            hidden_states = hs_new

    return hidden_states, encoder_hidden_states


def _compose_patch_edit_slice(patch_slice, edit_idx_in_patch):
    """Turn (patch_slice, edit_idx_in_patch) into an absolute LongTensor of
    token indices on the full image grid. Used by the attention processor's
    patched path to slice img_freqs for fresh img K.
    """
    return patch_slice.start + edit_idx_in_patch


def _bcast_tensor(t: torch.Tensor | None, src: int, device):
    """Broadcast a tensor whose shape/dtype rank 0 knows but others don't."""
    rank = dist.get_rank()
    if rank == src:
        shape = torch.tensor(list(t.shape), device=device, dtype=torch.long)
        ndim  = torch.tensor([t.dim()], device=device, dtype=torch.long)
        dtype_code = torch.tensor([_dtype_to_code(t.dtype)], device=device, dtype=torch.long)
    else:
        ndim = torch.zeros(1, device=device, dtype=torch.long)
        dtype_code = torch.zeros(1, device=device, dtype=torch.long)
    dist.broadcast(ndim, src=src)
    dist.broadcast(dtype_code, src=src)
    if rank != src:
        shape = torch.zeros(ndim.item(), device=device, dtype=torch.long)
    dist.broadcast(shape, src=src)
    tgt_dtype = _code_to_dtype(int(dtype_code.item()))
    if rank != src:
        t = torch.empty(tuple(shape.tolist()), device=device, dtype=tgt_dtype)
    dist.broadcast(t, src=src)
    return t


def _dtype_to_code(d: torch.dtype) -> int:
    return {
        torch.bfloat16: 1, torch.float16: 2, torch.float32: 3,
        torch.int64: 4, torch.int32: 5, torch.bool: 6, torch.uint8: 7,
    }[d]


def _code_to_dtype(c: int) -> torch.dtype:
    return {
        1: torch.bfloat16, 2: torch.float16, 3: torch.float32,
        4: torch.int64,    5: torch.int32,   6: torch.bool, 7: torch.uint8,
    }[c]


def _bcast_int_list(lst, src: int, device):
    rank = dist.get_rank()
    if rank == src:
        n = torch.tensor([len(lst)], device=device, dtype=torch.long)
    else:
        n = torch.zeros(1, device=device, dtype=torch.long)
    dist.broadcast(n, src=src)
    if rank == src:
        vals = torch.tensor(lst, device=device, dtype=torch.long)
    else:
        vals = torch.zeros(n.item(), device=device, dtype=torch.long)
    dist.broadcast(vals, src=src)
    return vals.tolist()


def _bcast_img_shapes(img_shapes, src: int, device):
    """Flatten img_shapes (List[List[Tuple[int,int,int]]]) to an int tensor, broadcast, restore."""
    rank = dist.get_rank()
    if rank == src:
        batch = len(img_shapes)
        per_batch = len(img_shapes[0])
        flat = []
        for b in img_shapes:
            for tup in b:
                flat.extend(tup)
        meta = torch.tensor([batch, per_batch, len(flat)], device=device, dtype=torch.long)
    else:
        meta = torch.zeros(3, device=device, dtype=torch.long)
    dist.broadcast(meta, src=src)
    batch, per_batch, flat_len = int(meta[0]), int(meta[1]), int(meta[2])
    if rank == src:
        flat_t = torch.tensor(flat, device=device, dtype=torch.long)
    else:
        flat_t = torch.zeros(flat_len, device=device, dtype=torch.long)
    dist.broadcast(flat_t, src=src)
    flat_l = flat_t.tolist()
    out = []
    idx = 0
    for _ in range(batch):
        row = []
        for _ in range(per_batch):
            row.append(tuple(flat_l[idx:idx+3]))
            idx += 3
        out.append(row)
    return out


def _otsu_threshold(values: torch.Tensor, n_bins: int = 256) -> float:
    """Otsu's method on a 1D tensor of continuous values.

    Returns the threshold that maximizes inter-class variance. Used to split
    velocity_cos signals into edit vs non-edit when the user doesn't pass an
    explicit --cos-thresh.
    """
    v = values.detach().float().flatten()
    v_min, v_max = v.min().item(), v.max().item()
    if v_max - v_min < 1e-10:
        return float(v_min)
    hist = torch.histc(v, bins=n_bins, min=v_min, max=v_max)
    bin_edges = torch.linspace(v_min, v_max, n_bins + 1, device=v.device)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    total = hist.sum()
    if total <= 0:
        return float(0.5 * (v_min + v_max))
    w0 = torch.cumsum(hist, dim=0) / total
    w1 = 1.0 - w0
    mu0 = torch.cumsum(hist * bin_centers, dim=0) / torch.clamp(torch.cumsum(hist, dim=0), min=1)
    tot_mean = (hist * bin_centers).sum() / total
    denom = torch.clamp(w1, min=1e-10)
    mu1 = (tot_mean - w0 * mu0) / denom
    sigma_b2 = w0 * w1 * (mu0 - mu1) ** 2
    best = int(torch.argmax(sigma_b2).item())
    return float(bin_centers[best].item())


def compute_velocity_cos_signal(pred, latents_pre, image_latents,
                                gen_hw=None, cond_hw=None):
    """Per-token cos(-v_θ, cond - x_t) for velocity_cos edit detection.

    The principle is unchanged: non-edit tokens should move roughly toward the
    condition latent, so cos(-v_θ, cond - x_t) is high; edit tokens deviate and
    get lower scores.  For Qwen edit_plus, the condition VAE latent may be a
    rectangular grid (e.g. 58x70=4060), while the generated latent can be a
    different grid (e.g. 64x64=4096).  Use the real token-grid shapes from
    img_shapes instead of guessing sqrt(seq_len).
    """
    pred = pred[0:1].detach().float()
    latents_pre = latents_pre[0:1].detach().float()
    cond = image_latents[0:1].detach().float()

    gen_len = pred.shape[1]
    if gen_hw is None:
        gen_side = int(gen_len ** 0.5)
        if gen_side * gen_side != gen_len:
            raise RuntimeError(
                f"velocity_cos: gen seq {gen_len} is not square and gen_hw was not provided.")
        gen_hw = (gen_side, gen_side)
    gen_h, gen_w = int(gen_hw[0]), int(gen_hw[1])
    if gen_h * gen_w != gen_len:
        raise RuntimeError(
            f"velocity_cos: gen_hw={gen_hw} product {gen_h * gen_w} != gen seq {gen_len}.")

    if cond.shape[1] != gen_len or (cond_hw is not None and tuple(cond_hw) != (gen_h, gen_w)):
        if cond_hw is None:
            cond_side = int(cond.shape[1] ** 0.5)
            if cond_side * cond_side != cond.shape[1]:
                raise RuntimeError(
                    f"velocity_cos: cond seq {cond.shape[1]} is not square and cond_hw was not provided.")
            cond_hw = (cond_side, cond_side)
        cond_h, cond_w = int(cond_hw[0]), int(cond_hw[1])
        cond_len = cond_h * cond_w
        if cond_len > cond.shape[1]:
            raise RuntimeError(
                f"velocity_cos: cond_hw={cond_hw} product {cond_len} > cond seq {cond.shape[1]}.")
        cond = cond[:, :cond_len, :]
        C = cond.shape[2]
        cond_2d = cond.reshape(1, cond_h, cond_w, C).permute(0, 3, 1, 2)
        cond_resized = torch.nn.functional.interpolate(
            cond_2d, size=(gen_h, gen_w), mode='bilinear', align_corners=False,
        )
        cond = cond_resized.permute(0, 2, 3, 1).reshape(1, gen_len, C)

    v_neg = -pred
    dx = cond - latents_pre
    sig = torch.nn.functional.cosine_similarity(v_neg, dx, dim=-1)[0]
    return sig.cpu()


def save_detection_mask(signal, H_tok, W_tok, save_path, out_h, out_w,
                        thresh, n_edit, n_total):
    """Reshape the 1D signal to a (H_tok, W_tok) mask, upsample to output
    resolution, save as grayscale PNG (white=edit, black=non-edit)."""
    from pathlib import Path as _Path
    from PIL import Image as _Image
    import numpy as _np

    edit_mask = (signal < thresh).float()
    mask_2d = edit_mask.reshape(H_tok, W_tok).numpy()
    mask_uint8 = (mask_2d * 255).astype(_np.uint8)
    img = _Image.fromarray(mask_uint8, mode='L')
    img = img.resize((int(out_w), int(out_h)), _Image.NEAREST)
    p = _Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p)


def derive_patch_rows(latents_img_seq_len: int, img_h_tokens: int, img_w_tokens: int,
                      num_patches: int) -> list[slice]:
    """Split the packed image token sequence into `num_patches` row-bands.

    Qwen packs latent [B, (H/2)*(W/2), C_eff]. Each token corresponds to a 2x2
    patch of the 8x-downsampled latent. We split along the row axis of the
    token grid (size img_h_tokens x img_w_tokens).
    """
    assert latents_img_seq_len == img_h_tokens * img_w_tokens, (
        f"latent seq len {latents_img_seq_len} != H_tok*W_tok "
        f"({img_h_tokens}*{img_w_tokens}={img_h_tokens*img_w_tokens})")
    if num_patches < 1 or img_h_tokens < 1 or img_w_tokens < 1:
        raise ValueError("Patch count and token grid dimensions must be positive")
    num_patches = min(num_patches, img_h_tokens)
    rows, extra = divmod(img_h_tokens, num_patches)
    slices = []
    start = 0
    for p in range(num_patches):
        end = start + (rows + int(p < extra)) * img_w_tokens
        slices.append(slice(start, end))
        start = end
    return slices


def build_row_reorder_indices(edit_mask_1d: torch.Tensor, H_tok: int, W_tok: int,
                              num_patches: int, device,
                              mode: str = "lpt", row_block_size: int = 1):
    """Build token-level raw row-reorder/restore permutations.

    For Qwen, each packed latent token corresponds to one generated-image token.
    We therefore use the same permutation for generated latents, generated RoPE,
    generated KV cache, and async patch slices. Conditioning-image tokens are
    kept in their original order.

    mode="lpt" keeps the previous single-row LPT load balancer. It maximizes
    load balance but can spatially interleave fresh/stale KV when Qwen runs in
    patch-async mode.

    mode="block_lpt" groups consecutive rows into row blocks before LPT. This
    preserves more spatial locality while still distributing edit-heavy regions
    across patches. A row_block_size of 4 is a practical 64x64-token default.
    """
    slices = derive_patch_rows(H_tok * W_tok, H_tok, W_tok, num_patches)
    capacities = [(s.stop - s.start) // W_tok for s in slices]
    num_patches = len(capacities)

    edit_mask_2d = edit_mask_1d.reshape(H_tok, W_tok)
    row_edit_count = edit_mask_2d.sum(dim=1).to(torch.long).tolist()

    if mode == "block_lpt":
        import math
        req_bs = max(1, int(row_block_size))
        # A block must divide every patch height. Adjacent uneven heights
        # have gcd 1, so these inputs use single-row balancing.
        g = math.gcd(*capacities)
        bs = max(d for d in range(1, min(g, req_bs) + 1) if g % d == 0)

        blocks = []
        for start in range(0, H_tok, bs):
            rows = list(range(start, min(start + bs, H_tok)))
            load = sum(row_edit_count[r] for r in rows)
            blocks.append((rows, load, start))
        blocks.sort(key=lambda x: (-x[1], x[2]))

        patch_rows: list[list[int]] = [[] for _ in range(num_patches)]
        patch_load: list[int] = [0] * num_patches
        patch_cap = capacities.copy()
        for rows, load, _start in blocks:
            need = len(rows)
            candidates = [p for p in range(num_patches) if patch_cap[p] >= need]
            if not candidates:
                raise RuntimeError(
                    f"block_lpt failed to place block len={need}; "
                    f"remaining caps={patch_cap}")
            p = min(candidates, key=lambda x: (patch_load[x], -patch_cap[x], x))
            patch_rows[p].extend(rows)
            patch_load[p] += load
            patch_cap[p] -= need
    else:
        rows_sorted = sorted(range(H_tok),
                             key=lambda r: (-row_edit_count[r], r))
        import heapq
        heap: list[tuple[int, int]] = [(0, p) for p in range(num_patches)]
        heapq.heapify(heap)

        patch_rows = [[] for _ in range(num_patches)]
        patch_load = [0] * num_patches
        for orig_row in rows_sorted:
            load, p = heapq.heappop(heap)
            patch_rows[p].append(orig_row)
            patch_load[p] = load + row_edit_count[orig_row]
            if len(patch_rows[p]) < capacities[p]:
                heapq.heappush(heap, (patch_load[p], p))

    for p in range(num_patches):
        patch_rows[p].sort()

    reorg_flat: list[int] = []
    for p in range(num_patches):
        for r in patch_rows[p]:
            reorg_flat.extend(range(r * W_tok, (r + 1) * W_tok))
    reorg_t = torch.tensor(reorg_flat, dtype=torch.long, device=device)
    restore_t = torch.zeros(H_tok * W_tok, dtype=torch.long, device=device)
    restore_t[reorg_t] = torch.arange(H_tok * W_tok, device=device, dtype=torch.long)

    return reorg_t, restore_t, slices, patch_rows


def main():
    args = parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    is_first = (rank == 0)
    is_last = (rank == world_size - 1)
    dtype = _resolve_dtype(args.dtype)

    if is_first:
        pass

    if args.variant == "edit_plus":
        from qwen_image_edit import QwenImageEditPlusPipeline as Pipe
    else:
        from qwen_image_edit import QwenImageEditPipeline as Pipe

    if is_first:
        pass
    pipe = Pipe.from_pretrained(args.model_id, torch_dtype=dtype)

    transformer = pipe.transformer
    transformer.eval()

    layer_start, layer_end = shard_transformer_blocks(transformer, rank, world_size, device)

    for name in ["img_in", "txt_in", "txt_norm", "pos_embed", "time_text_embed"]:
        mod = getattr(transformer, name, None)
        if mod is not None and not isinstance(mod, torch.nn.Identity):
            mod.to(device)
    if is_last:
        for name in ["norm_out", "proj_out"]:
            mod = getattr(transformer, name, None)
            if mod is not None and not isinstance(mod, torch.nn.Identity):
                mod.to(device)

    if not is_first:
        for name in ["vae", "text_encoder", "tokenizer", "image_processor", "processor"]:
            if hasattr(pipe, name):
                try:
                    setattr(pipe, name, None)
                except Exception:
                    pass
        gc.collect()
        torch.cuda.empty_cache()
    else:
        pipe.vae.to(device)
        if getattr(pipe, "text_encoder", None) is not None:
            pipe.text_encoder.to(device)

    dist.barrier()

    def _run_current_args():
        started = start_inference(device)
        images = []
        if is_first:
            for p in args.image.split(","):
                p = p.strip()
                if not p:
                    continue
                images.append(Image.open(p).convert("RGB"))
            if not images:
                raise SystemExit(f"No images parsed from {args.image!r}")

        if is_first:
            if args.seed is not None:
                generator = torch.Generator(device=device).manual_seed(args.seed)
            else:
                generator = None

            import math as _math
            from qwen_image_edit.pipeline_qwenimage_edit import (
                calculate_shift, retrieve_timesteps,
            )

            vsf = pipe.vae_scale_factor

            def _calc_dims(max_area, aspect):
                w = _math.sqrt(max_area * aspect)
                h = w / aspect
                w = round(w / 32) * 32
                h = round(h / 32) * 32
                return w, h

            first_img = images[0]
            aspect = first_img.size[0] / first_img.size[1]

            if args.variant == "edit":
                calc_w, calc_h = _calc_dims(1024 * 1024, aspect)
                height = args.height if args.height else calc_h
                width  = args.width  if args.width  else calc_w
                multiple_of = vsf * 2
                width = (width // multiple_of) * multiple_of
                height = (height // multiple_of) * multiple_of

                proc_img = pipe.image_processor.resize(first_img, calc_h, calc_w)
                prompt_image = proc_img
                proc_img_t = pipe.image_processor.preprocess(
                    proc_img, calc_h, calc_w
                ).unsqueeze(2)

                prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                    image=prompt_image, prompt=args.prompt,
                    device=device, num_images_per_prompt=1,
                    max_sequence_length=1024,
                )
                has_neg = args.negative_prompt is not None
                do_true_cfg = (args.cfg > 1.0) and has_neg
                if do_true_cfg:
                    neg_embeds, neg_embeds_mask = pipe.encode_prompt(
                        image=prompt_image, prompt=args.negative_prompt,
                        device=device, num_images_per_prompt=1,
                        max_sequence_length=1024,
                    )
                else:
                    neg_embeds = None
                    neg_embeds_mask = None

                num_channels_latents = transformer.config.in_channels // 4
                latents, image_latents = pipe.prepare_latents(
                    proc_img_t, 1, num_channels_latents, height, width,
                    prompt_embeds.dtype, device, generator, None,
                )
                img_shapes = [[
                    (1, height // vsf // 2, width // vsf // 2),
                    (1, calc_h // vsf // 2, calc_w // vsf // 2),
                ]]

            else:
                CONDITION_IMAGE_SIZE = 384 * 384
                VAE_IMAGE_SIZE = 1024 * 1024
                condition_images = []
                vae_images = []
                vae_image_sizes = []
                for img in images:
                    iw, ih = img.size
                    cond_w, cond_h = _calc_dims(CONDITION_IMAGE_SIZE, iw / ih)
                    vae_w, vae_h = _calc_dims(VAE_IMAGE_SIZE, iw / ih)
                    vae_image_sizes.append((vae_w, vae_h))
                    condition_images.append(pipe.image_processor.resize(img, cond_h, cond_w))
                    vae_images.append(
                        pipe.image_processor.preprocess(img, vae_h, vae_w).unsqueeze(2)
                    )

                calc_w0, calc_h0 = vae_image_sizes[0]
                height = args.height if args.height else calc_h0
                width  = args.width  if args.width  else calc_w0
                multiple_of = vsf * 2
                width = (width // multiple_of) * multiple_of
                height = (height // multiple_of) * multiple_of

                prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                    image=condition_images if condition_images else None,
                    prompt=args.prompt,
                    device=device, num_images_per_prompt=1,
                    max_sequence_length=1024,
                )
                has_neg = args.negative_prompt is not None
                do_true_cfg = (args.cfg > 1.0) and has_neg
                if do_true_cfg:
                    neg_embeds, neg_embeds_mask = pipe.encode_prompt(
                        image=condition_images if condition_images else None,
                        prompt=args.negative_prompt,
                        device=device, num_images_per_prompt=1,
                        max_sequence_length=1024,
                    )
                else:
                    neg_embeds = None
                    neg_embeds_mask = None

                num_channels_latents = transformer.config.in_channels // 4
                latents, image_latents = pipe.prepare_latents(
                    vae_images if vae_images else None,
                    1, num_channels_latents, height, width,
                    prompt_embeds.dtype, device, generator, None,
                )
                img_shapes = [[
                    (1, height // vsf // 2, width // vsf // 2),
                    *[
                        (1, vh // vsf // 2, vw // vsf // 2)
                        for vw, vh in vae_image_sizes
                    ],
                ]]


            sigmas = np.linspace(1.0, 1.0 / args.steps, args.steps)
            image_seq_len = latents.shape[1]
            mu = calculate_shift(
                image_seq_len,
                pipe.scheduler.config.get("base_image_seq_len", 256),
                pipe.scheduler.config.get("max_image_seq_len", 4096),
                pipe.scheduler.config.get("base_shift", 0.5),
                pipe.scheduler.config.get("max_shift", 1.15),
            )
            timesteps, _ = retrieve_timesteps(
                pipe.scheduler, args.steps, device, sigmas=sigmas, mu=mu,
            )

            if transformer.config.guidance_embeds:
                guidance = torch.full([1], args.guidance, device=device, dtype=torch.float32)
                guidance = guidance.expand(latents.shape[0])
            else:
                guidance = None


        flags_tensor = torch.zeros(4, device=device, dtype=torch.long)
        if is_first:
            flags_tensor[0] = int(do_true_cfg)
            flags_tensor[1] = int(len(timesteps))
            flags_tensor[2] = int(height)
            flags_tensor[3] = int(width)
        dist.broadcast(flags_tensor, src=0)
        do_true_cfg = bool(flags_tensor[0].item())
        n_steps = int(flags_tensor[1].item())
        height = int(flags_tensor[2].item())
        width = int(flags_tensor[3].item())

        latents        = _bcast_tensor(latents        if is_first else None, 0, device)
        image_latents  = _bcast_tensor(image_latents  if is_first else None, 0, device)
        prompt_embeds  = _bcast_tensor(prompt_embeds  if is_first else None, 0, device)
        prompt_embeds_mask = _bcast_tensor(prompt_embeds_mask if is_first else None, 0, device)
        if do_true_cfg:
            neg_embeds      = _bcast_tensor(neg_embeds      if is_first else None, 0, device)
            neg_embeds_mask = _bcast_tensor(neg_embeds_mask if is_first else None, 0, device)
        else:
            neg_embeds = None
            neg_embeds_mask = None
        timesteps = _bcast_tensor(timesteps if is_first else None, 0, device)
        if transformer.config.guidance_embeds:
            guidance_b = _bcast_tensor(guidance if is_first else None, 0, device)
        else:
            guidance_b = None
        guidance = guidance_b

        img_shapes = _bcast_img_shapes(img_shapes if is_first else None, 0, device)

        num_layers = len(transformer.transformer_blocks)
        kv_cache = QwenKVCache(num_layers, update_mode=args.kv_update_mode)
        neg_cache = (QwenKVCache(num_layers, update_mode=args.kv_update_mode)
                     if do_true_cfg else None)
        branches = (kv_cache, neg_cache) if do_true_cfg else (kv_cache,)
        install_asympipe_processor(transformer, kv_cache)
        local_attns = [transformer.transformer_blocks[i].attn
                       for i in range(layer_start, layer_end)]

        def bind_branch(branch):
            for attn in local_attns:
                attn._pf_cache = branch

        spa_cfg = None
        spa_ctx = None
        if args.use_spa:
            from asympipe.backends.qwen_image_edit.spa_attn import (
                QwenSPAConfig, QwenSPAContext,
            )
            spa_cfg = QwenSPAConfig(
                enabled=True,
                text_interval=int(args.spa_text_interval),
                cond_interval=int(args.spa_cond_interval),
                gen_interval=int(args.spa_gen_interval),
                verbose=bool(args.spa_verbose),
            )
            spa_ctx = QwenSPAContext()
            spa_ctx.cfg = spa_cfg
            bind_spa_context(transformer, spa_ctx)
            if is_first:
                pass
        latents_img_seq_len = latents.shape[1]
        full_img_seq_len = latents_img_seq_len + (image_latents.shape[1] if image_latents is not None else 0)
        vsf = 16
        img_h_tokens = height // vsf
        img_w_tokens = width // vsf

        num_patches = args.asympipe_num_patches if args.asympipe_num_patches else world_size
        patch_slices = derive_patch_rows(latents_img_seq_len, img_h_tokens, img_w_tokens, num_patches)
        if is_first:
            for i, s in enumerate(patch_slices):
                pass

        warmup_steps = n_steps if args.disable_async else min(args.asympipe_warmup, n_steps)
        tail_warmup = max(1, int(args.asympipe_tail_warmup))
        tail_warmup = min(tail_warmup, max(1, n_steps - warmup_steps))
        if is_first and args.detect_method == "velocity_cos":
            min_warmup_for_detect = min(n_steps, int(args.detect_step) + 1)
            if warmup_steps < min_warmup_for_detect:
                warmup_steps = min_warmup_for_detect
                tail_warmup = min(tail_warmup, max(1, n_steps - warmup_steps))
        _wm_bc = torch.tensor([warmup_steps, tail_warmup], device=device, dtype=torch.long)
        dist.broadcast(_wm_bc, src=0)
        warmup_steps = int(_wm_bc[0].item())
        tail_warmup  = int(_wm_bc[1].item())

        if is_first:
            print(f"[AsymPipe] warmup={warmup_steps} detect={args.detect_step} "
                  f"tau={args.cos_thresh} interval={args.asympipe_cold_interval} "
                  f"spa={args.use_spa} reorder={args.row_reorder} cfg={do_true_cfg}")
        if world_size > 1:
            _warm = torch.zeros(1, device=device, dtype=torch.uint8)
            for _i in range(world_size - 1):
                if rank == _i:
                    dist.send(_warm, dst=_i + 1)
                elif rank == _i + 1:
                    dist.recv(_warm, src=_i)
            if rank == world_size - 1:
                dist.send(_warm, dst=0)
            elif rank == 0:
                dist.recv(_warm, src=world_size - 1)
            torch.cuda.synchronize()
            dist.barrier()
            if is_first:
                pass

        async_slot_steps = list(range(warmup_steps, max(warmup_steps, n_steps - tail_warmup)))
        middle_full_steps: set[int] = set()
        _mfs = str(args.middle_full_sync).strip()
        if _mfs not in ("", "-1", "0", "false", "False", "none", "None") and len(async_slot_steps) > 0:
            if _mfs in ("1", "true", "True", "auto"):
                middle_full_steps.add(async_slot_steps[len(async_slot_steps) // 2])
            else:
                for _tok in _mfs.replace("，", ",").split(","):
                    _tok = _tok.strip()
                    if not _tok:
                        continue
                    _s = int(_tok)
                    if warmup_steps <= _s < (n_steps - tail_warmup):
                        middle_full_steps.add(_s)
                    elif is_first:
                        pass
            if is_first and middle_full_steps:
                pass


        B = latents.shape[0]
        inner_dim = transformer.config.num_attention_heads * transformer.config.attention_head_dim
        full_img_seq_len = latents_img_seq_len + (image_latents.shape[1] if image_latents is not None else 0)
        txt_seq_len_cond = prompt_embeds.shape[1]
        txt_seq_len_neg = neg_embeds.shape[1] if do_true_cfg else 0
        hs_dtype = dtype
        _ps = int(transformer.config.patch_size)
        _oc = int(transformer.config.out_channels or transformer.config.in_channels)
        proj_out_channels = _ps * _ps * _oc

        def one_sync_forward(lat, embeds, mask, txt_seq_lens_list, ts_step,
                             txt_seq_len_fixed: int, *, cache: QwenKVCache):
            """Phase-A sync forward across all ranks.

            Protocol (world_size > 1):
              - EVERY rank locally computes its own embed/temb/rope from the
                broadcast inputs (they're deterministic and the modules are cheap).
              - Rank 0 runs its local blocks, then dist.send (hs, ehs) to rank 1.
              - Middle rank i: dist.recv from i-1, run local blocks, dist.send to i+1.
              - Last rank: dist.recv, run local blocks, norm_out+proj_out →
                noise_pred, dist.send noise_pred to rank 0.
              - Rank 0: dist.recv noise_pred.

            Fixed shapes (same on every rank):
              hs          : [B, full_img_seq_len, inner_dim]              bf16
              ehs         : [B, txt_seq_len_fixed, inner_dim]             bf16
              noise_pred  : [B, lat.shape[1], out_channels]               bf16
            """
            bind_branch(cache)
            set_patched_mode(transformer, False, None)

            if image_latents is not None:
                latent_model_input = torch.cat([lat, image_latents], dim=1)
            else:
                latent_model_input = lat
            timestep = ts_step.expand(lat.shape[0]).to(lat.dtype) / 1000

            hs, ehs, temb, rope = rank0_embed(
                transformer, latent_model_input, timestep, guidance,
                embeds, mask, img_shapes, txt_seq_lens_list, device,
            )

            if row_reorder_active:
                img_freqs, txt_freqs = rope
                gen_len = latents_img_seq_len
                gen_freqs_reorged = img_freqs[:gen_len][reorg_token_order]
                if img_freqs.shape[0] > gen_len:
                    img_freqs_full = torch.cat([gen_freqs_reorged, img_freqs[gen_len:]], dim=0)
                else:
                    img_freqs_full = gen_freqs_reorged
                rope = (img_freqs_full, txt_freqs)

            hs_shape  = (B, full_img_seq_len, inner_dim)
            ehs_shape = (B, txt_seq_len_fixed, inner_dim)

            if world_size > 1:
                if not is_first:
                    hs  = torch.empty(hs_shape,  device=device, dtype=hs_dtype)
                    ehs = torch.empty(ehs_shape, device=device, dtype=hs_dtype)
                    dist.recv(hs,  src=rank - 1)
                    dist.recv(ehs, src=rank - 1)

                hs, ehs = run_local_blocks(
                    transformer, layer_start, layer_end,
                    hs, ehs, mask, temb, rope,
                )

                if not is_last:
                    dist.send(hs.contiguous(),  dst=rank + 1)
                    dist.send(ehs.contiguous(), dst=rank + 1)

                if is_last:
                    out = last_rank_project(transformer, hs, temb)
                    noise_pred = out[:, : lat.size(1)].contiguous()
                    dist.send(noise_pred, dst=0)
                    return noise_pred
                if is_first:
                    np_buf = torch.empty(B, lat.shape[1], proj_out_channels,
                                         device=device, dtype=hs_dtype)
                    dist.recv(np_buf, src=world_size - 1)
                    return np_buf
                return None
            else:
                hs, ehs = run_local_blocks(transformer, layer_start, layer_end,
                                           hs, ehs, mask, temb, rope)
                out = last_rank_project(transformer, hs, temb)
                return out[:, : lat.size(1)]

        def one_async_forward(lat, embeds, mask, txt_seq_lens_list, ts_step,
                              txt_seq_len_fixed: int, patches: list,
                              *, cache: QwenKVCache, step_i: int | None = None):
            """Phase-B async patch pipeline — virtual-time schedule.

            The naive "serial patch loop" (for p in patches: full ring walk) is
            the WRONG schedule: it leaves N-1 ranks idle while patch p travels,
            and ends up slower than Stage A because it has M×(N-1) comm hops
            instead of (N-1). This version runs the real AsymPipe pipeline:

            Virtual time schedule:
              At virtual time t, rank i processes patch (t - i) if that's in
              [0, M).  This means:
                - at t=0, only rank 0 works (patch 0)
                - at t=1, rank 0 on patch 1, rank 1 on patch 0
                - at t=7 (world_size-1), all 8 ranks busy — steady state
                - at t=M+N-2, only rank N-1 works (patch M-1)
              Total virtual time steps = M + N - 1.

            The pipeline has a warmup bubble (t<N-1, not all ranks busy) and a
            drain bubble (t>=M, ranks start going idle). Steady-state useful work
            = M-N+1 time units; total = M+N-1. For M=N=8, utilization = 9/15 ≈ 60%.

            Comm: all NCCL send/recv are enqueued to the rank's GPU stream and
            return immediately at the Python level. GPU-level dependency graph
            handles actual data transfer + synchronization. Per-patch buffers
            are pre-allocated so there's no per-iteration allocation.
            """
            nonlocal patch_edit_idx_cache, _patch_edit_cache_key
            bind_branch(cache)
            # The first async step after middle sync has no cached block outputs.
            force_refresh = step_i is not None and step_i - 1 in middle_full_steps
            if image_latents is not None:
                full_input = torch.cat([lat, image_latents], dim=1)
            else:
                full_input = lat
            timestep = ts_step.expand(lat.shape[0]).to(lat.dtype) / 1000

            if spa_ctx is not None:
                spa_ctx.step_idx = int(step_i) if step_i is not None else 0
                spa_ctx.txt_seq = int(txt_seq_len_fixed)
                spa_ctx.gen_seq = int(latents_img_seq_len)
                spa_ctx.cond_seq = int(
                    image_latents.shape[1] if image_latents is not None else 0
                )

            hs_full_embedded, ehs, temb, rope = rank0_embed(
                transformer, full_input, timestep, guidance,
                embeds, mask, img_shapes, txt_seq_lens_list, device,
            )

            if row_reorder_active:
                img_freqs, txt_freqs = rope
                gen_len = latents_img_seq_len
                gen_freqs_reorged = img_freqs[:gen_len][reorg_token_order]
                if img_freqs.shape[0] > gen_len:
                    cond_freqs = img_freqs[gen_len:]
                    img_freqs_full = torch.cat([gen_freqs_reorged, cond_freqs], dim=0)
                else:
                    img_freqs_full = gen_freqs_reorged
                rope = (img_freqs_full, txt_freqs)

            ehs_shape = (B, txt_seq_len_fixed, inner_dim)
            if cold_skip_enabled and step_i is not None:
                async_step_id = step_i - warmup_steps
                txt_refresh_this_step = force_refresh or (async_step_id % cold_interval == 0)
            else:
                txt_refresh_this_step = True

            if not txt_refresh_this_step:
                pass
            elif world_size > 1:
                if not is_first:
                    ehs_in = torch.empty(ehs_shape, device=device, dtype=hs_dtype)
                    dist.recv(ehs_in, src=rank - 1)
                    ehs = ehs_in

                set_patched_mode(transformer, False, None)
                for layer_idx in range(layer_start, layer_end):
                    block = transformer.transformer_blocks[layer_idx]
                    ehs = text_only_block_update(block, ehs, temb, rope,
                                                 cache, layer_idx)

                if not is_last:
                    dist.send(ehs.contiguous(), dst=rank + 1)
                if int(os.environ.get("QWEN_ENABLE_EHS_BROADCAST", "0")):
                    if is_last:
                        ehs_final = ehs
                    else:
                        ehs_final = torch.empty(ehs_shape, device=device, dtype=hs_dtype)
                    dist.broadcast(ehs_final, src=world_size - 1)
                    ehs = ehs_final
            else:
                set_patched_mode(transformer, False, None)
                for layer_idx in range(len(transformer.transformer_blocks)):
                    block = transformer.transformer_blocks[layer_idx]
                    if isinstance(block, torch.nn.Identity):
                        continue
                    ehs = text_only_block_update(block, ehs, temb, rope,
                                                 cache, layer_idx)

            num_patches = len(patches)

            _disable_subset_comm = bool(int(os.environ.get("QWEN_DISABLE_SUBSET_COMM", "0")))
            if cold_skip_enabled and step_i is not None and edit_mask_global is not None:
                async_step_id = step_i - warmup_steps
                step_is_subset_comm = not force_refresh and (async_step_id % cold_interval != 0)
            else:
                step_is_subset_comm = False
            if _disable_subset_comm:
                step_is_subset_comm = False

            if cold_skip_enabled and edit_mask_global is not None:
                nonlocal_patches = patches
                cache_key = (id(edit_mask_global), id(nonlocal_patches))
                if (patch_edit_idx_cache is None
                    or _patch_edit_cache_key != cache_key):
                    _idx_list: list = []
                    _cnt_list: list = []
                    for s in nonlocal_patches:
                        _m = edit_mask_global[s.start:s.stop]
                        _idx = torch.nonzero(_m, as_tuple=True)[0]
                        if _idx.device != device:
                            _idx = _idx.to(device)
                        _idx_list.append(_idx)
                        _cnt_list.append(int(_idx.numel()))
                    patch_edit_idx_cache = (_idx_list, _cnt_list)
                    _patch_edit_cache_key = cache_key
                patch_edit_idx, patch_edit_counts = patch_edit_idx_cache
            else:
                patch_edit_idx = [None] * len(patches)
                patch_edit_counts = [0] * len(patches)

            if step_is_subset_comm and min(patch_edit_counts) == 0:
                step_is_subset_comm = False

            _buf_patches_id = id(patches)
            if not is_first:
                if step_is_subset_comm:
                    _want_key = ("subset", _buf_patches_id, tuple(patch_edit_counts))
                    if _recv_bufs_cache.get("key") != _want_key:
                        recv_hs_bufs = [
                            torch.empty(B, max(1, patch_edit_counts[i]), inner_dim,
                                        device=device, dtype=hs_dtype)
                            for i, s in enumerate(patches)
                        ]
                        _recv_bufs_cache["key"] = _want_key
                        _recv_bufs_cache["bufs"] = recv_hs_bufs
                    else:
                        recv_hs_bufs = _recv_bufs_cache["bufs"]
                else:
                    _want_key = ("full", _buf_patches_id, None)
                    if _recv_bufs_cache.get("key") != _want_key:
                        recv_hs_bufs = [
                            torch.empty(B, s.stop - s.start, inner_dim,
                                        device=device, dtype=hs_dtype)
                            for s in patches
                        ]
                        _recv_bufs_cache["key"] = _want_key
                        _recv_bufs_cache["bufs"] = recv_hs_bufs
                    else:
                        recv_hs_bufs = _recv_bufs_cache["bufs"]
            if is_first:
                _want_key = ("np", _buf_patches_id, None)
                if _np_bufs_cache.get("key") != _want_key:
                    np_bufs = [
                        torch.empty(B, s.stop - s.start, proj_out_channels,
                                    device=device, dtype=hs_dtype)
                        for s in patches
                    ]
                    _np_bufs_cache["key"] = _want_key
                    _np_bufs_cache["bufs"] = np_bufs
                else:
                    np_bufs = _np_bufs_cache["bufs"]

            if world_size == 1:
                np_bufs = []
                for p_idx, p_slice in enumerate(patches):
                    if spa_ctx is not None:
                        spa_ctx.patch_key = p_idx
                    set_patched_mode(transformer, True, p_slice)
                    hs_p = hs_full_embedded[:, p_slice, :].contiguous()
                    if cold_skip_enabled and edit_mask_global is not None:
                        edit_idx_in_patch = patch_edit_idx[p_idx]
                        async_step_id = step_i - warmup_steps
                        is_refresh_step = force_refresh or (async_step_id % cold_interval == 0)
                    else:
                        edit_idx_in_patch = None
                        is_refresh_step = True
                    cache.set_kv_refresh_step(is_refresh_step)
                    hs_p, _ = run_local_blocks_cold_skip(
                        transformer, layer_start, layer_end,
                        hs_p, ehs, mask, temb, rope,
                        cache=cache, patch_idx=p_idx,
                        patch_slice=p_slice,
                        edit_idx_in_patch=edit_idx_in_patch,
                        is_refresh_step=is_refresh_step,
                    )
                    out = last_rank_project(transformer, hs_p, temb)
                    np_bufs.append(out.contiguous())

                set_patched_mode(transformer, False, None)
                cache.commit_pending()
                noise_pred = torch.zeros(B, lat.shape[1], proj_out_channels,
                                         device=device, dtype=hs_dtype)
                for p_slice, np_p in zip(patches, np_bufs):
                    noise_pred[:, p_slice, :] = np_p
                return noise_pred

            pending_hs = None
            pending_sends = []
            send_keepalive = []

            if world_size > 1 and not is_first:
                pending_hs = dist.irecv(recv_hs_bufs[0], src=rank - 1)

            T = num_patches + world_size - 1 if world_size > 1 else num_patches

            for t in range(T):
                my_patch = t - rank

                if 0 <= my_patch < num_patches:
                    p_slice = patches[my_patch]
                    set_patched_mode(transformer, True, p_slice)
                    if spa_ctx is not None:
                        spa_ctx.patch_key = int(my_patch)

                    if is_first:
                        hs_p = hs_full_embedded[:, p_slice, :].contiguous()
                    else:
                        pending_hs.wait()
                        hs_recv = recv_hs_bufs[my_patch]
                        if my_patch + 1 < num_patches:
                            pending_hs = dist.irecv(
                                recv_hs_bufs[my_patch + 1], src=rank - 1,
                            )
                        else:
                            pending_hs = None
                        if step_is_subset_comm:
                            _full_len = p_slice.stop - p_slice.start
                            hs_p = torch.empty(B, _full_len, inner_dim,
                                               device=device, dtype=hs_dtype)
                            _idx = patch_edit_idx[my_patch]
                            if _idx.numel() > 0:
                                hs_p[:, _idx, :] = hs_recv
                        else:
                            hs_p = hs_recv

                    if cold_skip_enabled and edit_mask_global is not None:
                        edit_idx_in_patch = patch_edit_idx[my_patch]
                        async_step_id = step_i - warmup_steps
                        is_refresh_step = force_refresh or (async_step_id % cold_interval == 0)
                    else:
                        edit_idx_in_patch = None
                        is_refresh_step = True

                    cache.set_kv_refresh_step(is_refresh_step)
                    hs_p, _ehs_unused = run_local_blocks_cold_skip(
                        transformer, layer_start, layer_end,
                        hs_p, ehs, mask, temb, rope,
                        cache=cache, patch_idx=my_patch,
                        patch_slice=p_slice,
                        edit_idx_in_patch=edit_idx_in_patch,
                        is_refresh_step=is_refresh_step,
                    )

                    if not is_last:
                        if step_is_subset_comm:
                            _idx = patch_edit_idx[my_patch]
                            if _idx.numel() > 0:
                                send_buf = hs_p[:, _idx, :].contiguous()
                            else:
                                send_buf = hs_p[:, :1, :].contiguous()
                        else:
                            send_buf = hs_p.contiguous()
                        send_keepalive.append(send_buf)
                        pending_sends.append(dist.isend(send_buf, dst=rank + 1))
                    else:
                        out = last_rank_project(transformer, hs_p, temb)
                        send_buf = out.contiguous()
                        send_keepalive.append(send_buf)
                        pending_sends.append(dist.isend(send_buf, dst=0))

            for req in pending_sends:
                req.wait()
            if pending_hs is not None:
                pending_hs.wait()
                pending_hs = None

            if is_first and world_size > 1:
                for p_idx in range(num_patches):
                    dist.recv(np_bufs[p_idx], src=world_size - 1)

            set_patched_mode(transformer, False, None)

            cache.commit_pending()

            if is_first:
                noise_pred = torch.zeros(B, lat.shape[1], proj_out_channels,
                                         device=device, dtype=hs_dtype)
                for p_slice, np_p in zip(patches, np_bufs):
                    noise_pred[:, p_slice, :] = np_p
                return noise_pred
            return None

        torch.set_grad_enabled(False)
        edit_mask_global = None
        patch_edit_idx_cache: tuple[list, list] | None = None
        _patch_edit_cache_key = None
        _recv_bufs_cache: dict = {}
        _np_bufs_cache: dict = {}
        cold_skip_enabled = (args.detect_method == "velocity_cos"
                            and int(args.asympipe_cold_interval) > 0)
        cold_interval = int(args.asympipe_cold_interval) if cold_skip_enabled else 0

        row_reorder_enabled = bool(args.row_reorder)
        if row_reorder_enabled and args.detect_method != "velocity_cos":
            raise SystemExit("--row-reorder requires --detect-method velocity_cos "
                             "(we need an edit mask to drive the reorder).")
        row_reorder_active = False
        reorg_token_order = None
        restore_token_order = None
        patch_slices_reorged = None
        if prompt_embeds_mask is not None:
            txt_seq_lens_fixed = prompt_embeds_mask.sum(dim=1).tolist()
        else:
            txt_seq_lens_fixed = [prompt_embeds.shape[1]] * prompt_embeds.shape[0]
        if do_true_cfg:
            if neg_embeds_mask is not None:
                neg_txt_seq_lens_fixed = neg_embeds_mask.sum(dim=1).tolist()
            else:
                neg_txt_seq_lens_fixed = [neg_embeds.shape[1]] * neg_embeds.shape[0]
        else:
            neg_txt_seq_lens_fixed = None

        for step_i in range(n_steps):
            t = timesteps[step_i]

            txt_seq_lens = txt_seq_lens_fixed

            is_tail_warmup = (step_i >= n_steps - tail_warmup)
            is_middle_full_sync = (step_i in middle_full_steps)
            is_warmup_phase = (step_i < warmup_steps) or is_tail_warmup or is_middle_full_sync

            if (row_reorder_active and is_warmup_phase
                    and (is_middle_full_sync or is_tail_warmup)
                    and restore_token_order is not None):
                latents = latents[:, restore_token_order, :].contiguous()
                for branch in branches:
                    branch.permute_generated(restore_token_order)
                if edit_mask_global is not None:
                    edit_mask_global = edit_mask_global[restore_token_order]
                patch_slices = derive_patch_rows(latents_img_seq_len,
                                                  img_h_tokens, img_w_tokens,
                                                  num_patches)
                patch_edit_idx_cache = None
                _patch_edit_cache_key = None
                _recv_bufs_cache.clear()
                _np_bufs_cache.clear()
                row_reorder_active = False
                if is_first:
                    pass


            if is_warmup_phase:
                noise_pred = one_sync_forward(latents, prompt_embeds, prompt_embeds_mask,
                                              txt_seq_lens, t, txt_seq_len_cond, cache=kv_cache)
                if do_true_cfg:
                    neg_txt_seq_lens = neg_txt_seq_lens_fixed
                    neg_noise_pred = one_sync_forward(latents, neg_embeds, neg_embeds_mask,
                                                       neg_txt_seq_lens, t, txt_seq_len_neg, cache=neg_cache)
                    if is_first:
                        noise_pred = combine_cfg(noise_pred, neg_noise_pred, args.cfg)

                if is_first:
                    if (args.detect_method == "velocity_cos"
                        and step_i == int(args.detect_step)):
                        cond_hw = None
                        if image_latents is not None and img_shapes and len(img_shapes[0]) > 1:
                            _cond_shape = img_shapes[0][1]
                            cond_hw = (int(_cond_shape[1]), int(_cond_shape[2]))
                        sig = compute_velocity_cos_signal(
                            noise_pred, latents, image_latents,
                            gen_hw=(img_h_tokens, img_w_tokens), cond_hw=cond_hw,
                        )
                        if args.cos_thresh is not None:
                            thr = float(args.cos_thresh)
                            thr_src = f"explicit={thr:.4f}"
                        else:
                            thr = _otsu_threshold(sig)
                            thr_src = f"Otsu={thr:.4f}"
                        _edit_mask_cpu = (sig < thr)
                        n_edit = int(_edit_mask_cpu.sum().item())
                        n_total = int(sig.numel())
                        if args.detect_save is not None:
                            save_detection_mask(
                                sig, img_h_tokens, img_w_tokens,
                                args.detect_save, height, width, thr,
                                n_edit, n_total,
                            )

                    latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0].to(dtype)
                dist.broadcast(latents, src=0)

                for branch in branches:
                    branch.invalidate_partials()

                if (args.detect_method == "velocity_cos"
                    and step_i == int(args.detect_step)):
                    _em_tensor = torch.empty(
                        latents_img_seq_len, device=device, dtype=torch.uint8,
                    )
                    if is_first:
                        _em_tensor.copy_(_edit_mask_cpu.to(torch.uint8).to(device))
                    dist.broadcast(_em_tensor, src=0)
                    edit_mask_global = _em_tensor.to(torch.bool)
                    patch_edit_idx_cache = None

                    if row_reorder_enabled:
                        reorg_token_order, restore_token_order, patch_slices_reorged, \
                            patch_rows_info = build_row_reorder_indices(
                                edit_mask_global.to(device), img_h_tokens, img_w_tokens,
                                num_patches, device,
                                mode=args.row_reorder_mode,
                                row_block_size=args.row_block_size,
                            )
                        patch_edit_idx_cache = None

                        if is_first:
                            _em_t = edit_mask_global[reorg_token_order]
                            edit_counts_per_patch = []
                            for i, s in enumerate(patch_slices_reorged):
                                n_edit_p = int(_em_t[s.start:s.stop].sum().item())
                                n_total_p = s.stop - s.start
                                edit_counts_per_patch.append(n_edit_p)
                            _lo = min(edit_counts_per_patch)
                            _hi = max(edit_counts_per_patch)
                            _mean = sum(edit_counts_per_patch) / len(edit_counts_per_patch)

                if is_first:
                    print(f"[step] {step_i + 1}/{n_steps}", flush=True)

            else:
                if (row_reorder_enabled and not row_reorder_active
                    and reorg_token_order is not None):
                    for branch in branches:
                        branch.permute_generated(reorg_token_order)
                    latents = latents[:, reorg_token_order, :].contiguous()
                    if edit_mask_global is not None:
                        edit_mask_global = edit_mask_global[reorg_token_order]
                    patch_slices = patch_slices_reorged
                    patch_edit_idx_cache = None
                    _patch_edit_cache_key = None
                    row_reorder_active = True
                    if is_first:
                        pass

                noise_pred = one_async_forward(
                    latents, prompt_embeds, prompt_embeds_mask,
                    txt_seq_lens, t, txt_seq_len_cond, patch_slices,
                    cache=kv_cache, step_i=step_i,
                )
                if do_true_cfg:
                    neg_txt_seq_lens = neg_txt_seq_lens_fixed
                    neg_noise_pred = one_async_forward(
                        latents, neg_embeds, neg_embeds_mask,
                        neg_txt_seq_lens, t, txt_seq_len_neg, patch_slices,
                        cache=neg_cache, step_i=step_i,
                    )
                    if is_first:
                        noise_pred = combine_cfg(noise_pred, neg_noise_pred, args.cfg)
                if is_first:
                    latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0].to(dtype)
                dist.broadcast(latents, src=0)

                if is_first:
                    print(f"[step] {step_i + 1}/{n_steps}", flush=True)

        if is_first:
            if row_reorder_active and restore_token_order is not None:
                latents = latents[:, restore_token_order, :].contiguous()
            latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
            latents = latents.to(pipe.vae.dtype)
            latents_mean = (
                torch.tensor(pipe.vae.config.latents_mean)
                .view(1, pipe.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(
                1, pipe.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
            latents = latents / latents_std + latents_mean
            image = pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = pipe.image_processor.postprocess(image, output_type="pil")[0]
        elapsed = finish_inference(started, device)
        if is_first:
            print(f"[AsymPipe] End-to-end: {elapsed:.3f}s")
        return (image if is_first else None), elapsed

    def _manifest_rows(path: str):
        rows = []
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            for parts in reader:
                if not parts:
                    continue
                if len(parts) < 10:
                    raise RuntimeError(f"manifest row has {len(parts)} fields, expected >=10: {parts}")
                order, ds_idx, en_pos, task_type, key, image_path, save_path, w, h, prompt_b64 = parts[:10]
                rows.append({
                    "order": int(order),
                    "ds_idx": ds_idx,
                    "en_pos": en_pos,
                    "task_type": task_type,
                    "key": key,
                    "image": image_path,
                    "save": save_path,
                    "width": int(w),
                    "height": int(h),
                    "prompt": base64.b64decode(prompt_b64.encode('ascii')).decode('utf-8'),
                })
        return rows

    if args.manifest:
        rows = _manifest_rows(args.manifest)
        if is_first:
            if args.bench_csv:
                Path(args.bench_csv).parent.mkdir(parents=True, exist_ok=True)
                with open(args.bench_csv, 'w', newline='') as f:
                    csv.writer(f).writerow([
                        'order', 'ds_index', 'en_pos', 'key', 'task_type',
                        'width', 'height',
                        'infer_s',
                        'save_s',
                        'status', 'save',
                        'is_warmup',
                    ])

        n_timed = 0
        for row in rows:
            if args.continue_existing:
                skip = torch.tensor([is_first and Path(row["save"]).exists()],
                                    device=device, dtype=torch.uint8)
                dist.broadcast(skip, src=0)
            if args.continue_existing and skip.item():
                if is_first:
                    if args.bench_csv:
                        with open(args.bench_csv, 'a', newline='') as f:
                            csv.writer(f).writerow([
                                row['order'], row['ds_idx'], row['en_pos'], row['key'], row['task_type'],
                                row['width'], row['height'],
                                0.0, 0.0, 'skip', row['save'], 0,
                            ])
                continue
            args.image = row["image"]
            args.prompt = row["prompt"]
            args.save = row["save"]
            args.width = row["width"]
            args.height = row["height"]
            if args.detect_save is not None:
                args.detect_save = str(Path(row["save"]).with_name(Path(row["save"]).stem + "_mask.png"))
            if is_first:
                pass

            status = 'ok'
            image_out = None
            infer_s = 0.0
            try:
                image_out, infer_s = _run_current_args()
            except Exception:
                status = 'fail'
                raise
            finally:
                is_warmup = 1 if n_timed == 0 else 0

                save_s = 0.0
                if is_first and status == 'ok' and image_out is not None:
                    t_sv = time.perf_counter()
                    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                    image_out.save(args.save)
                    save_s = time.perf_counter() - t_sv

                if is_first and args.bench_csv:
                    with open(args.bench_csv, 'a', newline='') as f:
                        csv.writer(f).writerow([
                            row['order'], row['ds_idx'], row['en_pos'], row['key'], row['task_type'],
                            row['width'], row['height'],
                            f"{infer_s:.4f}", f"{save_s:.4f}",
                            status, row['save'], is_warmup,
                        ])

                n_timed += 1
        if is_first:
            pass
    else:
        image, _ = _run_current_args()
        if is_first:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            image.save(args.save)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
