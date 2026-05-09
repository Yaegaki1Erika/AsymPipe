"""Two-zone attention forward wrappers.

Two zones: ``edit`` (token indices from the detector) and ``nonedit`` (the
rest).  Per-step behaviour depends on ``compute_case``:

    "all"  -- every token traverses every decoder layer; both
              ``layer_output_cache`` and the KV cache are refreshed.
              Used at warmup, for periodic non-edit refresh steps and
              for the trailing ``last_full_steps`` steps.
    "edit" -- only edit (and special) tokens traverse the layers; non-edit
              tokens reuse the cached output of the previous full step.

This module only provides the forward wrappers; partitioning and per-step
scheduling live in the caller.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch


class FrozenKVCacheView:
    """Read-only K/V view used by AsymPipe edit-only steps.

    The wrapped attention layer still computes fresh Q/K/V from the edit-token
    hidden states, but when it calls `past_key_value.update(...)`, this view
    discards the fresh K/V and returns the K/V snapshot captured at the last
    full-refresh step. Thus all keys/values inside one attention map share the
    same timestamp while edit queries remain fresh.
    """

    def __init__(self, frozen_k, frozen_v, backing_cache=None):
        self._fk = frozen_k
        self._fv = frozen_v
        self._backing = backing_cache

    def _get_frozen(self, key_states, value_states, layer_idx):
        fk = self._fk.get(layer_idx) if self._fk is not None else None
        fv = self._fv.get(layer_idx) if self._fv is not None else None
        if fk is None or fv is None:
            return None, None
        if fk.device != key_states.device:
            fk = fk.to(key_states.device)
            fv = fv.to(value_states.device)
            self._fk[layer_idx] = fk
            self._fv[layer_idx] = fv
        if fk.dtype != key_states.dtype:
            fk = fk.to(key_states.dtype)
            fv = fv.to(value_states.dtype)
        return fk, fv

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        fk, fv = self._get_frozen(key_states, value_states, layer_idx)
        if fk is None or fv is None:
            return key_states, value_states
        return fk, fv

    def __getattr__(self, name):
        backing = object.__getattribute__(self, "_backing")
        if backing is None:
            raise AttributeError(name)
        return getattr(backing, name)


class WriteThroughFrozenKVCacheView(FrozenKVCacheView):
    """Read step-start K/V snapshot for this attention, splice the current
    patch's fresh K/V into it, and commit fresh K/V to the backing cache.

    This matches Qwen's "end-of-step commit" semantics (see
    ``run_qwen_asympipe_multi.py::AsymPipeQwenAttnProcessor``):

      * All patches in the current denoising step share the same K/V
        snapshot captured at step start (stored in ``_fk`` / ``_fv``).
      * When a patch calls ``update(fresh_K, fresh_V, cache_position=pos)``:

          1.  ``backing.update(...)`` runs as usual so the fresh K/V is
              written into the real ``HunyuanStaticCache`` — the NEXT
              denoising step will see a fully-refreshed snapshot.
          2.  We return ``(snapshot ∪ fresh@pos)`` — i.e. the step-start
              snapshot with *only the current patch's rows* overwritten by
              the fresh K/V that was just computed.

    Why this matters:

      The previous implementation returned the bare snapshot, which meant
      the current patch's Q attended to its OWN key from the previous
      denoising step. That is a Q/K time-stamp mismatch the pretrained
      model never saw during training, and it blurs the output.  Splicing
      the fresh K/V at ``cache_position`` restores the Q/K time-alignment
      for the current patch while still preserving inter-patch isolation
      (other patches in the same step see the snapshot only).
    """

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        backing = object.__getattribute__(self, "_backing")
        if backing is not None:
            backing.update(key_states, value_states, layer_idx, cache_kwargs)

        fk, fv = self._get_frozen(key_states, value_states, layer_idx)
        if fk is None or fv is None:
            return key_states, value_states

        pos = None
        if cache_kwargs is not None:
            pos = cache_kwargs.get("cache_position")
        if pos is None:
            return fk, fv

        fk_out = fk.clone()
        fv_out = fv.clone()

        if key_states.dtype != fk_out.dtype:
            key_states = key_states.to(fk_out.dtype)
        if value_states.dtype != fv_out.dtype:
            value_states = value_states.to(fv_out.dtype)

        if pos.dim() == 1:
            fk_out.index_copy_(2, pos, key_states)
            fv_out.index_copy_(2, pos, value_states)
        else:
            assert pos.dim() == 2, f"unexpected cache_position shape {pos.shape}"
            for b in range(pos.size(0)):
                fk_out[b].index_copy_(1, pos[b], key_states[b])
                fv_out[b].index_copy_(1, pos[b], value_states[b])

        return fk_out, fv_out


def forward_local_layers(
    model,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    past_key_values,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layer_start: int,
    layer_end: int,
    mode: str = "gen_image",
    first_step: bool = False,
    use_cache: bool = False,
    erbsa_patch_tok_range=None,
) -> torch.Tensor:
    """Plain full-patch forward through [layer_start, layer_end)."""
    try:
        for idx in range(layer_start, layer_end):
            att = model.model.layers[idx].self_attn
            att._erbsa_patch_tok_range = erbsa_patch_tok_range
            att._erbsa_q_subset_kind = None
            att._erbsa_q_subset_len = None
            att._spa_patch_idx = None
    except Exception:
        pass

    for idx in range(layer_start, layer_end):
        layer = model.model.layers[idx]
        out = layer(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_values,
            output_attentions=False,
            use_cache=use_cache,
            custom_pos_emb=(cos, sin),
            mode=mode,
            first_step=first_step,
        )
        hidden_states = out[0]
    return hidden_states


def forward_local_layers_asympipe(
    model,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    past_key_values,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layer_start: int,
    layer_end: int,
    patch_idx: int,
    compute_idx: torch.Tensor,
    layer_output_cache: Dict[int, List[Optional[torch.Tensor]]],
    cos_compute: Optional[torch.Tensor] = None,
    sin_compute: Optional[torch.Tensor] = None,
    pos_ids_compute: Optional[torch.Tensor] = None,
    am_compute: Optional[torch.Tensor] = None,
    erbsa_patch_tok_range=None,
    freeze_kv_on_edit: bool = False,
    frozen_kv_k: Optional[Dict[int, torch.Tensor]] = None,
    frozen_kv_v: Optional[Dict[int, torch.Tensor]] = None,
    read_kv_from_snapshot: bool = False,
    hidden_states_is_compute_subset: bool = False,
) -> torch.Tensor:
    """Two-zone forward through [layer_start, layer_end) with optional
    "edit-only" computation plus nonedit output reuse.

    Args:
        compute_idx         : 1-D LongTensor of token positions within this
                              patch's Q sequence that must be recomputed this
                              step. Special tokens should already be included
                              by the caller. If this list equals the full patch
                              (i.e. compute_case == "all"), fall through to the
                              full path and populate the cache.
        layer_output_cache  : dict[layer_idx] -> list of per-patch cached output
                              tensors, pre-sized by the caller.
        cos_compute/sin_compute/pos_ids_compute/am_compute: precomputed subsets
                              matching ``compute_idx``.
    """
    try:
        for idx in range(layer_start, layer_end):
            att = model.model.layers[idx].self_attn
            att._erbsa_patch_tok_range = erbsa_patch_tok_range
            att._erbsa_q_subset_kind = None
            att._erbsa_q_subset_len = None
            att._spa_patch_idx = int(patch_idx)
    except Exception:
        pass

    has_cache = (layer_output_cache[layer_start][patch_idx] is not None)

    if not has_cache or compute_idx is None:
        pkv_for_full = past_key_values
        if read_kv_from_snapshot:
            pkv_for_full = WriteThroughFrozenKVCacheView(
                frozen_kv_k, frozen_kv_v, backing_cache=past_key_values)
        for idx in range(layer_start, layer_end):
            layer = model.model.layers[idx]
            out = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=pkv_for_full,
                output_attentions=False,
                use_cache=True,
                custom_pos_emb=(cos, sin),
                mode="gen_image",
                first_step=False,
            )
            hidden_states = out[0]
            layer_output_cache[idx][patch_idx] = hidden_states.data
        return hidden_states

    ci = compute_idx
    if hidden_states_is_compute_subset and hidden_states.shape[1] != ci.numel():
        raise RuntimeError(
            "compact edit hidden_states length does not match compute_idx: "
            f"{hidden_states.shape[1]} vs {ci.numel()}")
    pkv_for_edit = past_key_values
    if read_kv_from_snapshot:
        pkv_for_edit = WriteThroughFrozenKVCacheView(
            frozen_kv_k, frozen_kv_v, backing_cache=past_key_values)
    elif freeze_kv_on_edit:
        pkv_for_edit = FrozenKVCacheView(
            frozen_kv_k, frozen_kv_v, backing_cache=past_key_values)
    for idx in range(layer_start, layer_end):
        layer = model.model.layers[idx]
        if hidden_states_is_compute_subset and idx == layer_start:
            hs_subset = hidden_states
        else:
            hs_subset = hidden_states[:, ci, :]
        out = layer(
            hs_subset,
            attention_mask=am_compute,
            position_ids=pos_ids_compute,
            past_key_value=pkv_for_edit,
            output_attentions=False,
            use_cache=True,
            custom_pos_emb=(cos_compute, sin_compute),
            mode="gen_image",
            first_step=False,
        )
        cached = layer_output_cache[idx][patch_idx]
        cached[:, ci, :] = out[0]
        hidden_states = cached
        layer_output_cache[idx][patch_idx] = hidden_states.data

    return hidden_states
