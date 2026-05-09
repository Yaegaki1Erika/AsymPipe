#!/usr/bin/env python3
"""Multi-GPU runner for HunyuanImage-3 with AsymPipe."""
from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from itertools import accumulate
from pathlib import Path
from typing import List, Optional

_THIS_FILE = Path(__file__).resolve()
_ASYMPIPE_PKG = _THIS_FILE.parent.parent / "asympipe"
_BACKENDS = _ASYMPIPE_PKG / "backends"
for _p in (str(_BACKENDS), str(_ASYMPIPE_PKG)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.distributed as dist
import torch.nn.functional as F



def parse_args():
    p = argparse.ArgumentParser("AsymPipe Multi-GPU")
    p.add_argument("--prompt", type=str, default=None,
                   help="Edit instruction.")
    p.add_argument("--image", type=str, default=None)
    p.add_argument("--model-id", type=str, default="${HY_MODEL_PATH}")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reproduce", action="store_true",
                   help="Enable deterministic execution settings.")
    p.add_argument("--keep-latents-fp32", "--fp32-latents",
                   dest="keep_latents_fp32", action="store_true",
                   help="Keep scheduler-updated latents in float32 instead of "
                        "casting them back to bfloat16 after each step.")
    p.add_argument("--diff-infer-steps", type=int, default=50)
    p.add_argument("--image-size", type=str, default="1024x1024")
    p.add_argument("--save", type=str, default="./outputs/asympipe.png")
    p.add_argument("--moe-impl", type=str, default="eager")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--use-system-prompt", type=str, default="en_unified")
    p.add_argument("--bot-task", type=str, default="image")
    p.add_argument("--verbose", type=int, default=2)
    p.add_argument("--infer-align-image-size", action="store_true", default=True)
    p.add_argument("--asympipe-num-patches", type=int, default=None)
    p.add_argument("--asympipe-warmup", type=int, default=4)
    p.add_argument("--last-full-steps", type=int, default=1)
    p.add_argument("--middle-full-sync", action="store_true")
    p.add_argument("--cos-thresh", type=float, default=0.91)
    p.add_argument("--detect-step-b", type=int, default=4)
    p.add_argument("--detect-mask-out", type=str, default=None,
                   help="If set, save the detected edit mask as a B/W image.")
    p.add_argument("--regione-mask-postprocess", action="store_true")
    p.add_argument("--nonedit-interval", type=int, default=5)
    p.add_argument("--freeze-kv-on-edit", action="store_true")
    p.add_argument("--kv-read-prev-step", action="store_true")
    p.add_argument("--compact-edit-transfer", action="store_true", default=True)
    p.add_argument("--use-spa", action="store_true", default=True)
    p.add_argument("--spa-text-interval", type=int, default=50)
    p.add_argument("--spa-cond-edit-interval", type=int, default=20)
    p.add_argument("--spa-cond-nonedit-interval", type=int, default=20)
    p.add_argument("--spa-special-interval", type=int, default=50)
    p.add_argument("--spa-gen-edit-interval", type=int, default=1)
    p.add_argument("--spa-gen-nonedit-interval", type=int, default=1)
    p.add_argument("--spa-q-chunk", type=int, default=1024)
    re = p.add_mutually_exclusive_group()
    re.add_argument("--row-reorder", dest="row_reorder", action="store_true",
                    default=True)
    re.add_argument("--no-row-reorder", dest="row_reorder",
                    action="store_false")
    p.add_argument("--unetup-gather", action="store_true", default=True)

    p.add_argument("--dataset-path", type=str, default=None,
                   help="Path to a dataset directory for batch processing.")
    p.add_argument("--language", type=str, default="en",
                   choices=["en", "cn", "all"])
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--task-types", type=str, default=None)
    p.add_argument("--stratify", action="store_true", default=False)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--bench-output-dir", type=str, default=None)
    p.add_argument("--bench-warmup-samples", type=int, default=1)
    p.add_argument("--bench-skip-existing", action="store_true")
    return p.parse_args()


_DIST_INITED = False
_MODEL_CACHE = None


def set_reproducibility(enable, global_seed=None, benchmark=None):
    """Configure deterministic execution settings."""
    if enable:
        import random
        import numpy as np
        random.seed(global_seed)
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
        os.environ["CUBLAS_WORKSPAE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = (not enable) if benchmark is None else benchmark
    torch.backends.cudnn.deterministic = enable
    torch.use_deterministic_algorithms(enable)


def _regione_create_kernel(kernel_size=3, kernel_type="square"):
    if kernel_type == "square":
        return torch.ones(1, 1, kernel_size, kernel_size)
    if kernel_type == "cross":
        kernel = torch.zeros(1, 1, kernel_size, kernel_size)
        mid = kernel_size // 2
        kernel[0, 0, mid, :] = 1
        kernel[0, 0, :, mid] = 1
        return kernel
    raise ValueError("kernel_type must be 'square' or 'cross'")


def _regione_morphological_erosion(image, kernel):
    if image.dim() == 2:
        image = image.unsqueeze(0).unsqueeze(0)
    kernel_size = kernel.shape[-1]
    conv_result = F.conv2d(image.float(), kernel.float().to(image), padding=kernel_size // 2)
    return (conv_result == kernel.float().sum()).float().squeeze()


def _regione_morphological_dilation(image, kernel):
    if image.dim() == 2:
        image = image.unsqueeze(0).unsqueeze(0)
    kernel_size = kernel.shape[-1]
    conv_result = F.conv2d(image.float(), kernel.float().to(image), padding=kernel_size // 2)
    return (conv_result > 0).float().squeeze()


def regione_remove_scattered_points(mask_2d):
    """RegionE mask post-process: 3x3 cross erosion then 5x5 square dilation."""
    erosion_kernel = _regione_create_kernel(3, "cross").to(mask_2d)
    dilation_kernel = _regione_create_kernel(5, "square").to(mask_2d)
    eroded = _regione_morphological_erosion(mask_2d, erosion_kernel)
    return _regione_morphological_dilation(eroded, dilation_kernel).bool()



class AsymPipeSPACache:
    def __init__(self, warmup_steps: int, nonedit_interval: int, num_steps: int):
        self.warmup_steps = int(warmup_steps)
        self.nonedit_interval = int(nonedit_interval)
        self.num_steps = int(num_steps)
        self.current_step = 0
        self.current_step_type = "full"
        self._detection_done = False
        self._detect_lat_hw = None
        self.hot_mask = None
        self.warm_mask = None
        self._spa_mode = False
        self._spa_cached_idx = None
        self._n_special_tokens = 1

    def get_step_type(self, step_idx: int) -> str:
        return self.current_step_type

    def set_step(self, step_idx: int, step_type: str):
        self.current_step = int(step_idx)
        self.current_step_type = str(step_type)

    def attach_detection(self, edit_mask_flat: torch.Tensor, detect_hw):
        edit_mask = edit_mask_flat.detach().to(torch.bool).flatten().cpu()
        self.hot_mask = edit_mask
        self.warm_mask = torch.zeros_like(edit_mask, dtype=torch.bool)
        self._detect_lat_hw = (int(detect_hw[0]), int(detect_hw[1]))
        self._detection_done = True
        self._spa_cached_idx = None



class RecvQueue:
    def __init__(self, buffers, src_rank):
        self.buffers = buffers
        self.src_rank = src_rank
        self.queue = []
        self.pending = None

    def add_task(self, buf_idx):
        self.queue.append(buf_idx)

    def recv_next(self):
        if self.pending is not None:
            self.pending.wait()
            self.pending = None
        if len(self.queue) == 0:
            return
        idx = self.queue.pop(0)
        self.pending = dist.irecv(self.buffers[idx], src=self.src_rank)

    def get_data(self, idx):
        if self.pending is not None:
            self.pending.wait()
            self.pending = None
        return self.buffers[idx]



def build_row_reorder(edit_mask_2d: torch.Tensor, num_patches: int,
                     forced_patch_heights: List[int]):
    """Return (reorg_row_order, restore_row_order, patch_row_assignments).
    Reorder rows so each patch carries a roughly-equal share of edit tokens,
    keeping the forced heights (so the communication buffers don't need to
    change)."""
    H, W = edit_mask_2d.shape
    assert sum(forced_patch_heights) == H
    device = edit_mask_2d.device
    row_edit_ratio = edit_mask_2d.float().mean(dim=1)
    sorted_rows = row_edit_ratio.argsort()
    patch_rows: List[List[int]] = [[] for _ in range(num_patches)]
    capacities = list(forced_patch_heights)

    for row_idx in reversed(sorted_rows.tolist()):
        best_p, best_cap, best_load = -1, -1, float("inf")
        for p in range(num_patches):
            if capacities[p] > 0:
                load = sum(row_edit_ratio[r].item() for r in patch_rows[p])
                if (capacities[p] > best_cap
                        or (capacities[p] == best_cap and load < best_load)):
                    best_p, best_cap, best_load = p, capacities[p], load
        patch_rows[best_p].append(row_idx)
        capacities[best_p] -= 1

    for p in range(num_patches):
        patch_rows[p].sort()

    reorg_list: List[int] = []
    for p in range(num_patches):
        reorg_list.extend(patch_rows[p])
    reorg_row_order = torch.tensor(reorg_list, dtype=torch.long, device=device)
    restore_row_order = torch.zeros(H, dtype=torch.long, device=device)
    for new_pos, orig_row in enumerate(reorg_list):
        restore_row_order[orig_row] = new_pos
    return reorg_row_order, restore_row_order, patch_rows



def input_layers_forward(model, images, timesteps, image_mask, cond_vae_images,
                         cond_timesteps, cond_vae_image_mask,
                         rope_image_info, position_ids, model_kwargs,
                         first_step, device, precomputed_cos_sin=None):
    """Rank 0 only: tokenize latent → hidden_states + compute RoPE."""
    input_ids = model_kwargs.get('input_ids', None)

    if precomputed_cos_sin is not None:
        cos, sin = precomputed_cos_sin
    else:
        seqlen = model.config.max_position_embeddings
        cos, sin = model.cached_rope(seqlen, device, rope_image_info=rope_image_info,
                                     position_ids=position_ids)

    if input_ids is not None:
        hidden_states = model.model.wte(input_ids)
    else:
        hidden_states = None

    model_dtype = next(model.patch_embed.parameters()).dtype
    if images is not None and isinstance(images, torch.Tensor):
        images = images.to(dtype=model_dtype)

    if images is not None:
        cfg_distilled = getattr(model.config, 'cfg_distilled', False)
        if cfg_distilled and input_ids is None:
            guidance = model_kwargs.get('guidance', None)
            timesteps_r = model_kwargs.get('timesteps_r', None)
            hidden_states = model.instantiate_vae_image_tokens(
                hidden_states, timesteps, images, image_mask, guidance, timesteps_r)
        else:
            hidden_states = model.instantiate_vae_image_tokens(
                hidden_states, timesteps, images, image_mask)

    if cond_vae_images is not None:
        hidden_states = model.instantiate_vae_image_tokens(
            hidden_states, cond_timesteps, cond_vae_images, cond_vae_image_mask)

    cond_vit_images = model_kwargs.get('cond_vit_images', None)
    if cond_vit_images is not None:
        if isinstance(cond_vit_images, list):
            cond_vit_images = [v.to(device) if isinstance(v, torch.Tensor) else v
                                for v in cond_vit_images]
        elif isinstance(cond_vit_images, torch.Tensor):
            cond_vit_images = cond_vit_images.to(device)
        cvk = model_kwargs.get('cond_vit_image_kwargs', None)
        if cvk is not None:
            for k in list(cvk.keys()):
                v = cvk[k]
                if isinstance(v, torch.Tensor):
                    cvk[k] = v.to(device)
                elif isinstance(v, list):
                    cvk[k] = [x.to(device) if isinstance(x, torch.Tensor) else x for x in v]
        cond_vit_image_mask = model_kwargs.get('cond_vit_image_mask')
        if isinstance(cond_vit_image_mask, torch.Tensor):
            cond_vit_image_mask = cond_vit_image_mask.to(device)
        hidden_states = model.instantiate_vit_image_tokens(
            hidden_states, cond_vit_images, cond_vit_image_mask, cvk)

    timesteps_index = model_kwargs.get('timesteps_index', None)
    if timesteps_index is not None:
        hidden_states = model.instantiate_continuous_tokens(
            hidden_states, timesteps, timesteps_index)
    guidance_index = model_kwargs.get('guidance_index', None)
    if guidance_index is not None:
        hidden_states = model.instantiate_guidance_tokens(
            hidden_states, model_kwargs.get('guidance'), guidance_index)
    timesteps_r_index = model_kwargs.get('timesteps_r_index', None)
    if timesteps_r_index is not None:
        hidden_states = model.instantiate_timestep_r_tokens(
            hidden_states, model_kwargs.get('timesteps_r'), timesteps_r_index)
    cond_timesteps_index = model_kwargs.get('cond_timesteps_index', None)
    if cond_timesteps_index is not None:
        hidden_states = model.instantiate_continuous_tokens(
            hidden_states, cond_timesteps, cond_timesteps_index)

    return hidden_states, cos, sin


def output_layers_forward(model, hidden_states, timesteps, token_h, token_w,
                          num_special_tokens, image_mask, first_step):
    """Last rank only: UNetUp → diffusion prediction."""
    return model.ragged_final_layer(hidden_states, image_mask, timesteps,
                                    token_h, token_w, first_step)



def run_one(args):
    """Run a SINGLE AsymPipe image-generation pass.

    Safe to call repeatedly in the same process: the first call does
    ``dist.init`` + loads+shards the model; subsequent calls reuse the
    cached state from ``_MODEL_CACHE``.  Returns a dict of per-sample
    stats (rank 0 only).
    """
    global _DIST_INITED, _MODEL_CACHE

    if _MODEL_CACHE is None:
        if args.reproduce:
            set_reproducibility(True, global_seed=args.seed)

        if not _DIST_INITED:
            dist.init_process_group(backend="nccl")
            _DIST_INITED = True
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        args.asympipe_num_patches = args.asympipe_num_patches or world_size
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"

        is_first = (rank == 0)
        is_last = (rank == world_size - 1)

        num_layers = 32
        layers_per_rank = num_layers // world_size
        layer_start = rank * layers_per_rank
        layer_end = min((rank + 1) * layers_per_rank, num_layers)

        if is_first:
            pass

        from hunyuan_image_3 import HunyuanImage3ForCausalMM
        from hunyuan_image_3.asympipe_attn import (
            forward_local_layers, forward_local_layers_asympipe,
        )
        from hunyuan_image_3.vra_detect import VRADetect

        if is_first:
            pass

        def build_rank_device_map():
            dm = {}
            for i in range(num_layers):
                dm[f'model.layers.{i}'] = device if layer_start <= i < layer_end else 'cpu'
            for name in ['model.wte', 'patch_embed', 'time_embed', 'timestep_emb',
                          'vision_model', 'vision_aligner',
                          'guidance_emb', 'timestep_r_emb', 'lm_head',
                          'image_processor']:
                dm[name] = device if is_first else 'cpu'
            dm['vae'] = device if (is_first or is_last) else 'cpu'
            for name in ['final_layer', 'time_embed_2', 'model.ln_f']:
                dm[name] = device if is_last else 'cpu'
            dm['timestep_emb'] = device
            dm['time_embed'] = device
            return dm

        rank_device_map = build_rank_device_map()
        model = HunyuanImage3ForCausalMM.from_pretrained(
            args.model_id, attn_implementation=args.attn_impl,
            torch_dtype="auto",
            device_map=rank_device_map,
            low_cpu_mem_usage=True,
            moe_impl=args.moe_impl, moe_drop_tokens=True,
        )
        model.load_tokenizer(args.model_id)
        model.eval()
        model.cached_rope.config = model.config

        from accelerate.hooks import remove_hook_from_module
        for name, module in model.named_modules():
            remove_hook_from_module(module)

        for i in range(num_layers):
            if i < layer_start or i >= layer_end:
                model.model.layers[i] = torch.nn.Identity()
        if not is_first:
            for name in ['patch_embed', 'vision_model', 'vision_aligner', 'lm_head']:
                if hasattr(model, name):
                    setattr(model, name, None)
            model.model.wte = None
        if not is_last:
            for name in ['final_layer', 'time_embed_2']:
                if hasattr(model, name):
                    setattr(model, name, None)
        if not is_first and not is_last:
            if hasattr(model, 'vae'):
                model.vae = None
        _vae_tiling_env = os.environ.get("VAE_TILING", "1").strip().lower()
        _vae_tiling_on = _vae_tiling_env not in ("0", "false", "off", "no")
        _vae_ref = getattr(model, 'vae', None)
        if _vae_ref is not None and _vae_tiling_on:
            try:
                if hasattr(_vae_ref, 'enable_tiling'):
                    _vae_ref.enable_tiling(True)
                if hasattr(_vae_ref, 'enable_slicing'):
                    _vae_ref.enable_slicing()
                if is_first:
                    pass
            except Exception as _e:
                if is_first:
                    pass
        elif _vae_ref is not None and not _vae_tiling_on:
            try:
                if hasattr(_vae_ref, 'disable_tiling'):
                    _vae_ref.disable_tiling()
                if hasattr(_vae_ref, 'disable_slicing'):
                    _vae_ref.disable_slicing()
            except Exception:
                pass
            if is_first:
                pass
        gc.collect()
        torch.cuda.empty_cache()

        dist.barrier()

        _MODEL_CACHE = dict(
            model=model, rank=rank, world_size=world_size, local_rank=local_rank,
            device=device, is_first=is_first, is_last=is_last,
            num_layers=num_layers, layer_start=layer_start, layer_end=layer_end,
            forward_local_layers=forward_local_layers,
            forward_local_layers_asympipe=forward_local_layers_asympipe,
            VRADetect=VRADetect,
            saved_wte=(model.model.wte if is_first else None),
            saved_vision_model=(getattr(model, "vision_model", None) if is_first else None),
            saved_vision_aligner=(getattr(model, "vision_aligner", None) if is_first else None),
        )
    else:
        _c = _MODEL_CACHE
        model = _c["model"]
        rank = _c["rank"]
        world_size = _c["world_size"]
        local_rank = _c["local_rank"]
        device = _c["device"]
        is_first = _c["is_first"]
        is_last = _c["is_last"]
        num_layers = _c["num_layers"]
        layer_start = _c["layer_start"]
        layer_end = _c["layer_end"]

        try:
            for _L_idx in range(layer_start, layer_end):
                _att = model.model.layers[_L_idx].self_attn
                for _attr in ("_pf_kv_cache", "_asympipe_cache",
                              "_asympipe_cache", "_erbsa_layer_idx",
                              "_erbsa_patch_tok_range",
                              "_erbsa_q_subset_kind", "_erbsa_q_subset_len",
                              "_spa_patch_idx", "_spa_cache_ref", "_spa_cfg",
                              "_spa_cache"):
                    if hasattr(_att, _attr):
                        try:
                            setattr(_att, _attr, None)
                        except Exception:
                            pass
        except Exception:
            pass
        for _attr in ("_asympipe_detection_broadcast_done",
                      "_asympipe_detection_broadcast_done"):
            if hasattr(model, _attr):
                try:
                    delattr(model, _attr)
                except Exception:
                    pass
        if is_first:
            if getattr(model.model, "wte", None) is None and _c.get("saved_wte") is not None:
                model.model.wte = _c["saved_wte"]
            for _name in ("vision_model", "vision_aligner"):
                if getattr(model, _name, None) is None \
                   and _c.get(f"saved_{_name}") is not None:
                    setattr(model, _name, _c[f"saved_{_name}"])
        forward_local_layers = _c["forward_local_layers"]
        forward_local_layers_asympipe = _c["forward_local_layers_asympipe"]
        VRADetect = _c["VRADetect"]
        dist.barrier()

    if is_first:
        image_input = args.image
        if image_input and ',' in image_input:
            image_input = [p.strip() for p in image_input.split(',') if p.strip()]
            if len(image_input) == 1:
                image_input = image_input[0]

        from hunyuan_image_3.system_prompt import get_system_prompt
        use_system_prompt = args.use_system_prompt or getattr(
            model.generation_config, 'use_system_prompt', None)
        bot_task = args.bot_task or getattr(
            model.generation_config, 'bot_task', None)
        system_prompt = get_system_prompt(use_system_prompt, bot_task, None)
        system_prompt = system_prompt.strip() if system_prompt else ""

        model_input_kwargs = model.prepare_model_inputs(
            prompt=args.prompt,
            image=image_input if args.image else None,
            mode="gen_image",
            system_prompt=system_prompt,
            bot_task=bot_task,
            image_size=args.image_size,
            seed=args.seed,
            infer_align_image_size=args.infer_align_image_size,
        )

    dist.barrier()

    if is_first or is_last:
        from hunyuan_image_3.hunyuan_image_3_pipeline import FlowMatchDiscreteScheduler
        scheduler = FlowMatchDiscreteScheduler(
            shift=model.generation_config.flow_shift, reverse=True, solver="euler")
        scheduler.set_timesteps(args.diff_infer_steps, device=device)
        timesteps = scheduler.timesteps

    if is_first:
        ts_tensor = timesteps.to(device)
        num_steps = torch.tensor([len(timesteps)], device=device)
    else:
        num_steps = torch.tensor([0], device=device)
    dist.broadcast(num_steps, src=0)
    n_steps = num_steps.item()
    if not is_first:
        ts_tensor = torch.zeros(n_steps, device=device)
    dist.broadcast(ts_tensor, src=0)
    if not is_first:
        timesteps = ts_tensor

    if is_first:
        gen_info = model_input_kwargs['batch_gen_image_info']
        image_h, image_w = gen_info[0].image_height, gen_info[0].image_width
        vae_down = model.config.vae_downsample_factor
        if isinstance(vae_down, (list, tuple)):
            vae_down_h, vae_down_w = vae_down[0], vae_down[1]
        else:
            vae_down_h = vae_down_w = vae_down
        latent_h = image_h // vae_down_h
        latent_w = image_w // vae_down_w
        latent_channels = model.config.vae['latent_channels']
        generator = model_input_kwargs.get('generator', None)
        latents = torch.randn(1, latent_channels, latent_h, latent_w,
                              device=device, dtype=torch.bfloat16,
                              generator=generator[0] if generator else None)
        mk = model_input_kwargs
        model.num_image_tokens = gen_info[0].image_token_length
        model.num_special_tokens = (
            (1 if gen_info[0].add_timestep_token else 0) +
            (1 if gen_info[0].add_guidance_token else 0) +
            (1 if gen_info[0].add_timestep_r_token else 0))

    if is_first:
        guidance_scale = model.generation_config.diff_guidance_scale
        gen_token_h = gen_info[0].token_height
        gen_token_w = gen_info[0].token_width
        shape_info = torch.tensor([
            latent_h, latent_w, latent_channels,
            model.num_special_tokens or 1,
            gen_token_h, gen_token_w,
            int(guidance_scale * 1000),
            gen_token_h * gen_token_w,
        ], device=device, dtype=torch.long)
    else:
        shape_info = torch.zeros(8, dtype=torch.long, device=device)
    dist.broadcast(shape_info, src=0)

    latent_h_all = shape_info[0].item()
    latent_w_all = shape_info[1].item()
    n_special = shape_info[3].item()
    token_h_all = shape_info[4].item()
    token_w_all = shape_info[5].item()
    guidance_scale = shape_info[6].item() / 1000.0
    n_image_tokens = shape_info[7].item()
    model.num_special_tokens = n_special
    hidden_dim = model.config.hidden_size
    patch_size = model.config.patch_size
    latent_feedback_dtype = torch.float32 if args.keep_latents_fp32 else torch.bfloat16

    num_patches = args.asympipe_num_patches or world_size
    args.asympipe_num_patches = num_patches
    base_patch_h = math.ceil(latent_h_all / num_patches)
    base_patch_h = math.ceil(base_patch_h / patch_size) * patch_size
    patches_height_list = []
    remaining = latent_h_all
    for _ in range(num_patches):
        ph = min(base_patch_h, remaining)
        if ph <= 0:
            break
        patches_height_list.append(ph)
        remaining -= ph
    actual_num_patches = len(patches_height_list)
    if actual_num_patches != num_patches:
        if is_first:
            pass
        num_patches = actual_num_patches

    tokens_per_patch = [(ph // patch_size) * token_w_all for ph in patches_height_list]
    if is_first:
        pass

    np_tensor = torch.tensor([num_patches], device=device, dtype=torch.long)
    dist.broadcast(np_tensor, src=0)
    num_patches = np_tensor.item()

    ph_data = torch.zeros(num_patches * 2 + 1, dtype=torch.long, device=device)
    if is_first:
        ph_data[:num_patches] = torch.tensor(patches_height_list, device=device)
        ph_data[num_patches:2*num_patches] = torch.tensor(tokens_per_patch, device=device)
        ph_data[-1] = num_patches
    dist.broadcast(ph_data, src=0)
    patches_height_list = ph_data[:num_patches].tolist()
    tokens_per_patch = ph_data[num_patches:2*num_patches].tolist()

    if is_last and not is_first:
        latent_recv = torch.zeros(1, shape_info[2].item(), latent_h_all, latent_w_all,
                                   dtype=torch.bfloat16, device=device)

    if is_first:
        rope_info = mk.get('rope_image_info', None)
        pos_ids = mk.get('position_ids', None)
        if pos_ids is not None:
            pos_ids = pos_ids.to(device)
    else:
        rope_info = None
        pos_ids = None

    rope_info_list = [rope_info]
    dist.broadcast_object_list(rope_info_list, src=0)
    rope_info = rope_info_list[0]

    if is_first:
        pos_ids_shape = torch.tensor(list(pos_ids.shape), device=device)
    else:
        pos_ids_shape = torch.zeros(2, dtype=torch.long, device=device)
    dist.broadcast(pos_ids_shape, src=0)
    if not is_first:
        pos_ids = torch.zeros(*pos_ids_shape.tolist(), dtype=torch.long, device=device)
    pos_ids = pos_ids.contiguous()
    dist.broadcast(pos_ids, src=0)

    if is_first:
        img_mask = mk.get('image_mask', None)
        if img_mask is not None:
            img_mask = img_mask.to(device)
        img_mask_shape = torch.tensor(list(img_mask.shape) if img_mask is not None else [0, 0],
                                       device=device, dtype=torch.long)
    else:
        img_mask_shape = torch.zeros(2, dtype=torch.long, device=device)
    dist.broadcast(img_mask_shape, src=0)
    if img_mask_shape[0].item() > 0:
        if is_first:
            img_mask_int = img_mask.to(torch.int8).contiguous()
        else:
            img_mask_int = torch.zeros(*img_mask_shape.tolist(), dtype=torch.int8, device=device)
        dist.broadcast(img_mask_int, src=0)
        img_mask = img_mask_int.bool()
    else:
        img_mask = None

    seqlen_rope = model.config.max_position_embeddings

    if is_first:
        _tmp_input_ids = mk.get('input_ids', None)
        if _tmp_input_ids is not None:
            _tmp_input_ids = _tmp_input_ids.to(device)
        _tmp_mk = {}
        for k, v in mk.items():
            _tmp_mk[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        for key in ['input_ids', 'images', 'timesteps']:
            _tmp_mk.pop(key, None)
        _tmp_mk['attention_mask'] = model._prepare_attention_mask_for_generation(
            _tmp_input_ids, model.generation_config, _tmp_mk)
        warmup_attn_mask = _tmp_mk['attention_mask']

        _tmp_latent = torch.zeros(1, shape_info[2].item(), latent_h_all, latent_w_all,
                                   dtype=torch.bfloat16, device=device)
        _tmp_lmi = torch.cat([_tmp_latent, _tmp_latent], dim=0)
        _tmp_mk2 = {}
        for k, v in mk.items():
            _tmp_mk2[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        for key in ['input_ids', 'images', 'timesteps']:
            _tmp_mk2.pop(key, None)
        _tmp_mk2['attention_mask'] = warmup_attn_mask
        _tmp_inputs = model.prepare_inputs_for_generation(
            _tmp_input_ids, images=_tmp_lmi, timesteps=torch.zeros(2, device=device),
            **_tmp_mk2)
        step0_pos_ids = _tmp_inputs.get('position_ids').contiguous()
        del _tmp_latent, _tmp_lmi, _tmp_mk2, _tmp_inputs, _tmp_input_ids, _tmp_mk
        _cp_shape = torch.tensor(list(step0_pos_ids.shape), device=device, dtype=torch.long)
    else:
        _cp_shape = torch.zeros(2, dtype=torch.long, device=device)
    dist.broadcast(_cp_shape, src=0)
    if not is_first:
        step0_pos_ids = torch.zeros(*_cp_shape.tolist(), dtype=torch.long, device=device)
    dist.broadcast(step0_pos_ids, src=0)
    step0_seq_len = step0_pos_ids.shape[1]

    if is_first:
        _wam_shape = torch.tensor(list(warmup_attn_mask.shape), device=device, dtype=torch.long)
    else:
        _wam_shape = torch.zeros(4, dtype=torch.long, device=device)
    dist.broadcast(_wam_shape, src=0)
    if not is_first:
        warmup_attn_mask = torch.zeros(*_wam_shape.tolist(), dtype=torch.int8, device=device)
    else:
        warmup_attn_mask = warmup_attn_mask.to(torch.int8).contiguous()
    dist.broadcast(warmup_attn_mask, src=0)
    warmup_attn_mask = warmup_attn_mask.bool()

    cos_step0, sin_step0 = model.cached_rope(
        seqlen_rope, device, rope_image_info=rope_info, position_ids=step0_pos_ids)

    dist.barrier()

    if is_first:
        start_time = time.time()

    cfg_batch = 2

    if not is_first:
        recv_buffer_full = torch.zeros(cfg_batch, step0_seq_len, hidden_dim,
                                        dtype=torch.bfloat16, device=device)

    if is_first:
        recv_patch_buffers = [
            torch.zeros(1, shape_info[2].item(), ph, latent_w_all,
                        dtype=latent_feedback_dtype, device=device)
            for ph in patches_height_list
        ]
    else:
        recv_patch_buffers = [
            torch.zeros(cfg_batch, n_special + tpp, hidden_dim,
                        dtype=torch.bfloat16, device=device)
            for tpp in tokens_per_patch
        ]
    if is_last:
        last_patch_hs_buffers = recv_patch_buffers

    torch.set_grad_enabled(False)
    warmup_steps = args.asympipe_warmup
    last_full_steps = max(int(args.last_full_steps), 0)

    min_warmup_for_detect = int(args.detect_step_b) + 1
    if warmup_steps < min_warmup_for_detect and not args.unetup_gather:
        if is_first:
            pass
        warmup_steps = min_warmup_for_detect
    elif is_first and warmup_steps < min_warmup_for_detect:
        pass

    from hunyuan_image_3.modeling_hunyuan_image_3 import HunyuanStaticCache
    local_kv_cache = HunyuanStaticCache(
        config=model.config, max_batch_size=cfg_batch,
        max_cache_len=step0_seq_len, dtype=torch.bfloat16)

    spa_cache = None
    if args.use_spa:
        from hunyuan_image_3.spa_attn import SPAConfig, apply_spa_attention
        spa_cache = AsymPipeSPACache(
            warmup_steps=warmup_steps,
            nonedit_interval=args.nonedit_interval,
            num_steps=n_steps)
        spa_cache._n_special_tokens = int(n_special or 1)
        spa_cfg = SPAConfig(
            enabled=True,
            text_interval=args.spa_text_interval,
            cond_edit_interval=args.spa_cond_edit_interval,
            cond_nonedit_interval=args.spa_cond_nonedit_interval,
            special_interval=args.spa_special_interval,
            gen_edit_interval=args.spa_gen_edit_interval,
            gen_nonedit_interval=args.spa_gen_nonedit_interval,
            q_chunk=args.spa_q_chunk,
        )
        apply_spa_attention(model, spa_cache, spa_cfg,
                             layer_start=layer_start, layer_end=layer_end)
        if is_first:
            pass

    vra = VRADetect(detect_step_b=args.detect_step_b,
                    cos_thresh=args.cos_thresh,
                    num_steps=n_steps)

    if is_first:
        cond_vae = mk.get('cond_vae_images', None)
        if cond_vae is not None and isinstance(cond_vae, torch.Tensor):
            vra.set_cond_latent(cond_vae.to(device))
        else:
            pass

    partition_active = False
    latent_reorg_row_order_t = None
    latent_restore_row_order = None
    reorg_token_order_t = None
    restore_row_order = None
    reorder_cos_patches = None
    reorder_sin_patches = None
    reorder_patch_pos_ids = None
    reorder_patch_am = None
    restore_token_order = None
    _asympipe_skip_ready = False
    patch_edit_local: List[torch.Tensor] = []
    patch_nonedit_local: List[torch.Tensor] = []
    patch_idx_all: List[torch.Tensor] = []
    patch_idx_edit: List[torch.Tensor] = []
    pre_edit: List = []
    recv_patch_edit_buffers: List[torch.Tensor] = []
    layer_output_cache: dict = {idx: [None] * num_patches
                                for idx in range(layer_start, layer_end)}
    asympipe_ready_step = None
    frozen_kv_k: dict = {}
    frozen_kv_v: dict = {}
    step_read_kv_k: dict = {}
    step_read_kv_v: dict = {}

    serial_times: List[float] = []
    async_times: List[float] = []

    tok_ranges = []
    _off = 0
    for tpp in tokens_per_patch:
        tok_ranges.append((_off, _off + tpp))
        _off += tpp
    h_offsets = [0] + list(accumulate(patches_height_list))

    def _maybe_broadcast_and_build_two_zone(current_step: int):
        nonlocal _asympipe_skip_ready, asympipe_ready_step, partition_active
        nonlocal latent_reorg_row_order_t, latent_restore_row_order
        nonlocal reorg_token_order_t, restore_token_order, restore_row_order
        nonlocal reorder_cos_patches, reorder_sin_patches
        nonlocal reorder_patch_pos_ids, reorder_patch_am
        nonlocal patch_edit_local, patch_nonedit_local
        nonlocal patch_idx_all, patch_idx_edit, pre_edit
        nonlocal recv_patch_edit_buffers, layer_output_cache

        if is_first:
            det_flag = torch.tensor([1 if vra.done else 0], device=device, dtype=torch.long)
        else:
            det_flag = torch.zeros(1, device=device, dtype=torch.long)
        dist.broadcast(det_flag, src=0)

        if det_flag.item() != 1 or _asympipe_skip_ready:
            return False

        edit_mask_for_broadcast = None
        if is_first:
            if vra.lat_hw is None or vra.edit_mask_flat is None:
                raise RuntimeError("VRA detection finished but mask is missing")
            detect_hw_rank0 = (int(vra.lat_hw[0]), int(vra.lat_hw[1]))
            edit_mask_for_broadcast = vra.edit_mask_flat.cpu().to(torch.bool)
            if args.regione_mask_postprocess:
                before_n = int(edit_mask_for_broadcast.sum().item())
                mask_2d = edit_mask_for_broadcast.reshape(
                    detect_hw_rank0[0], detect_hw_rank0[1]).float()
                edit_mask_for_broadcast = regione_remove_scattered_points(
                    mask_2d).flatten().cpu().to(torch.bool)
                after_n = int(edit_mask_for_broadcast.sum().item())
            _hw = torch.tensor(list(detect_hw_rank0), device=device, dtype=torch.long)
            _n = torch.tensor([edit_mask_for_broadcast.numel()],
                              device=device, dtype=torch.long)
        else:
            _hw = torch.zeros(2, device=device, dtype=torch.long)
            _n = torch.zeros(1, device=device, dtype=torch.long)
        dist.broadcast(_hw, src=0)
        dist.broadcast(_n, src=0)

        if is_first:
            assert edit_mask_for_broadcast is not None
            _m = edit_mask_for_broadcast.to(device=device, dtype=torch.uint8).contiguous()
        else:
            _m = torch.zeros(_n.item(), device=device, dtype=torch.uint8)
        dist.broadcast(_m, src=0)

        detect_hw = (_hw[0].item(), _hw[1].item())
        edit_mask_flat = _m.cpu().to(torch.bool)
        if not is_first:
            vra.attach_from_broadcast(edit_mask_flat, detect_hw)
        if spa_cache is not None:
            spa_cache.attach_detection(edit_mask_flat, detect_hw)

        if is_first and args.detect_mask_out:
            try:
                import numpy as np
                from PIL import Image as PILImage
                mh, mw = detect_hw
                mask_uint8 = (edit_mask_flat.reshape(mh, mw).numpy().astype(np.uint8) * 255)
                mask_img = PILImage.fromarray(mask_uint8, mode="L")
                target_wh = None
                try:
                    ph_total = int(sum(patches_height_list))
                    ow = int(token_w_all * patch_size)
                    oh = int(ph_total * patch_size)
                    if ow > 0 and oh > 0:
                        target_wh = (ow, oh)
                except Exception as _e_res:
                    pass
                if target_wh is None:
                    try:
                        s = str(args.image_size).lower().replace(" ", "")
                        ow, oh = [int(x) for x in s.split("x")]
                        target_wh = (ow, oh)
                    except Exception as _e_is:
                        target_wh = None
                if target_wh is None and args.image is not None:
                    try:
                        with PILImage.open(args.image) as _im:
                            target_wh = _im.size
                    except Exception:
                        target_wh = None
                if target_wh is not None:
                    mask_img = mask_img.resize(target_wh, PILImage.NEAREST)
                out_mask = Path(args.detect_mask_out)
                out_mask.parent.mkdir(parents=True, exist_ok=True)
                mask_img.save(out_mask)
            except Exception as e:
                pass

        if args.row_reorder:
            edit_mask_2d = edit_mask_flat.reshape(detect_hw[0], detect_hw[1]).to(device)
            orig_token_heights = [ph // patch_size for ph in patches_height_list]
            reorg_row_order, restore_row_order, _ = build_row_reorder(
                edit_mask_2d, num_patches, orig_token_heights)

            latent_reorg_row_order = []
            for tr in reorg_row_order.tolist():
                for dp in range(patch_size):
                    latent_reorg_row_order.append(tr * patch_size + dp)
            latent_reorg_row_order_t = torch.tensor(
                latent_reorg_row_order, dtype=torch.long, device=device)
            latent_restore_row_order = torch.zeros_like(latent_reorg_row_order_t)
            for new_pos, orig_row in enumerate(latent_reorg_row_order):
                latent_restore_row_order[orig_row] = new_pos

            row_assignments: List[List[int]] = [[] for _ in range(num_patches)]
            offset = 0
            for p in range(num_patches):
                ph_tok = orig_token_heights[p]
                row_assignments[p] = reorg_row_order[offset:offset + ph_tok].tolist()
                offset += ph_tok

            patch_token_indices: List[List[int]] = []
            for p in range(num_patches):
                idx = []
                for r in row_assignments[p]:
                    idx.extend(range(r * token_w_all, (r + 1) * token_w_all))
                patch_token_indices.append(idx)

            reorder_cos_patches = []
            reorder_sin_patches = []
            reorder_patch_pos_ids = []
            reorder_patch_am = []
            for pidx in range(num_patches):
                idx = patch_token_indices[pidx]
                idx_t = (n_special + torch.tensor(idx, dtype=torch.long, device=device))
                reorder_patch_pos_ids.append(torch.cat([
                    nf_pos_ids[:, :n_special],
                    nf_pos_ids.index_select(1, idx_t)
                ], dim=1))
                reorder_cos_patches.append(torch.cat([
                    cos_nonfirst[:, :n_special, :],
                    cos_nonfirst.index_select(1, idx_t)
                ], dim=1))
                reorder_sin_patches.append(torch.cat([
                    sin_nonfirst[:, :n_special, :],
                    sin_nonfirst.index_select(1, idx_t)
                ], dim=1))
                if nonfirst_attn_mask is not None:
                    reorder_patch_am.append(torch.cat([
                        nonfirst_attn_mask[:, :, :n_special, :],
                        nonfirst_attn_mask.index_select(2, idx_t)
                    ], dim=2))
                else:
                    reorder_patch_am.append(None)

            reorg_token_order = []
            for p in range(num_patches):
                reorg_token_order.extend(patch_token_indices[p])
            reorg_token_order_t = torch.tensor(
                reorg_token_order, dtype=torch.long, device=device)
            restore_token_order = torch.zeros(n_image_tokens, dtype=torch.long, device=device)
            for new_pos, orig_idx in enumerate(reorg_token_order):
                restore_token_order[orig_idx] = new_pos

            reordered_edit_mask = edit_mask_flat[reorg_token_order_t.cpu()]
            partition_active = True
            if is_first:
                edits_per_patch = []
                off = 0
                for p in range(num_patches):
                    tpp = tokens_per_patch[p]
                    edits_per_patch.append(int(reordered_edit_mask[off:off + tpp].sum().item()))
                    off += tpp
        else:
            reordered_edit_mask = edit_mask_flat
            partition_active = False

        patch_edit_local = []
        patch_nonedit_local = []
        for pidx in range(num_patches):
            ts, te = tok_ranges[pidx]
            patch_bit = reordered_edit_mask[ts:te]
            patch_edit_local.append(patch_bit.nonzero(as_tuple=True)[0].to(device))
            patch_nonedit_local.append((~patch_bit).nonzero(as_tuple=True)[0].to(device))

        special_idx = torch.arange(n_special, device=device)
        patch_idx_all = []
        patch_idx_edit = []
        for pidx in range(num_patches):
            tpp = tokens_per_patch[pidx]
            patch_idx_all.append(torch.arange(n_special + tpp, device=device))
            patch_idx_edit.append(torch.cat([special_idx, n_special + patch_edit_local[pidx]]))

        def _build_subset(base_cos, base_sin, base_pos, base_am, idx):
            c = base_cos[:, idx, :]
            s = base_sin[:, idx, :]
            p = base_pos[:, idx]
            a = base_am[:, :, idx, :] if base_am is not None else None
            return c, s, p, a

        _base_cos = reorder_cos_patches if partition_active else precomputed_cos_patches
        _base_sin = reorder_sin_patches if partition_active else precomputed_sin_patches
        _base_pos = reorder_patch_pos_ids if partition_active else precomputed_patch_pos_ids
        _base_am = reorder_patch_am if partition_active else precomputed_patch_am
        pre_edit = []
        for pidx in range(num_patches):
            pre_edit.append(_build_subset(
                _base_cos[pidx], _base_sin[pidx],
                _base_pos[pidx], _base_am[pidx],
                patch_idx_edit[pidx]))

        layer_output_cache = {idx: [None] * num_patches
                              for idx in range(layer_start, layer_end)}
        if args.compact_edit_transfer and not is_first:
            recv_patch_edit_buffers = [
                torch.zeros(cfg_batch, idx.numel(), hidden_dim,
                            dtype=torch.bfloat16, device=device)
                for idx in patch_idx_edit
            ]

        _asympipe_skip_ready = True
        asympipe_ready_step = int(current_step)
        if is_first:
            n_edit = int(reordered_edit_mask.sum().item())
            n_all = reordered_edit_mask.numel()
            for pidx in range(num_patches):
                pass
        return True

    src_rank = (world_size - 1) if is_first else (rank - 1)
    recv_queue = RecvQueue(recv_patch_buffers, src_rank)

    if world_size > 1:
        _warm_buf = torch.zeros(1, dtype=torch.bfloat16, device=device)
        for edge in range(world_size - 1):
            if rank == edge:
                dist.send(_warm_buf, dst=edge + 1)
            elif rank == edge + 1:
                dist.recv(_warm_buf, src=edge)
            dist.barrier()
        if is_last:
            dist.send(_warm_buf, dst=0)
        elif is_first:
            dist.recv(_warm_buf, src=world_size - 1)
        dist.barrier()
        del _warm_buf
        if is_first:
            pass

    async_slot_steps = list(range(warmup_steps, max(warmup_steps, n_steps - last_full_steps)))
    middle_full_step = -1
    if args.middle_full_sync and len(async_slot_steps) > 0:
        middle_full_step = async_slot_steps[len(async_slot_steps) // 2]
        if is_first:
            pass

    def _is_forced_middle_full(_step: int) -> bool:
        return middle_full_step >= 0 and _step == middle_full_step

    def _is_sync_step(_step: int) -> bool:
        return ((_step < warmup_steps)
                or (_step >= n_steps - last_full_steps)
                or _is_forced_middle_full(_step))

    async_steps = [s for s in async_slot_steps if not _is_forced_middle_full(s)]

    def _async_compute_case_for_step(_step: int) -> str:
        detect_step = int(args.detect_step_b)
        refresh_base = max(warmup_steps, detect_step + 1)
        if _step < refresh_base:
            return "all"
        _steps_since_step = _step - refresh_base
        return "all" if (_steps_since_step % args.nonedit_interval == 0) else "edit"

    n_async_steps = len(async_steps)
    if n_async_steps <= 0:
        if is_first:
            pass
    rank0_patch_recv_steps = [s for s in async_steps if s > 0 and not _is_sync_step(s - 1)]
    if is_first:
        recv_task_steps = rank0_patch_recv_steps
    elif args.compact_edit_transfer:
        recv_task_steps = [s for s in async_steps if _async_compute_case_for_step(s) != "edit"]
    else:
        recv_task_steps = async_steps
    recv_timesteps = len(recv_task_steps)
    for _ in range(recv_timesteps):
        for pidx in range(num_patches):
            recv_queue.add_task(pidx)
    first_async_recv_posted = False

    model_inputs_nonfirst = None
    mk_device_nonfirst = None
    cos_nonfirst = None
    sin_nonfirst = None
    nonfirst_attn_mask = None
    nf_pos_ids = None
    precomputed_cos_patches: List[torch.Tensor] = []
    precomputed_sin_patches: List[torch.Tensor] = []
    precomputed_patch_pos_ids: List[torch.Tensor] = []
    precomputed_patch_am: List = []
    latents_local = None

    for step_i in range(n_steps):
        step_start = time.time()
        t = timesteps[step_i]
        is_first_step = (step_i == 0)
        is_last_step = (step_i == n_steps - 1)
        is_sync = _is_sync_step(step_i)
        if spa_cache is not None:
            spa_cache.set_step(step_i, "full" if is_sync else "cache")

        if is_sync:
            if is_first:
                latent_model_input = torch.cat([latents, latents], dim=0)
                latent_model_input = scheduler.scale_model_input(latent_model_input, t)
                t_expand = t.repeat(2)

                if is_first_step:
                    input_ids_local = mk.get('input_ids', None)
                    if input_ids_local is not None:
                        input_ids_local = input_ids_local.to(device)
                else:
                    input_ids_local = None

                mk_device = {}
                for k, v in mk.items():
                    mk_device[k] = v.to(device) if isinstance(v, torch.Tensor) else v
                for key in ['input_ids', 'images', 'timesteps']:
                    mk_device.pop(key, None)

                if is_first_step and 'attention_mask' not in mk_device:
                    mk_device['attention_mask'] = model._prepare_attention_mask_for_generation(
                        input_ids_local, model.generation_config, mk_device)

                model_inputs = model.prepare_inputs_for_generation(
                    input_ids_local, images=latent_model_input,
                    timesteps=t_expand, **mk_device)

                cur_pos_ids = model_inputs.get('position_ids')
                if is_first_step:
                    cos_step, sin_step = cos_step0, sin_step0
                else:
                    cos_step, sin_step = cos_nonfirst, sin_nonfirst

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hidden_states, _, _ = input_layers_forward(
                        model, model_inputs.get('images'), model_inputs.get('timesteps'),
                        model_inputs.get('image_mask'),
                        model_inputs.get('cond_vae_images'),
                        model_inputs.get('cond_timesteps'),
                        model_inputs.get('cond_vae_image_mask'),
                        model_inputs.get('rope_image_info'),
                        cur_pos_ids, model_inputs, is_first_step, device,
                        precomputed_cos_sin=(cos_step, sin_step))

                    attn_mask_step = model_inputs.get('attention_mask')
                    hidden_states = forward_local_layers(
                        model, hidden_states, attn_mask_step, cur_pos_ids,
                        local_kv_cache,
                        cos_step, sin_step, layer_start, layer_end,
                        first_step=is_first_step,
                        use_cache=True)

                if world_size > 1:
                    seq_len_tensor = torch.tensor([hidden_states.shape[1]], device=device)
                    dist.broadcast(seq_len_tensor, src=0)
                    dist.send(hidden_states.contiguous(), dst=1)
            else:
                seq_len_tensor = torch.zeros(1, dtype=torch.long, device=device)
                dist.broadcast(seq_len_tensor, src=0)
                actual_seq_len = seq_len_tensor.item()

                if is_first_step:
                    cos_step_local, sin_step_local = cos_step0, sin_step0
                else:
                    cos_step_local, sin_step_local = cos_nonfirst, sin_nonfirst

                recv_view = recv_buffer_full[:, :actual_seq_len, :].contiguous()
                dist.recv(recv_view, src=rank - 1)
                hidden_states = recv_view

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    attn_mask_step = warmup_attn_mask if is_first_step else nonfirst_attn_mask
                    _pos = step0_pos_ids if is_first_step else nf_pos_ids
                    hidden_states = forward_local_layers(
                        model, hidden_states, attn_mask_step, _pos,
                        local_kv_cache,
                        cos_step_local, sin_step_local, layer_start, layer_end,
                        first_step=is_first_step,
                        use_cache=True)

                if is_last:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        pred = output_layers_forward(
                            model, hidden_states, t.unsqueeze(0).to(device),
                            token_h_all, token_w_all, n_special,
                            image_mask=img_mask if is_first_step else None,
                            first_step=is_first_step)

                    if is_first_step:
                        dist.recv(latent_recv, src=0)
                        latents_local = latent_recv.clone()

                    if isinstance(pred, list):
                        pred = pred[0]
                    pred = pred.to(dtype=torch.float32)
                    pred_cond, pred_uncond = pred.chunk(2)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

                    want_vc = (step_i == int(args.detect_step_b))
                    pre_latents = latents_local.clone() if want_vc else None

                    latents_local = scheduler.step(pred, t, latents_local, return_dict=False)[0]
                    latents_local = latents_local.to(latent_feedback_dtype)

                    if step_i < n_steps - 1:
                        dist.send(latents_local.contiguous(), dst=0)
                    if want_vc:
                        dist.send(pred.contiguous().to(torch.bfloat16), dst=0)
                        dist.send(pre_latents.contiguous().to(latent_feedback_dtype), dst=0)
                else:
                    dist.send(hidden_states.contiguous(), dst=rank + 1)

            if is_first and world_size > 1:
                if is_first_step:
                    dist.send(latents.contiguous(), dst=world_size - 1)
                if step_i < n_steps - 1:
                    if latents.dtype != latent_feedback_dtype:
                        _latents_next = torch.empty_like(latents, dtype=latent_feedback_dtype)
                        dist.recv(_latents_next, src=world_size - 1)
                        latents = _latents_next
                    else:
                        dist.recv(latents, src=world_size - 1)

            pred_for_vc = None
            latpre_for_vc = None
            want_vc_rank0 = (is_first and world_size > 1
                             and step_i == int(args.detect_step_b))
            if want_vc_rank0:
                pred_for_vc = torch.empty_like(latents, dtype=torch.bfloat16)
                latpre_for_vc = torch.empty_like(latents, dtype=latent_feedback_dtype)
                dist.recv(pred_for_vc, src=world_size - 1)
                dist.recv(latpre_for_vc, src=world_size - 1)
                pred_for_vc = pred_for_vc.to(torch.float32)
                latpre_for_vc = latpre_for_vc.to(torch.float32)

            if is_first and not vra.done:
                vra.record(latents, step_i,
                           pred=pred_for_vc, latents_pre=latpre_for_vc)
                if vra.done:
                    pass

            if is_first and is_first_step:
                from transformers.modeling_outputs import BaseModelOutputWithPast
                dummy_output = BaseModelOutputWithPast(
                    last_hidden_state=hidden_states,
                    past_key_values=model_inputs.get('past_key_values'))
                if 'attention_mask' not in mk_device and 'attention_mask' in model_inputs:
                    mk_device['attention_mask'] = model_inputs['attention_mask']
                mk = model._update_model_kwargs_for_generation(dummy_output, mk_device)
                model.model.wte = None
                for name in ['vision_model', 'vision_aligner']:
                    if hasattr(model, name):
                        setattr(model, name, None)
                mk_device_nonfirst = mk_device
                del dummy_output, model_inputs

            if is_first_step:
                if is_first:
                    nf_pos_ids = mk.get('position_ids', pos_ids).to(device)
                    nf_pos_shape = torch.tensor(list(nf_pos_ids.shape), device=device, dtype=torch.long)
                else:
                    nf_pos_shape = torch.zeros(2, dtype=torch.long, device=device)
                dist.broadcast(nf_pos_shape, src=0)
                if not is_first:
                    nf_pos_ids = torch.zeros(*nf_pos_shape.tolist(), dtype=torch.long, device=device)
                nf_pos_ids = nf_pos_ids.contiguous()
                dist.broadcast(nf_pos_ids, src=0)

                cos_nonfirst, sin_nonfirst = model.cached_rope(
                    seqlen_rope, device, rope_image_info=rope_info, position_ids=nf_pos_ids)
                if is_first:
                    pass

                if is_first:
                    nf_am = mk.get('attention_mask', None)
                    if nf_am is not None:
                        nf_am = nf_am.to(device)
                        _nfam_shape = torch.tensor(list(nf_am.shape), device=device, dtype=torch.long)
                    else:
                        _nfam_shape = torch.zeros(4, dtype=torch.long, device=device)
                else:
                    _nfam_shape = torch.zeros(4, dtype=torch.long, device=device)
                dist.broadcast(_nfam_shape, src=0)
                if not is_first:
                    nf_am = torch.zeros(*_nfam_shape.tolist(), dtype=torch.int8, device=device)
                else:
                    nf_am = (nf_am.to(torch.int8).contiguous()
                             if nf_am is not None
                             else torch.zeros(*_nfam_shape.tolist(), dtype=torch.int8, device=device))
                dist.broadcast(nf_am, src=0)
                nonfirst_attn_mask = nf_am.bool()
                del nf_am

                precomputed_cos_patches = []
                precomputed_sin_patches = []
                precomputed_patch_pos_ids = []
                precomputed_patch_am = []
                for pidx in range(num_patches):
                    ts, te = tok_ranges[pidx]
                    precomputed_cos_patches.append(torch.cat([
                        cos_nonfirst[:, :n_special, :],
                        cos_nonfirst[:, n_special + ts:n_special + te, :]
                    ], dim=1))
                    precomputed_sin_patches.append(torch.cat([
                        sin_nonfirst[:, :n_special, :],
                        sin_nonfirst[:, n_special + ts:n_special + te, :]
                    ], dim=1))
                    precomputed_patch_pos_ids.append(torch.cat([
                        nf_pos_ids[:, :n_special],
                        nf_pos_ids[:, n_special + ts:n_special + te]
                    ], dim=1))
                    if nonfirst_attn_mask is not None:
                        precomputed_patch_am.append(torch.cat([
                            nonfirst_attn_mask[:, :, :n_special, :],
                            nonfirst_attn_mask[:, :, n_special + ts:n_special + te, :]
                        ], dim=2))
                    else:
                        precomputed_patch_am.append(None)

            step_time = time.time() - step_start
            serial_times.append(step_time)
            if is_first:
                if step_i < warmup_steps:
                    tag = "warmup"
                elif _is_forced_middle_full(step_i):
                    tag = "middle-full"
                else:
                    tag = "final-full"
                print(f"[step] {step_i + 1}/{n_steps}", flush=True)

            if is_first:
                det_flag = torch.tensor([1 if vra.done else 0], device=device, dtype=torch.long)
            else:
                det_flag = torch.zeros(1, device=device, dtype=torch.long)
            dist.broadcast(det_flag, src=0)

            if det_flag.item() == 1 and not _asympipe_skip_ready:
                edit_mask_for_broadcast = None
                if is_first:
                    if vra.lat_hw is None or vra.edit_mask_flat is None:
                        raise RuntimeError("VRA detection finished but mask is missing")
                    detect_hw_rank0 = (int(vra.lat_hw[0]), int(vra.lat_hw[1]))
                    edit_mask_for_broadcast = vra.edit_mask_flat.cpu().to(torch.bool)
                    if args.regione_mask_postprocess:
                        before_n = int(edit_mask_for_broadcast.sum().item())
                        mask_2d = edit_mask_for_broadcast.reshape(
                            detect_hw_rank0[0], detect_hw_rank0[1]).float()
                        edit_mask_for_broadcast = regione_remove_scattered_points(
                            mask_2d).flatten().cpu().to(torch.bool)
                        after_n = int(edit_mask_for_broadcast.sum().item())
                    _hw = torch.tensor(list(detect_hw_rank0), device=device, dtype=torch.long)
                    _n = torch.tensor([edit_mask_for_broadcast.numel()],
                                      device=device, dtype=torch.long)
                else:
                    _hw = torch.zeros(2, device=device, dtype=torch.long)
                    _n = torch.zeros(1, device=device, dtype=torch.long)
                dist.broadcast(_hw, src=0)
                dist.broadcast(_n, src=0)

                if is_first:
                    assert edit_mask_for_broadcast is not None
                    _m = edit_mask_for_broadcast.to(device=device, dtype=torch.uint8).contiguous()
                else:
                    _m = torch.zeros(_n.item(), device=device, dtype=torch.uint8)
                dist.broadcast(_m, src=0)

                detect_hw = (_hw[0].item(), _hw[1].item())
                edit_mask_flat = _m.cpu().to(torch.bool)
                if not is_first:
                    vra.attach_from_broadcast(edit_mask_flat, detect_hw)
                if spa_cache is not None:
                    spa_cache.attach_detection(edit_mask_flat, detect_hw)

                if is_first and args.detect_mask_out:
                    try:
                        import numpy as np
                        from PIL import Image as PILImage
                        mh, mw = detect_hw
                        mask_uint8 = (edit_mask_flat.reshape(mh, mw).numpy().astype(np.uint8) * 255)
                        mask_img = PILImage.fromarray(mask_uint8, mode="L")
                        target_wh = None
                        try:
                            ph_total = int(sum(patches_height_list))
                            ow = int(token_w_all * patch_size)
                            oh = int(ph_total * patch_size)
                            if ow > 0 and oh > 0:
                                target_wh = (ow, oh)
                        except Exception as _e_res:
                            pass
                        if target_wh is None:
                            try:
                                s = str(args.image_size).lower().replace(" ", "")
                                ow, oh = [int(x) for x in s.split("x")]
                                target_wh = (ow, oh)
                            except Exception as _e_is:
                                target_wh = None
                        if target_wh is None and args.image is not None:
                            try:
                                with PILImage.open(args.image) as _im:
                                    target_wh = _im.size
                            except Exception:
                                target_wh = None
                        if target_wh is not None:
                            mask_img = mask_img.resize(target_wh, PILImage.NEAREST)
                        out_mask = Path(args.detect_mask_out)
                        out_mask.parent.mkdir(parents=True, exist_ok=True)
                        mask_img.save(out_mask)
                    except Exception as e:
                        pass

                if args.row_reorder:
                    edit_mask_2d = edit_mask_flat.reshape(detect_hw[0], detect_hw[1]).to(device)
                    orig_token_heights = [ph // patch_size for ph in patches_height_list]
                    reorg_row_order, restore_row_order, _ = build_row_reorder(
                        edit_mask_2d, num_patches, orig_token_heights)

                    latent_reorg_row_order = []
                    for tr in reorg_row_order.tolist():
                        for dp in range(patch_size):
                            latent_reorg_row_order.append(tr * patch_size + dp)
                    latent_reorg_row_order_t = torch.tensor(
                        latent_reorg_row_order, dtype=torch.long, device=device)
                    latent_restore_row_order = torch.zeros_like(latent_reorg_row_order_t)
                    for new_pos, orig_row in enumerate(latent_reorg_row_order):
                        latent_restore_row_order[orig_row] = new_pos

                    row_assignments: List[List[int]] = [[] for _ in range(num_patches)]
                    offset = 0
                    for p in range(num_patches):
                        ph_tok = orig_token_heights[p]
                        row_assignments[p] = reorg_row_order[offset:offset + ph_tok].tolist()
                        offset += ph_tok

                    patch_token_indices: List[List[int]] = []
                    for p in range(num_patches):
                        idx = []
                        for r in row_assignments[p]:
                            idx.extend(range(r * token_w_all, (r + 1) * token_w_all))
                        patch_token_indices.append(idx)

                    reorder_cos_patches = []
                    reorder_sin_patches = []
                    reorder_patch_pos_ids = []
                    reorder_patch_am = []
                    for pidx in range(num_patches):
                        idx = patch_token_indices[pidx]
                        idx_t = (n_special + torch.tensor(idx, dtype=torch.long, device=device))
                        reorder_patch_pos_ids.append(torch.cat([
                            nf_pos_ids[:, :n_special],
                            nf_pos_ids.index_select(1, idx_t)
                        ], dim=1))
                        reorder_cos_patches.append(torch.cat([
                            cos_nonfirst[:, :n_special, :],
                            cos_nonfirst.index_select(1, idx_t)
                        ], dim=1))
                        reorder_sin_patches.append(torch.cat([
                            sin_nonfirst[:, :n_special, :],
                            sin_nonfirst.index_select(1, idx_t)
                        ], dim=1))
                        if nonfirst_attn_mask is not None:
                            reorder_patch_am.append(torch.cat([
                                nonfirst_attn_mask[:, :, :n_special, :],
                                nonfirst_attn_mask.index_select(2, idx_t)
                            ], dim=2))
                        else:
                            reorder_patch_am.append(None)

                    reorg_token_order = []
                    for p in range(num_patches):
                        reorg_token_order.extend(patch_token_indices[p])
                    reorg_token_order_t = torch.tensor(
                        reorg_token_order, dtype=torch.long, device=device)
                    restore_token_order = torch.zeros(n_image_tokens, dtype=torch.long,
                                                      device=device)
                    for new_pos, orig_idx in enumerate(reorg_token_order):
                        restore_token_order[orig_idx] = new_pos

                    reordered_edit_mask = edit_mask_flat[reorg_token_order_t.cpu()]
                    partition_active = True
                    if is_first:
                        edits_per_patch = []
                        off = 0
                        for p in range(num_patches):
                            tpp = tokens_per_patch[p]
                            edits_per_patch.append(int(reordered_edit_mask[off:off + tpp].sum().item()))
                            off += tpp
                else:
                    reordered_edit_mask = edit_mask_flat
                    partition_active = False

                patch_edit_local = []
                patch_nonedit_local = []
                for pidx in range(num_patches):
                    ts, te = tok_ranges[pidx]
                    patch_bit = reordered_edit_mask[ts:te]
                    patch_edit_local.append(patch_bit.nonzero(as_tuple=True)[0].to(device))
                    patch_nonedit_local.append((~patch_bit).nonzero(as_tuple=True)[0].to(device))

                special_idx = torch.arange(n_special, device=device)
                patch_idx_all = []
                patch_idx_edit = []
                for pidx in range(num_patches):
                    tpp = tokens_per_patch[pidx]
                    patch_idx_all.append(torch.arange(n_special + tpp, device=device))
                    patch_idx_edit.append(torch.cat(
                        [special_idx, n_special + patch_edit_local[pidx]]))

                def _build_subset(base_cos, base_sin, base_pos, base_am, idx):
                    c = base_cos[:, idx, :]
                    s = base_sin[:, idx, :]
                    p = base_pos[:, idx]
                    a = base_am[:, :, idx, :] if base_am is not None else None
                    return c, s, p, a

                _base_cos = reorder_cos_patches if partition_active else precomputed_cos_patches
                _base_sin = reorder_sin_patches if partition_active else precomputed_sin_patches
                _base_pos = reorder_patch_pos_ids if partition_active else precomputed_patch_pos_ids
                _base_am = reorder_patch_am if partition_active else precomputed_patch_am
                pre_edit = []
                for pidx in range(num_patches):
                    pre_edit.append(_build_subset(
                        _base_cos[pidx], _base_sin[pidx],
                        _base_pos[pidx], _base_am[pidx],
                        patch_idx_edit[pidx]))

                layer_output_cache = {idx: [None] * num_patches
                                      for idx in range(layer_start, layer_end)}
                if args.compact_edit_transfer and not is_first:
                    recv_patch_edit_buffers = [
                        torch.zeros(cfg_batch, idx.numel(), hidden_dim,
                                    dtype=torch.bfloat16, device=device)
                        for idx in patch_idx_edit
                    ]

                _asympipe_skip_ready = True
                asympipe_ready_step = int(step_i)
                if is_first:
                    n_edit = int(reordered_edit_mask.sum().item())
                    n_all = reordered_edit_mask.numel()
                    for pidx in range(num_patches):
                        pass

            continue

        if not _asympipe_skip_ready or asympipe_ready_step is None:
            _do_full = True
        else:
            refresh_base = max(warmup_steps, int(asympipe_ready_step) + 1)
            _steps_since = step_i - refresh_base
            _do_full = (_steps_since < 0) or (_steps_since % args.nonedit_interval == 0)
        _compute_case = "all" if _do_full else "edit"
        if spa_cache is not None:
            spa_cache.set_step(step_i, "full" if _compute_case == "all" else "cache")
        _cos_patches = reorder_cos_patches if partition_active else precomputed_cos_patches
        _sin_patches = reorder_sin_patches if partition_active else precomputed_sin_patches
        _patch_pos_ids = reorder_patch_pos_ids if partition_active else precomputed_patch_pos_ids
        _patch_am = reorder_patch_am if partition_active else precomputed_patch_am

        if args.kv_read_prev_step:
            step_read_kv_k.clear(); step_read_kv_v.clear()
            _layers = getattr(local_kv_cache, "layers", None)
            if _layers is not None:
                for _li in range(layer_start, layer_end):
                    _lc = _layers[_li]
                    _k = getattr(_lc, "keys", None)
                    _v = getattr(_lc, "values", None)
                    if _k is not None and _v is not None:
                        step_read_kv_k[_li] = _k.detach().clone()
                        step_read_kv_v[_li] = _v.detach().clone()

        if is_first:
            latent_model_input = torch.cat([latents, latents], dim=0)
            latent_model_input = scheduler.scale_model_input(latent_model_input, t)
            t_expand = t.repeat(2)

            mk_device = {}
            for k, v in mk.items():
                mk_device[k] = v.to(device) if isinstance(v, torch.Tensor) else v
            for key in ['input_ids', 'images', 'timesteps']:
                mk_device.pop(key, None)

            model_inputs = model.prepare_inputs_for_generation(
                None, images=latent_model_input,
                timesteps=t_expand, **mk_device)

            cur_pos_ids = model_inputs.get('position_ids')
            cos_step, sin_step = cos_nonfirst, sin_nonfirst

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                full_hs, _, _ = input_layers_forward(
                    model, model_inputs.get('images'), model_inputs.get('timesteps'),
                    None, model_inputs.get('cond_vae_images'),
                    model_inputs.get('cond_timesteps'),
                    model_inputs.get('cond_vae_image_mask'),
                    model_inputs.get('rope_image_info'),
                    cur_pos_ids, model_inputs, False, device,
                    precomputed_cos_sin=(cos_step, sin_step))

            if partition_active:
                special_hs_rank0 = full_hs[:, :n_special, :]
                image_hs_rank0 = full_hs[:, n_special:, :].index_select(
                    1, reorg_token_order_t)
                full_hs_pipe = torch.cat([special_hs_rank0, image_hs_rank0], dim=1)
            else:
                full_hs_pipe = full_hs

        if is_last:
            patch_latents_local = list(latents_local.split(patches_height_list, dim=2))
            patch_hs_list: List[Optional[torch.Tensor]] = [None] * num_patches

        prev_is_sync = (step_i == 0) or _is_sync_step(step_i - 1)
        next_is_sync = (step_i + 1 >= n_steps) or _is_sync_step(step_i + 1)
        is_first_async_timestep = prev_is_sync
        is_last_async_timestep = next_is_sync

        send_works = []
        send_payloads = []

        latents_next_natural = None
        if is_first and not is_first_async_timestep:
            latents_next_natural = torch.empty_like(latents)

        for patch_idx in range(num_patches):
            tok_start, tok_end = tok_ranges[patch_idx]
            is_last_patch = (patch_idx == num_patches - 1)

            if _compute_case == "edit":
                _ci = patch_idx_edit[patch_idx]
                _cc, _cs, _cp, _ca = pre_edit[patch_idx]
            else:
                _ci = None
                _cc = _cs = _cp = _ca = None
            compact_edit_transfer = (
                args.compact_edit_transfer and _compute_case == "edit"
                and _ci is not None)
            hidden_states = None

            if is_first and is_first_async_timestep:
                pass
            elif compact_edit_transfer and not is_first:
                hidden_states = recv_patch_edit_buffers[patch_idx]
                dist.recv(hidden_states, src=rank - 1)
            else:
                if recv_queue.pending is None:
                    recv_queue.recv_next()
                recv_queue.get_data(patch_idx)

                if is_first:
                    h_offset = h_offsets[patch_idx]
                    latents_next_natural[:, :,
                        h_offset:h_offset + patches_height_list[patch_idx], :] = \
                        recv_patch_buffers[patch_idx]
                else:
                    hidden_states = recv_patch_buffers[patch_idx]

                if not is_last_patch:
                    recv_queue.recv_next()

            cos_patch = _cos_patches[patch_idx]
            sin_patch = _sin_patches[patch_idx]
            patch_pos_ids = _patch_pos_ids[patch_idx]
            patch_am = _patch_am[patch_idx]

            if is_first:
                patch_hs = torch.cat([
                    full_hs_pipe[:, :n_special, :],
                    full_hs_pipe[:, n_special + tok_start:n_special + tok_end, :]
                ], dim=1)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    patch_hs = forward_local_layers_asympipe(
                        model, patch_hs, patch_am, patch_pos_ids,
                        local_kv_cache, cos_patch, sin_patch, layer_start, layer_end,
                        patch_idx, _ci, layer_output_cache,
                        cos_compute=_cc, sin_compute=_cs,
                        pos_ids_compute=_cp, am_compute=_ca,
                        erbsa_patch_tok_range=(tok_start, tok_end),
                        freeze_kv_on_edit=args.freeze_kv_on_edit,
                        frozen_kv_k=(step_read_kv_k if args.kv_read_prev_step else frozen_kv_k),
                        frozen_kv_v=(step_read_kv_v if args.kv_read_prev_step else frozen_kv_v),
                        read_kv_from_snapshot=args.kv_read_prev_step,
                        hidden_states_is_compute_subset=False)
                send_hs = (patch_hs[:, _ci, :].contiguous()
                           if compact_edit_transfer else patch_hs.contiguous())
                send_payloads.append(send_hs)
                send_works.append(dist.isend(send_hs, dst=1))
            else:
                assert hidden_states is not None
                if is_last and not args.unetup_gather:
                    old_patch = patch_latents_local[patch_idx].clone()
                    saved_step_index = scheduler._step_index

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    hidden_states = forward_local_layers_asympipe(
                        model, hidden_states, patch_am, patch_pos_ids,
                        local_kv_cache, cos_patch, sin_patch, layer_start, layer_end,
                        patch_idx, _ci, layer_output_cache,
                        cos_compute=_cc, sin_compute=_cs,
                        pos_ids_compute=_cp, am_compute=_ca,
                        erbsa_patch_tok_range=(tok_start, tok_end),
                        freeze_kv_on_edit=args.freeze_kv_on_edit,
                        frozen_kv_k=(step_read_kv_k if args.kv_read_prev_step else frozen_kv_k),
                        frozen_kv_v=(step_read_kv_v if args.kv_read_prev_step else frozen_kv_v),
                        read_kv_from_snapshot=args.kv_read_prev_step,
                        hidden_states_is_compute_subset=compact_edit_transfer)

                if is_last:
                    if args.unetup_gather:
                        torch.cuda.synchronize()
                        patch_hs_list[patch_idx] = hidden_states.detach().clone()
                    else:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            patch_token_h = patches_height_list[patch_idx] // patch_size
                            pred = output_layers_forward(
                                model, hidden_states, t.unsqueeze(0).to(device),
                                patch_token_h, token_w_all, n_special,
                                image_mask=None, first_step=False)

                        if isinstance(pred, list):
                            pred = pred[0]
                        pred = pred.to(dtype=torch.float32)
                        pred_cond, pred_uncond = pred.chunk(2)
                        pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

                        patch_latents_local[patch_idx] = scheduler.step(
                            pred, t, old_patch.to(torch.float32),
                            return_dict=False)[0].to(latent_feedback_dtype)

                        if not is_last_patch:
                            scheduler._step_index = saved_step_index

                        if not is_last_async_timestep:
                            dist.isend(patch_latents_local[patch_idx].contiguous(), dst=0)
                else:
                    send_hs = (hidden_states[:, _ci, :].contiguous()
                               if compact_edit_transfer else hidden_states.contiguous())
                    send_payloads.append(send_hs)
                    send_works.append(dist.isend(send_hs, dst=rank + 1))

        for _w in send_works:
            _w.wait()
        send_works.clear()
        send_payloads.clear()

        if args.freeze_kv_on_edit and not args.kv_read_prev_step and _do_full:
            frozen_kv_k.clear(); frozen_kv_v.clear()
            _layers = getattr(local_kv_cache, "layers", None)
            if _layers is not None:
                for _li in range(layer_start, layer_end):
                    _lc = _layers[_li]
                    _k = getattr(_lc, "keys", None)
                    _v = getattr(_lc, "values", None)
                    if _k is not None and _v is not None:
                        frozen_kv_k[_li] = _k.detach().clone()
                        frozen_kv_v[_li] = _v.detach().clone()

        if is_first and not is_first_async_timestep:
            latents[:, :, :, :] = latents_next_natural

        if is_last:
            if args.unetup_gather:
                dist.barrier()

                special_hs = patch_hs_list[0][:, :n_special, :].contiguous()
                image_parts = [phs[:, n_special:, :].contiguous() for phs in patch_hs_list]
                image_cat = torch.cat(image_parts, dim=1)
                if partition_active:
                    B_img, N_img, D_img = image_cat.shape
                    image_grid = image_cat.view(B_img, token_h_all, token_w_all, D_img)
                    image_grid = image_grid.index_select(1, restore_row_order)
                    image_cat = image_grid.reshape(B_img, N_img, D_img)
                full_hs_last = torch.cat([special_hs, image_cat], dim=1)
                for i in range(num_patches):
                    patch_hs_list[i] = None
                del image_parts, image_cat

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pred_full = output_layers_forward(
                        model, full_hs_last, t.unsqueeze(0).to(device),
                        token_h_all, token_w_all, n_special,
                        image_mask=None, first_step=False)
                if isinstance(pred_full, list):
                    pred_full = pred_full[0]
                pred_full = pred_full.to(dtype=torch.float32)
                pred_cond, pred_uncond = pred_full.chunk(2)
                pred_full = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

                want_vc_async = (args.unetup_gather
                                 and step_i == int(args.detect_step_b)
                                 and not vra.done)
                pre_latents_for_vc = latents_local.clone() if want_vc_async else None
                latents_local = scheduler.step(
                    pred_full, t, latents_local.to(torch.float32),
                    return_dict=False)[0].to(latent_feedback_dtype)
                if want_vc_async:
                    dist.send(pred_full.contiguous().to(torch.bfloat16), dst=0)
                    dist.send(pre_latents_for_vc.contiguous().to(latent_feedback_dtype), dst=0)
                patch_latents_local = list(latents_local.split(patches_height_list, dim=2))

                if not is_last_async_timestep:
                    for patch_idx in range(num_patches):
                        dist.isend(patch_latents_local[patch_idx].contiguous(), dst=0)
                else:
                    dist.send(latents_local.contiguous(), dst=0)
            else:
                latents_local_reordered = torch.cat(patch_latents_local, dim=2)
                if partition_active:
                    latents_local = latents_local_reordered[:, :, latent_restore_row_order, :]
                else:
                    latents_local = latents_local_reordered
                if is_last_async_timestep:
                    dist.send(latents_local.contiguous(), dst=0)

        if args.unetup_gather and world_size > 1 and not is_last:
            dist.barrier()

        pred_for_vc_async = None
        latpre_for_vc_async = None
        want_vc_rank0_async = (is_first and world_size > 1 and args.unetup_gather
                               and step_i == int(args.detect_step_b)
                               and not vra.done)
        if want_vc_rank0_async:
            pred_for_vc_async = torch.empty_like(latents, dtype=torch.bfloat16)
            latpre_for_vc_async = torch.empty_like(latents, dtype=latent_feedback_dtype)
            dist.recv(pred_for_vc_async, src=world_size - 1)
            dist.recv(latpre_for_vc_async, src=world_size - 1)
            pred_for_vc_async = pred_for_vc_async.to(torch.float32)
            latpre_for_vc_async = latpre_for_vc_async.to(torch.float32)
            vra.record(latents, step_i,
                       pred=pred_for_vc_async, latents_pre=latpre_for_vc_async)
            if vra.done:
                pass

        if is_first and is_last_async_timestep and world_size > 1:
            if latents.dtype != latent_feedback_dtype:
                _latents_final = torch.empty_like(latents, dtype=latent_feedback_dtype)
                dist.recv(_latents_final, src=world_size - 1)
                latents = _latents_final
            else:
                dist.recv(latents, src=world_size - 1)

        _maybe_broadcast_and_build_two_zone(step_i)

        step_time = time.time() - step_start
        async_times.append(step_time)
        if is_first:
            print(f"[step] {step_i + 1}/{n_steps}", flush=True)

    if is_last:
        latents_final = latents_local
        if hasattr(model.vae.config, 'scaling_factor') and model.vae.config.scaling_factor:
            latents_final = latents_final / model.vae.config.scaling_factor
        if hasattr(model.vae.config, 'shift_factor') and model.vae.config.shift_factor:
            latents_final = latents_final + model.vae.config.shift_factor

        if hasattr(model.vae, "ffactor_temporal"):
            latents_final = latents_final.unsqueeze(2)

        import torch.distributed as _dist
        _orig_is_initialized = _dist.is_initialized
        _dist.is_initialized = lambda: False

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            image = model.vae.decode(latents_final, return_dict=False, generator=None)[0]

        _dist.is_initialized = _orig_is_initialized

        if hasattr(model.vae, "ffactor_temporal"):
            image = image.squeeze(2)

        from diffusers.image_processor import VaeImageProcessor
        image_processor = VaeImageProcessor()
        do_denormalize = [True] * image.shape[0]
        images_out = image_processor.postprocess(image.float(), output_type="pil",
                                                  do_denormalize=do_denormalize)

        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        images_out[0].save(args.save)

    if is_first:
        elapsed = time.time() - start_time
        avg_sync = sum(serial_times) / len(serial_times) if serial_times else 0.0
        avg_async = sum(async_times) / len(async_times) if async_times else 0.0
        print(f"[AsymPipe] Total: {elapsed:.1f}s")
        if avg_sync > 0 and avg_async > 0:
            pass

    dist.barrier()

    if is_first:
        return dict(
            latency_s=float(elapsed),
            n_steps=int(n_steps),
            avg_sync=float(avg_sync),
            avg_async=float(avg_async),
        )
    return {}


def _bench_filter_rows(ds, language, task_types_csv, start_index, limit,
                       stratify=False, sample_seed=0):
    """Return list of dataset row indices to process, after language/task
    filtering, start-index skipping, limit clipping, and (optionally)
    task_type-stratified round-robin sampling.

    Rank 0 should be the only caller; other ranks just receive n_samples.
    """
    import random as _random
    tasks = {t for t in (task_types_csv or "").split(",") if t}
    keep = []
    for i in range(len(ds)):
        r = ds[i]
        if language != "all" and r.get("instruction_language") != language:
            continue
        if tasks and r.get("task_type") not in tasks:
            continue
        keep.append(i)

    keep = keep[start_index:]
    if limit is None or limit <= 0:
        return keep

    if not stratify:
        return keep[:limit]

    buckets: dict[str, list[int]] = {}
    for i in keep:
        t = ds[i]["task_type"]
        buckets.setdefault(t, []).append(i)
    rng = _random.Random(sample_seed)
    for t in buckets:
        rng.shuffle(buckets[t])
    task_sorted = sorted(buckets)
    picked = []
    cursors = {t: 0 for t in task_sorted}
    while len(picked) < limit:
        progress = False
        for t in task_sorted:
            if len(picked) >= limit:
                break
            c = cursors[t]
            if c < len(buckets[t]):
                picked.append(buckets[t][c])
                cursors[t] = c + 1
                progress = True
        if not progress:
            break
    return sorted(picked)


def _summarise(xs):
    """Return {count, mean, median, p95, min, max} or None if empty."""
    if not xs:
        return None
    import statistics as _s
    n = len(xs)
    return {
        "count": n,
        "mean":  _s.mean(xs),
        "median": _s.median(xs),
        "p95":   _s.quantiles(xs, n=20)[18] if n >= 20 else max(xs),
        "min":   min(xs),
        "max":   max(xs),
    }


def main_bench():
    """Bench entry: load model ONCE, iterate GEdit-Bench rows."""
    import csv as _csv
    import time as _time
    from PIL import Image as _PImg

    args = parse_args()
    if args.bench_output_dir is None:
        raise ValueError("--bench-output-dir is required in bench mode")

    global _DIST_INITED
    if not _DIST_INITED:
        dist.init_process_group(backend="nccl")
        _DIST_INITED = True
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    is_first = (rank == 0)

    out_dir = Path(args.bench_output_dir)
    images_dir = out_dir / "images"
    inputs_tmp_dir = out_dir / "inputs_tmp"
    csv_path = out_dir / "timing.csv"
    summary_path = out_dir / "summary.txt"
    if is_first:
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(parents=True, exist_ok=True)
        inputs_tmp_dir.mkdir(parents=True, exist_ok=True)
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            with open(csv_path, "w", newline="") as _f:
                _csv.writer(_f).writerow([
                    "order", "ds_index", "en_pos", "key", "task_type",
                    "language", "img_w", "img_h", "latency_s",
                    "avg_sync", "avg_async", "n_steps",
                    "counted_in_avg", "status",
                ])

    if is_first:
        from datasets import load_from_disk as _load_from_disk
        ds = _load_from_disk(args.dataset_path)

        en_filtered = [i for i in range(len(ds))
                       if args.language == "all"
                       or ds[i].get("instruction_language") == args.language]
        en_pos_by_idx = {ds_idx: pos for pos, ds_idx in enumerate(en_filtered)}
        pos_width = max(4, len(str(max(len(en_filtered) - 1, 0))))

        keep_idx = _bench_filter_rows(
            ds, args.language, args.task_types,
            args.start_index, args.limit or 0,
            stratify=args.stratify, sample_seed=args.sample_seed,
        )
        samples = []
        for order, ds_idx in enumerate(keep_idx):
            row = ds[ds_idx]
            pil = row["input_image"]
            if not isinstance(pil, _PImg.Image):
                pil = _PImg.open(pil)
            pil = pil.convert("RGB")
            w, h = pil.size
            safe_key = str(row["key"]).replace("/", "_")
            en_pos = en_pos_by_idx.get(ds_idx, order)
            tag = f"{en_pos:0{pos_width}d}_{safe_key}"
            samples.append(dict(
                order=order, ds_index=ds_idx, en_pos=en_pos,
                key=row["key"], task_type=row["task_type"],
                language=row["instruction_language"],
                prompt=row["instruction"], image_obj=pil,
                img_w=w, img_h=h, tag=tag,
            ))
        n_samples = len(samples)
    else:
        samples = []
        n_samples = 0

    _nt = torch.tensor([n_samples], device=device, dtype=torch.long)
    dist.broadcast(_nt, src=0)
    n_samples = _nt.item()

    if n_samples == 0:
        if is_first:
            pass
        dist.barrier()
        dist.destroy_process_group()
        return

    latencies_all = []
    latencies_counted = []
    fail_count = 0
    wall_start = _time.time()

    for i in range(n_samples):
        if is_first:
            s = samples[i]
            input_png = inputs_tmp_dir / f"{s['tag']}.png"
            s["image_obj"].save(input_png)
            task_dir = out_dir / s["task_type"]
            task_dir.mkdir(parents=True, exist_ok=True)
            save_png = task_dir / f"{s['tag']}.png"
            args.prompt = s["prompt"]
            args.image = str(input_png)
            args.save = str(save_png)
            args.image_size = f"{s['img_h']}x{s['img_w']}"

        _sync = [args.prompt, args.image, args.save, args.image_size] \
            if is_first else [None, None, None, None]
        dist.broadcast_object_list(_sync, src=0)
        args.prompt, args.image, args.save, args.image_size = _sync

        skip_flag = torch.tensor([0], device=device, dtype=torch.long)
        if is_first and args.bench_skip_existing and Path(args.save).exists():
            skip_flag[0] = 1
        dist.broadcast(skip_flag, src=0)
        if skip_flag.item() == 1:
            continue

        status = "ok"
        result = {}
        try:
            result = run_one(args)
        except Exception as e:
            status = f"exception:{type(e).__name__}:{str(e)[:200]}"
            if is_first:
                import traceback
                traceback.print_exc()
            fail_count += 1
            break

        if is_first:
            s = samples[i]
            latency_s = float(result.get("latency_s", -1.0))
            n_steps = int(result.get("n_steps", -1))
            avg_sync = float(result.get("avg_sync", -1.0))
            avg_async = float(result.get("avg_async", -1.0))
            counted = (status == "ok") and (i >= args.bench_warmup_samples)
            if status == "ok" and latency_s >= 0:
                latencies_all.append(latency_s)
                if counted:
                    latencies_counted.append(latency_s)
            with open(csv_path, "a", newline="") as _f:
                _csv.writer(_f).writerow([
                    s["order"], s["ds_index"], s["en_pos"], s["key"],
                    s["task_type"], s["language"],
                    s["img_w"], s["img_h"],
                    f"{latency_s:.4f}" if latency_s >= 0 else "",
                    f"{avg_sync:.4f}" if avg_sync >= 0 else "",
                    f"{avg_async:.4f}" if avg_async >= 0 else "",
                    n_steps if n_steps >= 0 else "",
                    int(counted), status,
                ])
            roll = (sum(latencies_counted) / len(latencies_counted)) \
                if latencies_counted else float("nan")
            phase = "WARMUP" if i < args.bench_warmup_samples else "RUN"
            try:
                if input_png.exists():
                    input_png.unlink()
            except Exception:
                pass

        dist.barrier()

    wall_s = _time.time() - wall_start
    if is_first:
        stats_c = _summarise(latencies_counted)
        stats_a = _summarise(latencies_all)
        lines = [
            "=" * 72,
            "AsymPipe GEdit-Bench — Latency Summary",
            "=" * 72,
            f"dataset          : {args.dataset_path}",
            f"language         : {args.language}",
            f"task_types       : {args.task_types or 'ALL'}",
            f"samples planned  : {n_samples}",
            f"samples ok       : {len(latencies_all)}",
            f"samples failed   : {fail_count}",
            f"warmup skipped   : {args.bench_warmup_samples}",
            f"world_size       : {world_size}",
            f"num_patches      : {args.asympipe_num_patches}",
            f"diff_infer_steps : {args.diff_infer_steps}",
            f"model_id         : {args.model_id}",
            f"wall_time_total  : {wall_s:.1f}s  ({wall_s/60:.1f} min)",
            "",
            "---- latency over counted samples (post-warmup) ----",
        ]
        if stats_c:
            for k, v in stats_c.items():
                lines.append(f"  {k:10s}: {v}" if k == "count" else f"  {k:10s}: {v:.3f}")
        else:
            lines.append("  (no counted samples)")
        lines += ["", "---- latency over ALL successful samples (incl. warmup) ----"]
        if stats_a:
            for k, v in stats_a.items():
                lines.append(f"  {k:10s}: {v}" if k == "count" else f"  {k:10s}: {v:.3f}")
        else:
            lines.append("  (no successful samples)")
        text = "\n".join(lines)
        with open(summary_path, "w") as _f:
            _f.write(text + "\n")

    dist.barrier()
    dist.destroy_process_group()


def main_single():
    """Single-prompt entry (one generate_image + save)."""
    args = parse_args()
    if args.prompt is None:
        raise SystemExit(
            "--prompt is required in single-sample mode "
            "(or pass --dataset-path to switch to bench mode)."
        )
    run_one(args)
    try:
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    _args = parse_args()
    if _args.dataset_path is not None:
        main_bench()
    else:
        main_single()
