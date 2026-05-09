#!/usr/bin/env python3
"""Minimal CLI to run Qwen-Image-Edit inference using the pipeline(s)
extracted into `qwen_image_edit/`.

Two variants are supported:

  --variant edit          -> QwenImageEditPipeline (classic single-image)
  --variant edit_plus     -> QwenImageEditPlusPipeline (VL-guided, used by
                             Qwen-Image-Edit-2509 / Qwen-Image-Edit-2511;
                             accepts one or more condition images)

Typical usage for the 2511 checkpoint:

    python3 scripts/run_qwen_edit_singlegpu.py \
        --variant edit_plus \
        --model-id ${QWEN_MODEL_PATH} \
        --image test_data/demo.jpg \
        --prompt "Turn the dog into an astronaut dog." \
        --negative-prompt " " \
        --save ./outputs/qwen_edit_2511.png \
        --steps 40 --cfg 4.0 --guidance 1.0 --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image


_THIS_DIR = Path(__file__).resolve().parent
_ASYMPIPE_PKG = _THIS_DIR.parent / "asympipe"
_BACKENDS = _ASYMPIPE_PKG / "backends"
for _p in (str(_BACKENDS), str(_ASYMPIPE_PKG)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _resolve_dtype(name: str) -> torch.dtype:
    name = name.lower()
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[name]


def parse_args():
    ap = argparse.ArgumentParser(
        description="Run Qwen-Image-Edit inference (AsymPipe-extracted pipeline)."
    )
    ap.add_argument("--variant", default="edit_plus",
                    choices=["edit", "edit_plus"],
                    help="Which extracted pipeline to use. "
                         "'edit_plus' (default) for Qwen-Image-Edit-2509/2511. "
                         "'edit' for the older classic Qwen-Image-Edit.")
    ap.add_argument("--model-id", required=True,
                    help="Local path to the Qwen-Image-Edit checkpoint (diffusers format).")
    ap.add_argument("--image", required=True,
                    help="Path to the input (condition) image. "
                         "For edit_plus you may pass a comma-separated list "
                         "of multiple condition images.")
    ap.add_argument("--prompt", required=True,
                    help="Edit instruction.")
    ap.add_argument("--negative-prompt", default=None,
                    help="Optional negative prompt. Enables true-CFG when set. "
                         "Qwen-Image-Edit-2511 README recommends ' ' (single space).")
    ap.add_argument("--save", default="./qwen_edit_output.png",
                    help="Output image path.")
    ap.add_argument("--steps", type=int, default=40,
                    help="Number of denoising steps (2511 default 40; "
                         "classic edit default 50).")
    ap.add_argument("--cfg", type=float, default=4.0,
                    help="True-CFG scale (default 4.0). >1 requires --negative-prompt.")
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="Distilled guidance scale passed to transformer. "
                         "2511 README uses 1.0. Ignored if the transformer is "
                         "not guidance-distilled.")
    ap.add_argument("--height", type=int, default=None,
                    help="Output height (default: auto based on input aspect ratio).")
    ap.add_argument("--width", type=int, default=None,
                    help="Output width (default: auto).")
    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed. None = random.")
    ap.add_argument("--dtype", default="bf16",
                    choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"],
                    help="Model dtype (default bf16).")
    ap.add_argument("--device", default="cuda",
                    help="torch device, e.g. 'cuda', 'cuda:0', 'cpu'.")
    ap.add_argument("--cpu-offload", action="store_true",
                    help="Enable sequential CPU offload to fit on small GPUs.")
    return ap.parse_args()


def _load_images(path_arg: str) -> list:
    """Parse --image: allow comma-separated list for multi-image edit_plus."""
    imgs = []
    for p in path_arg.split(","):
        p = p.strip()
        if not p:
            continue
        img = Image.open(p).convert("RGB")
        imgs.append(img)
    return imgs


def main():
    args = parse_args()

    if args.variant == "edit_plus":
        from qwen_image_edit import QwenImageEditPlusPipeline as Pipe
    else:
        from qwen_image_edit import QwenImageEditPipeline as Pipe

    dtype = _resolve_dtype(args.dtype)

    pipe = Pipe.from_pretrained(args.model_id, torch_dtype=dtype)
    if args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe = pipe.to(args.device)

    images = _load_images(args.image)
    if not images:
        raise SystemExit(f"--image parsed empty from {args.image!r}")
    if args.variant == "edit":
        if len(images) > 1:
            pass
        image_arg = images[0]
    else:
        image_arg = images if len(images) > 1 else images[0]
    for i, im in enumerate(images):
        pass

    generator = None
    if args.seed is not None:
        device_for_gen = "cpu" if args.cpu_offload else args.device
        generator = torch.Generator(device=device_for_gen).manual_seed(args.seed)

    call_kwargs = dict(
        image=image_arg,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        true_cfg_scale=args.cfg,
        generator=generator,
    )
    if getattr(pipe.transformer.config, "guidance_embeds", False):
        call_kwargs["guidance_scale"] = args.guidance
    if args.negative_prompt is not None:
        call_kwargs["negative_prompt"] = args.negative_prompt
    if args.height is not None:
        call_kwargs["height"] = args.height
    if args.width is not None:
        call_kwargs["width"] = args.width

    out = pipe(**call_kwargs)
    result = out.images[0]

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(save_path)


if __name__ == "__main__":
    main()
