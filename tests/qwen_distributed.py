"""Offline integration smoke test. Use torchrun with exactly two GPUs.
Real run_asympipe_qwen.main, scheduler, random two-block transformer and NCCL.
Replaces tokenizer and VAE with deterministic synthetic tensors. Never downloads a model.
"""

import base64
import os
import sys
import tempfile

import torch
from pathlib import Path
from types import SimpleNamespace as NS
from PIL import Image
from unittest.mock import patch

torch.set_num_threads(1)
torch.manual_seed(111)
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", QWEN_DISABLE_VIEWCAT="0"
)
stress = "--mixed" in sys.argv
base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base / "scripts"), str(base)]
import run_asympipe_qwen as qw
from qwen_image_edit import QwenImageEditPlusPipeline as Pipe
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.transformers.transformer_qwenimage import (
    QwenImageTransformer2DModel,
)

assert int(os.environ.get("WORLD_SIZE", "0")) == 2
rank = int(os.environ["RANK"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dt = torch.bfloat16
records = []


class Mini:
    def __init__(self):
        self.transformer = QwenImageTransformer2DModel(
            patch_size=2,
            in_channels=16,
            out_channels=4,
            num_layers=2,
            attention_head_dim=64,
            num_attention_heads=1,
            joint_attention_dim=32,
            axes_dims_rope=(16, 24, 24),
        ).to(dt)
        self.vae_scale_factor = 8
        self.vae = NS(
            to=lambda *a: None,
            dtype=dt,
            config=NS(latents_mean=[0] * 4, latents_std=[1] * 4, z_dim=4),
            decode=lambda z, **kw: (z[:, :3],),
        )
        self.image_processor = NS(
            resize=lambda img, *a: img,
            preprocess=lambda *a: torch.zeros(1, 3, 1, 1),
            postprocess=lambda *a, **k: [NS(save=lambda *a: None)],
        )
        self.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)

    def encode_prompt(self, **kw):
        prompt = kw["prompt"]
        if prompt != " ":
            self.current = prompt
        n = {"A": 18, "B": 24, " ": 7}[prompt]
        g = torch.Generator().manual_seed({"A": 101, "B": 102, " ": 77}[prompt])
        return torch.randn(1, n, 32, generator=g).to(kw["device"], dt), torch.ones(
            1, n, device=kw["device"], dtype=torch.long
        )

    def prepare_latents(self, images, b, c, h, w, dtype, device, generator, unused):
        gen = torch.randn(
            1, h * w // 256, 16, generator=generator, device=device, dtype=dtype
        )
        g = torch.Generator().manual_seed(33 if self.current == "B" else 99)
        cond = torch.randn(1, 4096, 16, generator=g).to(device, dtype)
        return gen, cond

    def _unpack_latents(self, z, h, w, vsf):
        records.append(z.detach().float().cpu())
        return z.reshape(1, 4, 1, h // 8, w // 8)


m = Mini()
orig = qw.install_asympipe_processor
sample = 0
snapshots = []
orig_proj = qw.last_rank_project


def capture(tr, hs, temb):
    out = orig_proj(tr, hs, temb)
    if rank == 1 and sample == 1 and hs.shape[1] == 32:
        snapshots.append(out.detach().clone())
    return out


def install(tr, cache):
    global sample
    sample += 1
    # On the last sample, check the clone reference implementation.
    if stress:
        os.environ["QWEN_DISABLE_VIEWCAT"] = "1" if sample == 6 else "0"
    return orig(tr, cache)


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    img = td / "blank.png"
    Image.new("RGB", (32, 32)).save(img)
    file = td / "example.tsv"
    with file.open("w") as f:
        for i, p in enumerate("BABABB"):
            print(
                i,
                i,
                i,
                "dummy",
                i,
                img,
                td / f"out{i}.png",
                128,
                128,
                base64.b64encode(p.encode()).decode(),
                sep="\t",
                file=f,
            )
    sys.argv = [
        "run_asympipe_qwen.py",
        "--model-id",
        "random-init-offline",
        "--manifest",
        str(file),
        "--negative-prompt",
        " ",
        "--steps",
        "40",
    ]
    if stress:
        sys.argv += ["--middle-full-sync", "24", "--kv-update-mode", "deferred"]
        # A controlled 50% mask makes both patches use compact transfers.
        qw.compute_velocity_cos_signal = lambda pred, *a, **kw: (
            torch.arange(pred.shape[1]) % 2
        ).float()
        orig_block = qw.run_local_blocks_cold_skip
        misses = []

        def count_miss(*a, **kw):
            layer = a[1]
            idx = kw["edit_idx_in_patch"]
            if (
                rank == 1
                and idx is not None
                and 0 < idx.numel() < a[3].shape[1]
                and not kw["is_refresh_step"]
                and (layer, kw["patch_idx"]) not in kw["cache"].block_output
            ):
                misses.append((sample, kw["patch_idx"]))
            return orig_block(*a, **kw)

        qw.run_local_blocks_cold_skip = count_miss
    with (
        patch.object(Pipe, "from_pretrained", return_value=m),
        patch.object(qw, "install_asympipe_processor", install),
        patch.object(qw, "last_rank_project", capture),
    ):
        qw.main()
if rank == 0:
    assert len(records) == 6
    assert all(z.isfinite().all() for z in records)
    for i in (2, 4, 5):
        torch.testing.assert_close(records[i], records[0], rtol=0, atol=0)
    print(
        "PASS: repeated B is identical and all six final latents are finite", flush=True
    )
if rank == 1:
    if stress:
        assert not misses, misses
        print("PASS: all compact receives have a block cache", flush=True)
    else:
        assert len(snapshots) == 28 * 4, len(snapshots)
        x = torch.stack(snapshots).float().reshape(28, 2, 2, -1)
        d = (x[:, 0] - x[:, 1]).abs().flatten(1).amax(1)
        assert (d > 0).all(), d
        print("PASS: distinct CFG branches on all 28 async steps", flush=True)
