"""Two-rank Hunyuan runner test with synthetic layers and a counting scheduler.

Runs the real distributed control loop, VRA, reordering, compact transfers, block
caches and SPA. No model weights or data downloads are needed.
"""

import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_asympipe_hunyuan as runner
from hunyuan_image_3 import hunyuan_image_3_pipeline as pipeline
from hunyuan_image_3 import modeling_hunyuan_image_3 as modeling
from hunyuan_image_3.asympipe_attn import (
    forward_local_layers,
    forward_local_layers_asympipe,
)
from hunyuan_image_3.vra_detect import VRADetect

H, W = 16, 32
N = H * W
S = 1
D = 64
L = 2 * N + S + 1
steps = 9


class Scheduler:
    def __init__(self, **kwargs):
        pass

    def set_timesteps(self, n, device):
        self.timesteps = torch.arange(n, device=device, dtype=torch.float32)

    def scale_model_input(self, x, t):
        return x

    def step(self, pred, t, latents, **kwargs):
        return (torch.ones_like(latents) * (t + 1),)


class Attention:
    def forward(self, hidden_states, attention_mask, **kwargs):
        q = hidden_states.unsqueeze(1)
        k = q.new_zeros((2, 1, L, D))
        v = torch.zeros_like(k)
        v[:, :, -N:] = 1
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        # Only generated rows may attend to the last N keys.
        assert (out[:, :, 0] == 0).all()
        return out.squeeze(1)


class Layer:
    def __init__(self):
        self.self_attn = Attention()

    def __call__(self, x, **kw):
        return (self.self_attn.forward(x, **kw),)


class TinyModel:
    config = NS(
        vae_downsample_factor=1,
        vae={"latent_channels": 1},
        hidden_size=D,
        patch_size=1,
        max_position_embeddings=L,
    )
    generation_config = NS(flow_shift=1.0, diff_guidance_scale=2.5)

    def __init__(self):
        self.model = NS(layers=[Layer(), Layer()], wte=None)
        self.vae = NS(config=NS(), decode=self.decode)
        self.inputs = []

    def decode(self, x, **kwargs):
        time.sleep(0.05)
        return (x.repeat(1, 3, 1, 1),)

    def prepare_model_inputs(self, **kw):
        info = NS(
            image_height=H,
            image_width=W,
            token_height=H,
            token_width=W,
            image_token_length=N,
            add_timestep_token=True,
            add_guidance_token=False,
            add_timestep_r_token=False,
        )
        return dict(
            batch_gen_image_info=[info],
            cond_vae_images=torch.zeros(1, 1, H, W),
            input_ids=torch.zeros(2, N + S, dtype=torch.long),
            position_ids=torch.arange(N + S).repeat(2, 1),
        )

    def prepare_inputs_for_generation(self, ids, **kw):
        return kw

    def _prepare_attention_mask_for_generation(self, ids, *a):
        mask = torch.ones(2, 1, N + S, L, dtype=torch.bool, device=ids.device)
        mask[:, :, 0, -N:] = False
        return mask

    def _update_model_kwargs_for_generation(self, outputs, kw):
        return kw

    def cached_rope(self, n, device, rope_image_info, position_ids):
        m = position_ids.unsqueeze(-1).float()
        return m, m

    def ragged_final_layer(self, x, *a):
        v = x.new_ones((2, 1, H, W))
        v[:, :, :, ::2] = -1
        return v


def inputs(model, x, t, *a, **kw):
    model.inputs.append(x[0, 0, 0, 0].item())
    return x.new_zeros((2, N + S, D), dtype=torch.bfloat16), None, None


def main():
    rank = int(os.environ["RANK"])
    device = "cuda:" + os.environ["LOCAL_RANK"]
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl")
    assert dist.get_world_size() == 2
    try:
        m = TinyModel()
        runner._MODEL_CACHE = dict(
            model=m,
            rank=rank,
            world_size=2,
            local_rank=rank,
            device=device,
            is_first=rank == 0,
            is_last=rank == 1,
            num_layers=2,
            layer_start=rank,
            layer_end=rank + 1,
            forward_local_layers=forward_local_layers,
            forward_local_layers_asympipe=forward_local_layers_asympipe,
            VRADetect=VRADetect,
        )
        cases = [
            (1, False, False),
            (1, True, False),
            (4, False, False),
            (4, True, False),
            (4, True, True),
        ]
        for delta, spa, middle in cases:
            m.inputs.clear()
            with tempfile.TemporaryDirectory() as d:
                argv = [
                    "run",
                    "--prompt",
                    "test",
                    "--save",
                    d + "/out.png",
                    "--diff-infer-steps",
                    str(steps),
                    "--asympipe-warmup",
                    "2",
                    "--nonedit-interval",
                    str(delta),
                    "--use-spa" if spa else "--no-spa",
                ]
                if middle:
                    argv += ["--middle-full-sync"]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(pipeline, "FlowMatchDiscreteScheduler", Scheduler),
                    patch.object(modeling, "HunyuanStaticCache", NS),
                    patch.object(runner, "input_layers_forward", inputs),
                ):
                    result = runner.run_one(runner.parse_args())
                c = getattr(m.model.layers[rank].self_attn, "_spa_cache_ref", None)
                calls = c.calls if c is not None else 0
                if rank == 0:
                    print(
                        "CHECK",
                        delta,
                        spa,
                        middle,
                        "inputs",
                        m.inputs[1:],
                        "SPA calls",
                        calls,
                        flush=True,
                    )
                    assert m.inputs[1:] == list(range(1, steps)), m.inputs
                    assert result["latency_s"] >= 0.05
                expected = (
                    0 if not spa else (12 if delta == 1 else (6 if middle else 8))
                )
                assert calls == expected, (calls, expected)
                if spa:
                    assert c.static_hits > 0
                    assert c.fallbacks == 0
        if rank == 0:
            print(
                "PASS: Hunyuan feedback, masks, RDR/SPA flags, middle sync and decode timing"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
