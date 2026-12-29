"""Synthetic BF16 Hunyuan decoder benchmark. No pretrained weights needed."""

import argparse
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_asympipe_hunyuan import AsymPipeSPACache
from hunyuan_image_3 import modeling_hunyuan_image_3 as model
from hunyuan_image_3 import spa_attn as spa


class KV:
    def __init__(self, length):
        self.k, self.v = torch.randn(2, 2, 8, length, 128, device="cuda", dtype=torch.bfloat16)

    def update(self, k, v, layer_idx, kwargs):
        pos = kwargs["cache_position"]
        self.k.index_copy_(2, pos, k)
        self.v.index_copy_(2, pos, v)
        return self.k, self.v


def make_layer():
    config = model.HunyuanImage3Config(
        hidden_size=4096,
        intermediate_size=3072,
        num_attention_heads=32,
        num_key_value_heads=8,
        attention_head_dim=128,
        num_experts=64,
        moe_topk=8,
        moe_intermediate_size=3072,
        use_mixed_mlp_moe=True,
        num_shared_expert=1,
        hidden_act="silu",
        use_qk_norm=True,
        rope_scaling={"type": "custom"},
        moe_impl="eager",
        norm_type="rms",
    )
    config._attn_implementation = "sdpa"
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            layer = model.HunyuanImage3DecoderLayer(config, 0).eval()
    finally:
        torch.set_default_dtype(default)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if not layer.mlp.prepare_triton_experts():
        raise RuntimeError("Triton expert kernels unavailable for this configuration")
    torch.cuda.synchronize()
    print(
        f"Pack {time.perf_counter()-start:.4f}s, extra peak {(torch.cuda.max_memory_allocated()-before)/2**20:.1f} MiB",
        file=sys.stderr,
    )
    return layer


def bench(layer, queries, args):
    n = 4096
    length = 2 * n + 129
    config = spa.SPAConfig(cond_edit_interval=20, cond_nonedit_interval=20, gen_nonedit_interval=1)
    cache = AsymPipeSPACache(7, 4, 50)
    cache.attach_detection(torch.ones(n, dtype=torch.bool), (64, 64))
    spa.apply_spa_attention(NS(model=NS(layers=[layer])), cache, config)
    patch = queries + 1
    x = torch.randn(2, patch, 4096, device="cuda", dtype=torch.bfloat16)
    phase = torch.randn(2, patch, 128, device=x.device)
    mask = torch.ones(2, 1, patch, length, dtype=torch.bool, device=x.device)
    mask[:, :, 0, -n:] = False
    kw = dict(
        attention_mask=mask,
        position_ids=torch.arange(length - n - 1, length - n + queries, device=x.device),
        past_key_value=KV(length),
        custom_pos_emb=(phase.cos(), phase.sin()),
        mode="gen_image",
        first_step=False,
        use_cache=True,
    )
    modes = ["eager", "optimized"]
    if args.part == "layer":
        modes.append("moe_only")
    times = {m: [] for m in modes}
    outputs = {}
    peak = {}
    caches = {m: {} for m in modes}

    def select(mode):
        layer.mlp.moe_impl = "eager" if mode == "eager" else "triton"
        layer.self_attn._spa_cache = caches[mode]
        config.compact_kv = mode == "optimized"

    def run():
        if args.part == "moe":
            return layer.mlp(x)
        if args.part == "attention":
            return layer.self_attn(x, **kw)[0]
        return layer(x, **kw)[0]

    cache.set_step(8, "cache")
    for name in modes:
        select(name)
        for _ in range(3):
            outputs[name] = run()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run()
        peak[name] = (torch.cuda.max_memory_allocated() - before) / 2**20
    for i in range(args.rounds):
        random.shuffle(modes)
        for name in modes:
            select(name)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                run()
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1000 / args.iters)
    ref = outputs["eager"].float()
    for name, vals in times.items():
        diff = outputs[name].float() - ref
        ms = statistics.median(vals)
        print(
            f"{args.part},{queries},{name},{ms:.4f},{statistics.median(times['eager'])/ms:.3f},"
            f"{peak[name]:.3f},{diff.abs().max().item():.8f},{(diff.norm()/ref.norm()).item():.8f}",
            flush=True,
        )
        if not torch.isfinite(diff).all():
            raise RuntimeError("non-finite outputs")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("moe", "attention", "layer"), default="layer")
    parser.add_argument("--queries", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=3)
    args = parser.parse_args()
    if min(*args.queries, args.iters, args.rounds) < 1 or max(args.queries) > 4096:
        parser.error("Use 1 to 4096 image tokens and positive iteration counts")
    random.seed(19)
    torch.manual_seed(19)
    layer = make_layer()
    print("part,image_queries,mode,median_ms,speedup,extra_MiB,max_abs,rel_l2")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for queries in args.queries:
            bench(layer, queries, args)


if __name__ == "__main__":
    main()
