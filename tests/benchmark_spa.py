"""Time repeated SPA calls on synthetic CUDA inputs, without model weights."""

import argparse
import random
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "asympipe"), str(ROOT / "asympipe/backends")]

from asympipe.backends.qwen_image_edit import spa_attn as qs
from asympipe.core import spa_kernels as kernels
from hunyuan_image_3 import spa_attn as hs


def make_case(model, m, n, d, refresh):
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    if model == "qwen":
        q = rand(1, m, 24, d)
        k, v = rand(2, 1, 128 + 2 * n, 24, d)
        c = qs.QwenSPAContext()
        c.txt_seq, c.gen_seq, c.cond_seq = 128, n, n
        c.cfg = qs.QwenSPAConfig(enabled=True, text_interval=5, cond_interval=2)

        def run(mode):
            c.cfg.kernel = mode
            c.step_idx += int(refresh)
            return qs.spa_attention(q, k, v, ctx=c)

    else:
        q = rand(2, 32, m, d)
        k, v = rand(2, 2, 32, 129 + 2 * n, d)
        c = hs._SPAContext()
        c.cfg = hs.SPAConfig(
            cond_edit_interval=20,
            cond_nonedit_interval=20,
            gen_nonedit_interval=1,
            min_q_tokens=1,
            min_saved_kv_tokens=1,
        )
        c.attn = NS()
        c.cache = NS(_detect_lat_hw=(1, n), current_step=0, static_hits=0, _n_special_tokens=1)

        def run(mode):
            c.cfg.kernel = mode
            c.cache.current_step += int(refresh)
            return hs._spa_compute_three(q, k, v, None, None, c)

    return run


def measure(model, m, args):
    run = make_case(model, m, args.kv, args.dim, args.refresh)
    modes = ["native", "merge", "triton", "auto"]
    times = {name: [] for name in modes}
    peak = {}
    error = {}
    ref = run("native").float()
    for name in modes:
        # A full period aligns the source refresh schedules across modes.
        for _ in range(20 if args.refresh else 4):
            out = run(name)
        torch.cuda.synchronize()
        error[name] = (out.float() - ref).abs().max().item()
        del out
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        for _ in range(20 if args.refresh else 1):
            run(name)
        peak[name] = (torch.cuda.max_memory_allocated() - before) / 2**20
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(args.rounds):
        random.shuffle(modes)
        for name in modes:
            start.record()
            for _ in range(args.iters):
                run(name)
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000 / args.iters)
    median = {name: statistics.median(t) for name, t in times.items()}
    for name in median:
        print(
            f"{model},{m},{args.kv},{args.dim},{name},{median[name]:.2f},"
            f"{median['native']/median[name]:.3f},{peak[name]:.3f},{error[name]:.7f}",
            flush=True,
        )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("qwen", "hunyuan", "both"), default="both")
    ap.add_argument("--queries", type=int, nargs="+")
    ap.add_argument("--kv", type=int, default=4096)
    ap.add_argument("--dim", type=int, choices=(64, 128), default=128)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument(
        "--refresh", action="store_true", help="Include periodic static cache refreshes."
    )
    args = ap.parse_args()
    if min(args.kv, args.rounds, args.iters, *(args.queries or [1])) < 1 or (
        args.refresh and args.iters % 20
    ):
        ap.error("Use positive sizes and a multiple of 20 iterations with --refresh.")
    if not torch.cuda.is_available() or kernels._backend(torch.device("cuda", 0)) is None:
        ap.error("Requires Triton and an SM80+ CUDA device.")
    random.seed(19)
    torch.manual_seed(19)
    print("model,queries,gen_kv,head_dim,kernel,median_us,speedup,extra_MiB,max_abs")
    for model in (["qwen", "hunyuan"] if args.model == "both" else [args.model]):
        for m in args.queries or ([32, 64, 128, 256, 512] if model == "qwen" else [128, 256, 512]):
            measure(model, m, args)


if __name__ == "__main__":
    main()
