"""Wall-clock timing for one distributed inference, excluding output files."""

import time

import torch
import torch.distributed as dist


def start_inference(device):
    torch.cuda.synchronize(device)
    dist.barrier()
    return time.perf_counter()


def finish_inference(start, device):
    # The rank decoding the image can finish well after the other stages.
    torch.cuda.synchronize(device)
    elapsed = torch.tensor(time.perf_counter() - start, device=device, dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()
