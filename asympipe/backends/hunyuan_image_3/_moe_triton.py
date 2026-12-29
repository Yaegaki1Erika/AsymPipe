"""Grouped expert projections for frozen BF16 Hunyuan layers."""

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

COMPILE_ERRORS = (CompilationError, OutOfResources)


@triton.jit
def _expert_mm(
    X,
    W,
    Y,
    Slots,
    Ends,
    Blocks,
    Experts,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    UP: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles = N // BN
    block = pid // tiles
    expert = tl.load(Experts + block)
    # The launch uses an upper bound to avoid reading the block count on CPU.
    if expert >= E:
        return
    prev = tl.load(Blocks + expert - 1, mask=expert > 0, other=0)
    start = tl.load(Ends + expert - 1, mask=expert > 0, other=0)
    end = tl.load(Ends + expert)
    row = start + (block - prev) * BM + tl.arange(0, BM)
    col = (pid % tiles) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    # Gather directly from the token sequence on input. The down projection
    # scatters back to the original top-k order without a separate copy.
    slot = tl.load(Slots + row, mask=row < end, other=0).to(tl.int32)
    if UP:
        src = slot // TOP
        dst = row
    else:
        src = row
        dst = slot
    x = X + src[:, None] * K + inner[None, :]
    w = W + expert.to(tl.int64) * N * K + col[:, None] * K + inner[None, :]
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(0, K // BK):
        a = tl.load(x + j * BK, mask=row[:, None] < end, other=0.0)
        b = tl.load(w + j * BK)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Y + dst[:, None] * N + col[None, :], acc, mask=row[:, None] < end)


@triton.jit
def _swiglu(X, Y, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = (i // D) * (2 * D) + i % D
    x = tl.load(X + off)
    z = tl.load(X + off + D).to(tl.float32)
    # The second half is the SiLU input in HunyuanMLP.
    act = (z * tl.sigmoid(z)).to(x.dtype)
    tl.store(Y + i, x * act)


@triton.jit
def _combine(X, Gates, Y, D: tl.constexpr, TOP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    token = pid // (D // BLOCK)
    col = (pid % (D // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    route = token * TOP + tl.arange(0, TOP)
    weight = tl.load(Gates + route)
    x = tl.load(X + route[:, None] * D + col[None, :])
    products = (weight[:, None] * x).to(x.dtype)
    tl.store(Y + token * D + col, tl.sum(products.to(tl.float32), 0))


def _pack(weights):
    # Keep the existing Parameters and state_dict keys. The expert slices
    # share the packed storage, so there is no second persistent weight copy.
    packed = torch.stack(weights)
    for weight, view in zip(weights, packed.unbind()):
        weight.set_(view)
    return packed


@torch.no_grad()
def prepare(layer):
    """Pack one local layer after loading and sharding the inference model."""
    if layer.training or layer.moe_topk not in (1, 2, 4, 8) or not layer.experts:
        return None
    up, down = [], []
    for expert in layer.experts:
        a, b = expert.gate_and_up_proj, expert.down_proj
        if (
            expert.hidden_act != "silu"
            or type(a) is not torch.nn.Linear
            or type(b) is not torch.nn.Linear
            or a.bias is not None
            or b.bias is not None
        ):
            return None
        up.append(a.weight)
        down.append(b.weight)
    device = up[0].device
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    width, inner = down[0].shape
    if width % 128 or inner % 128 or min(width, inner) == 0:
        return None
    for a, b in zip(up, down):
        if a.shape != (2 * inner, width) or b.shape != (width, inner):
            return None
        if any(w.dtype != torch.bfloat16 or w.device != device for w in (a, b)):
            return None
    if len({w.data_ptr() for w in up + down}) != len(up) + len(down):
        return None
    bounds = torch.arange(1, len(up) + 1, device=device, dtype=torch.int32)
    return _pack(up), _pack(down), bounds


def run(packed, tokens, idx, gates):
    up, down, bounds = packed
    rows, top = idx.shape
    experts, width, inner = down.shape
    routes = idx.numel()
    if (
        not routes
        or tokens.dtype != up.dtype
        or tokens.device != up.device
        or tokens.shape != (rows, width)
        or gates.shape != idx.shape
        or routes * max(width, 2 * inner) >= 2**31 - 64 * max(width, 2 * inner)
    ):
        return None

    # All segment boundaries remain on the GPU, including empty experts.
    bm = 16 if routes <= 16 * experts else (32 if routes <= 32 * experts else 64)
    ids, slots = idx.reshape(-1).int().sort(stable=True)
    ends = torch.searchsorted(ids, bounds, out_int32=True)
    counts = ends.diff(prepend=ends.new_zeros(1))
    blocks = ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)
    capacity = (routes + experts * (bm - 1)) // bm
    tile_ids = torch.arange(capacity, device=tokens.device, dtype=torch.int32)
    tile_experts = torch.searchsorted(blocks, tile_ids, out_int32=True, right=True)

    def project(x, w, is_up):
        _, n, k = w.shape
        y = x.new_empty((routes, n))
        _expert_mm[(capacity * (n // 128),)](
            x,
            w,
            y,
            slots,
            ends,
            blocks,
            tile_experts,
            experts,
            n,
            k,
            top,
            bm,
            128,
            64,
            is_up,
            num_warps=4,
            num_stages=3,
        )
        return y

    both = project(tokens.contiguous(), up, True)
    hidden = tokens.new_empty((routes, inner))
    block = min(1024, inner & -inner)
    _swiglu[(hidden.numel() // block,)](both, hidden, inner, block, num_warps=4)
    del both
    routed = project(hidden, down, False)
    del hidden
    result = torch.empty_like(tokens, memory_format=torch.contiguous_format)
    block = min(512, width & -width)
    _combine[(result.numel() // block,)](
        routed, gates.contiguous(), result, width, top, block, num_warps=4
    )
    return result
