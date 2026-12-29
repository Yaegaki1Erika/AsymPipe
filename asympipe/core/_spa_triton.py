"""Forward-only CUDA kernels for unmasked source-partitioned attention."""

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

COMPILE_ERRORS = (CompilationError, OutOfResources)


@triton.jit(do_not_specialize=["M", "N"])
def _spa_fwd(
    Q,
    K,
    V,
    Cached,
    LSE,
    Out,
    M,
    N,
    scale,
    qb,
    qh,
    qm,
    kb,
    kh,
    kn,
    vb,
    vh,
    vn,
    cb,
    ch,
    cm,
    lb,
    lh,
    lm,
    ob,
    oh,
    om,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVEN_N: tl.constexpr,
    REFRESH: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    h = group // SPLITS
    split = tl.program_id(1) % SPLITS
    b = tl.program_id(2).to(tl.int64)
    rows = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    cols = tl.arange(0, BN).to(tl.int64)
    d = tl.arange(0, D)
    q_ptr = Q + b * qb + h * qh + rows[:, None] * qm + d[None, :]
    k_ptr = K + b * kb + h * kh + cols[:, None] * kn + d[None, :]
    v_ptr = V + b * vb + h * vh + cols[:, None] * vn + d[None, :]
    l_ptr = LSE + b * lb + group * lh + rows * lm
    out_ptr = Out + b * ob + group * oh + rows[:, None] * om + d[None, :]
    q = tl.load(q_ptr, mask=rows[:, None] < M, other=0.0)
    log2e: tl.constexpr = 1.4426950408889634
    qk_scale = scale * log2e
    if REFRESH:
        m = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.full((BM,), 0.0, tl.float32)
        acc = tl.full((BM, D), 0.0, tl.float32)
    else:
        c_ptr = Cached + b * cb + h * ch + rows[:, None] * cm + d[None, :]
        # A normalized cached output and log partition function represent
        # one virtual key with unit mass at its own logit.
        m = tl.load(l_ptr, mask=rows < M, other=-float("inf")) * log2e
        denom = (m != -float("inf")).to(tl.float32)
        acc = tl.load(c_ptr, mask=rows[:, None] < M, other=0.0).to(tl.float32)
        acc = tl.where(denom[:, None] > 0.0, acc, 0.0)
    # Interleave KV tiles across splits so the longest split has at
    # most one additional tile. Every split owns at least one tile.
    for j in range(split, tl.cdiv(N, BN), SPLITS):
        if EVEN_N:
            k = tl.load(k_ptr + j.to(tl.int64) * BN * kn)
            v = tl.load(v_ptr + j.to(tl.int64) * BN * vn)
        else:
            valid = j * BN + cols < N
            k = tl.load(k_ptr + j.to(tl.int64) * BN * kn, mask=valid[:, None], other=0.0)
            v = tl.load(v_ptr + j.to(tl.int64) * BN * vn, mask=valid[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k))
        if not EVEN_N:
            scores = tl.where(valid[None, :], scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 1) * qk_scale)
        p = tl.exp2(scores * qk_scale - new_m[:, None])
        factor = tl.exp2(m - new_m)
        denom = denom * factor + tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v, acc * factor[:, None])
        m = new_m
    if REFRESH:
        tl.store(l_ptr, m * 0.6931471805599453 + tl.log(denom), mask=rows < M)
    tl.store(out_ptr, acc * (1.0 / denom)[:, None], mask=rows[:, None] < M)


@triton.jit(do_not_specialize=["M"])
def _merge_fwd(
    A,
    LA,
    B,
    LB,
    Out,
    LOut,
    M,
    ab,
    ah,
    am,
    lab,
    lah,
    lam,
    bb,
    bh,
    bm,
    lbb,
    lbh,
    lbm,
    ob,
    oh,
    om,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    i = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, D)
    valid = i < M
    if A is None:
        peak = tl.full((BLOCK,), -float("inf"), tl.float32)
        total = tl.full((BLOCK,), 0.0, tl.float32)
        value = tl.full((BLOCK, D), 0.0, tl.float32)
    else:
        peak = tl.load(LA + b * lab + h * lah + i * lam, valid, other=0.0)
        a = tl.load(A + b * ab + h * ah + i[:, None] * am + d[None, :], valid[:, None], other=0.0)
        total = (peak != -float("inf")).to(tl.float32)
        value = tl.where(total[:, None] > 0, a.to(tl.float32), 0.0)
    for part in tl.static_range(SPLITS):
        group = h * SPLITS + part
        lse = tl.load(LB + b * lbb + group * lbh + i * lbm, valid, other=0.0)
        z = tl.load(
            B + b * bb + group * bh + i[:, None] * bm + d[None, :], valid[:, None], other=0.0
        )
        new_peak = tl.maximum(peak, lse)
        safe = tl.where(new_peak == -float("inf"), 0.0, new_peak)
        old_weight = tl.exp(peak - safe)
        new_weight = tl.exp(lse - safe)
        total = total * old_weight + new_weight
        value = value * old_weight[:, None] + z.to(tl.float32) * new_weight[:, None]
        peak = new_peak
    value = value * tl.where(total > 0.0, 1.0 / total, 0.0)[:, None]
    tl.store(Out + b * ob + h * oh + i[:, None] * om + d[None, :], value, valid[:, None])
    if WRITE_LSE:
        tl.store(LOut + (b * tl.num_programs(1) + h) * M + i, peak + tl.log(total), valid)


def _output(x, seq_first):
    b, h, m, d = x.shape
    if seq_first:
        return x.new_empty((b, m, h, d)).transpose(1, 2)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _combine(a, la, b, lb, out, write_lse, splits):
    batch, h, m, d = out.shape
    lout = lb.new_empty((batch, h, m)) if write_lse else None
    block = 16 if splits == 1 else 8
    _merge_fwd[(triton.cdiv(m, block), h, batch)](
        a,
        la,
        b,
        lb,
        out,
        lout,
        m,
        *(a.stride()[:3] if a is not None else (0, 0, 0)),
        *(la.stride() if la is not None else (0, 0, 0)),
        *b.stride()[:3],
        *lb.stride(),
        *out.stride()[:3],
        d,
        block,
        write_lse,
        splits,
        num_warps=4 if splits == 1 else 2,
    )
    return out, lout


def attention(q, k, v, cached, lse, scale, seq_first, splits):
    b, h, m, d = q.shape
    n = k.shape[2]
    bm, bn = 64, 64
    out = _output(q, seq_first)
    # Single-pass attention seeds the accumulator from the static cache.
    # Split attention incorporates that cache exactly once in the reduction.
    refresh = cached is None
    save_partial = refresh or splits > 1
    seed = None if save_partial else cached
    output = out if splits == 1 else q.new_empty((b, h * splits, m, d), dtype=torch.float32)
    log_mass = q.new_empty((b, h * splits, m), dtype=torch.float32) if save_partial else lse
    with torch.cuda.device(q.device):
        _spa_fwd[(triton.cdiv(m, bm), h * splits, b)](
            q,
            k,
            v,
            seed,
            log_mass,
            output,
            m,
            n,
            scale,
            *q.stride()[:3],
            *k.stride()[:3],
            *v.stride()[:3],
            *(seed.stride()[:3] if seed is not None else (0, 0, 0)),
            *log_mass.stride(),
            *output.stride()[:3],
            d,
            bm,
            bn,
            n % bn == 0,
            save_partial,
            splits,
            num_warps=4,
            num_stages=3,
        )
        if splits > 1:
            out, log_mass = _combine(cached, lse, output, log_mass, out, refresh, splits)
    return (out, log_mass) if refresh else out


def merge(a, la, b, lb, seq_first=False, write_lse=False):
    with torch.cuda.device(a.device):
        return _combine(a, la, b, lb, _output(a, seq_first), write_lse, 1)
