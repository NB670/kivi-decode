"""Split-K ("Flash-Decoding") attention for one query token, in Triton.

Each program of the partial kernel owns one KV head and one contiguous chunk of
the sequence. It loads every query head that shares that KV head (GQA), so each
K and V byte is read from DRAM once. It runs an online softmax over its chunk
and writes three partial results: the running max ``m``, the running sum ``l``
and the unnormalised output ``acc``. A second, tiny kernel combines the splits.

Splitting the sequence is what fills the GPU at batch 1: with 32 heads and no
split there would be only 32 programs for 100+ SMs.
"""
import math
import os

import torch
import triton
import triton.language as tl

BLOCK_N = 64  # tokens per tile
MAX_SPLITS = 64
TOKENS_PER_SPLIT = 512


def _configs():
    """Pipeline depth and warp count, tuned per GPU.

    Triton pipelines 3 stages by default on sm80+. The KIVI loop loads six tiles
    per step (packed bytes, scales and zeros for K and V), so at head dim 128 that
    needs 139 KB of shared memory: fine on A100 (163 KB), over the limit on L40S
    (99 KB). The autotuner drops configs that raise OutOfResources. The CPU
    interpreter gets one config, which skips benchmarking.
    """
    if os.environ.get("TRITON_INTERPRET") == "1":
        return [triton.Config({}, num_stages=1, num_warps=4)]
    return [triton.Config({}, num_stages=s, num_warps=w) for s in (1, 2, 3) for w in (2, 4, 8)]


# One tuning per (head dim, query block, bits, split size, length): a config tuned on a short,
# L2-resident cache was 30% slower at 16K. Batch is not in the key; the kernels only write their outputs, so reruns are safe.
_autotune = triton.autotune(configs=_configs(), key=["D", "QB", "chunk", "length"])
_autotune_kivi = triton.autotune(configs=_configs(), key=["D", "QB", "BITS", "chunk", "q_len"])


def _num_splits(length: int, num_splits: int | None) -> int:
    if num_splits is None:
        num_splits = math.ceil(length / TOKENS_PER_SPLIT)
    return max(1, min(MAX_SPLITS, num_splits))


def _chunk(length: int, splits: int, multiple: int) -> int:
    """Tokens per split, rounded up to a multiple of ``multiple``."""
    per = math.ceil(length / splits) if length else 0
    return max(multiple, math.ceil(per / multiple) * multiple)


@triton.jit
def _attend_tile(q, k, v, valid, m, l, acc, sm_scale, QB: tl.constexpr):
    """One online-softmax step. q (QB, D) fp16, k/v (BLOCK_N, D) fp16, valid (BLOCK_N,).

    With one query row (MHA) the products are a broadcast multiply and a reduction.
    tl.dot would need the row padded to 16, wasting 15/16 of the work, and on
    Turing (sm75) Triton lowers tl.dot to FMAs, not tensor cores, so that waste is
    the whole cost: 4.4x slower on an RTX 6000.
    """
    if QB == 1:
        qk = tl.sum(q.to(tl.float32)[:, None, :] * k.to(tl.float32)[None, :, :], 2) * sm_scale
    else:
        qk = tl.dot(q, tl.trans(k)) * sm_scale
    qk = tl.where(valid[None, :], qk, float("-inf"))
    m_new = tl.maximum(m, tl.max(qk, 1))
    alpha = tl.exp(m - m_new)
    p = tl.exp(qk - m_new[:, None])
    l = l * alpha + tl.sum(p, 1)
    if QB == 1:
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v.to(tl.float32)[None, :, :], 1)
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
    return m_new, l, acc


@triton.jit
def _store_partial(M, Lsum, Acc, m, l, acc, b, hkv, slot, Hq, S, GROUPS,
                   QB: tl.constexpr, D: tl.constexpr):
    rows = tl.arange(0, QB)
    d = tl.arange(0, D)
    hq = hkv * GROUPS + rows
    row_ok = rows < GROUPS
    idx = (b * Hq + hq) * S + slot
    tl.store(M + idx, m, mask=row_ok)
    tl.store(Lsum + idx, l, mask=row_ok)
    tl.store(Acc + idx[:, None] * D + d[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _load_q(Q, b, hkv, Hq, GROUPS, QB: tl.constexpr, D: tl.constexpr):
    rows = tl.arange(0, QB)
    d = tl.arange(0, D)
    hq = hkv * GROUPS + rows
    return tl.load(Q + (b * Hq + hq)[:, None] * D + d[None, :], mask=(rows < GROUPS)[:, None], other=0.0)


@_autotune
@triton.jit
def _fp16_partial_kernel(Q, K, V, M, Lsum, Acc,
                         length, chunk, Hq, Hkv, GROUPS, S, sm_scale,
                         D: tl.constexpr, QB: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    b = pid // Hkv
    hkv = pid % Hkv

    q = _load_q(Q, b, hkv, Hq, GROUPS, QB, D)
    d = tl.arange(0, D)
    kv_base = (b * Hkv + hkv).to(tl.int64) * length * D

    m = tl.full([QB], float("-inf"), tl.float32)
    l = tl.zeros([QB], tl.float32)
    acc = tl.zeros([QB, D], tl.float32)

    start = split * chunk
    end = tl.minimum(start + chunk, length)
    for n0 in range(start, end, BLOCK):
        offs = n0 + tl.arange(0, BLOCK)
        valid = offs < end
        ptr = kv_base + offs[:, None] * D + d[None, :]
        k = tl.load(K + ptr, mask=valid[:, None], other=0.0)
        v = tl.load(V + ptr, mask=valid[:, None], other=0.0)
        m, l, acc = _attend_tile(q, k, v, valid, m, l, acc, sm_scale, QB)

    _store_partial(M, Lsum, Acc, m, l, acc, b, hkv, split, Hq, S, GROUPS, QB, D)


@triton.jit
def _reduce_kernel(M, Lsum, Acc, Out, S, D: tl.constexpr, S_PAD: tl.constexpr):
    row = tl.program_id(0)  # one (batch, query head)
    s = tl.arange(0, S_PAD)
    d = tl.arange(0, D)
    ok = s < S
    m = tl.load(M + row * S + s, mask=ok, other=float("-inf"))
    l = tl.load(Lsum + row * S + s, mask=ok, other=0.0)
    acc = tl.load(Acc + (row * S + s)[:, None] * D + d[None, :], mask=ok[:, None], other=0.0)
    m_max = tl.max(m, 0)
    w = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_max))  # empty splits weigh 0
    out = tl.sum(acc * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(Out + row * D + d, out.to(tl.float16))


def _alloc_partials(B, Hq, S, D, device):
    m = torch.empty(B, Hq, S, device=device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty(B, Hq, S, D, device=device, dtype=torch.float32)
    return m, l, acc


def _reduce_partials(m: torch.Tensor, l: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
    """Combine split-K partials into (B, Hq, 1, D) fp16. Splits with no tokens have m=-inf, l=0."""
    B, Hq, S, D = acc.shape
    out = torch.empty(B, Hq, 1, D, device=acc.device, dtype=torch.float16)
    _reduce_kernel[(B * Hq,)](m, l, acc, out, S, D=D, S_PAD=triton.next_power_of_2(S))
    return out


def _query_block(groups: int, capability: tuple[int, int]) -> int:
    """Query rows per program. tl.dot needs at least 16 rows, so MHA pads 1 row to 16.

    On sm80+ that padded tensor-core dot is still the fastest MHA path (the single-row
    path measured 10-17% slower for KIVI on L40S). On sm75, Triton lowers tl.dot to
    FMAs, the padding costs 16x the work, and the dot-free single-row path is ~3x faster.
    """
    if groups == 1 and capability < (8, 0):
        return 1
    return max(16, triton.next_power_of_2(groups))


def _device_query_block(groups: int, device: torch.device) -> int:
    if device.type != "cuda":  # Triton interpreter on CPU: exercise the single-row path
        return _query_block(groups, (7, 5))
    return _query_block(groups, torch.cuda.get_device_capability(device))


def _check_shapes(q, Hkv, D):
    B, Hq, one, Dq = q.shape
    if one != 1:
        raise ValueError(f"decode expects one query token, got {one}")
    if Dq != D or D not in (64, 128):
        raise ValueError(f"head dim must be 64 or 128 and match K/V, got q={Dq} kv={D}")
    if Hq % Hkv:
        raise ValueError(f"query heads {Hq} must be a multiple of KV heads {Hkv}")
    return B, Hq


def decode_fp16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_splits: int | None = None) -> torch.Tensor:
    """Attention of one query token over an fp16 KV cache.

    q: (B, Hq, 1, D) fp16. k, v: (B, Hkv, L, D) fp16 with Hq % Hkv == 0.
    Returns (B, Hq, 1, D) fp16. No causal mask: the query attends to every cached token.
    """
    _, Hkv, length, D = k.shape
    B, Hq = _check_shapes(q, Hkv, D)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    S = _num_splits(length, num_splits)
    chunk = _chunk(length, S, BLOCK_N)
    groups = Hq // Hkv
    m, l, acc = _alloc_partials(B, Hq, S, D, q.device)
    _fp16_partial_kernel[(B * Hkv, S)](
        q, k, v, m, l, acc, length, chunk, Hq, Hkv, groups, S, 1.0 / math.sqrt(D),
        D=D, QB=_device_query_block(groups, q.device), BLOCK=BLOCK_N,
    )
    return _reduce_partials(m, l, acc)


@_autotune_kivi
@triton.jit
def _kivi_partial_kernel(Q, Kp, Ks, Kz, Vp, Vs, Vz, Kr, Vr, M, Lsum, Acc,
                         q_len, res_len, cap, res_cap, chunk, Hq, Hkv, GROUPS, S, sm_scale,
                         D: tl.constexpr, QB: tl.constexpr, BLOCK: tl.constexpr,
                         BITS: tl.constexpr, G: tl.constexpr):
    """Splits 0..S-2 read the packed region; split S-1 reads the fp16 residual window."""
    pid = tl.program_id(0)
    split = tl.program_id(1)
    b = pid // Hkv
    hkv = pid % Hkv
    bh = (b * Hkv + hkv).to(tl.int64)

    q = _load_q(Q, b, hkv, Hq, GROUPS, QB, D)
    d = tl.arange(0, D)
    m = tl.full([QB], float("-inf"), tl.float32)
    l = tl.zeros([QB], tl.float32)
    acc = tl.zeros([QB, D], tl.float32)

    if split < S - 1:
        # Every tensor is loaded in its stored shape (contiguous, vectorisable) and
        # expanded in registers. Gathering per element instead made the loop
        # load-instruction bound: 2-bit ran no faster than 4-bit.
        W: tl.constexpr = D * BITS // 8      # packed bytes per token
        P: tl.constexpr = 8 // BITS          # planes: element d = p * W + c sits in byte c at bit p * BITS
        NG: tl.constexpr = BLOCK // G        # K scale rows per tile
        DG: tl.constexpr = D // G            # V scales per token
        MASK: tl.constexpr = (1 << BITS) - 1
        c = tl.arange(0, W)
        shifts = tl.arange(0, P) * BITS
        kp_base = bh * cap * W
        ks_base = bh * (cap // G) * D
        vs_base = bh * cap * DG
        start = split * chunk
        end = tl.minimum(start + chunk, q_len)  # start, chunk and q_len are multiples of G
        for n0 in range(start, end, BLOCK):
            offs = n0 + tl.arange(0, BLOCK)
            valid = offs < end
            vm = valid[:, None]
            # K: per-channel scale, one row of scales per group of G tokens
            kb = tl.load(Kp + kp_base + offs[:, None] * W + c[None, :], mask=vm, other=0).to(tl.int32)
            kq = tl.reshape((kb[:, None, :] >> shifts[None, :, None]) & MASK, (BLOCK, D)).to(tl.float32)
            grp = n0 // G + tl.arange(0, NG)
            g_ok = (grp * G < end)[:, None]
            ks_ptr = ks_base + grp[:, None] * D + d[None, :]
            ks = tl.load(Ks + ks_ptr, mask=g_ok, other=0.0).to(tl.float32)
            kz = tl.load(Kz + ks_ptr, mask=g_ok, other=0.0).to(tl.float32)
            ks = tl.reshape(tl.broadcast_to(ks[:, None, :], (NG, G, D)), (BLOCK, D))
            kz = tl.reshape(tl.broadcast_to(kz[:, None, :], (NG, G, D)), (BLOCK, D))
            k = (kq * ks + kz).to(tl.float16)
            # V: per-token scale, one scale per group of G channels
            vb = tl.load(Vp + kp_base + offs[:, None] * W + c[None, :], mask=vm, other=0).to(tl.int32)
            vq = tl.reshape((vb[:, None, :] >> shifts[None, :, None]) & MASK, (BLOCK, D)).to(tl.float32)
            vs_ptr = vs_base + offs[:, None] * DG + tl.arange(0, DG)[None, :]
            vs = tl.load(Vs + vs_ptr, mask=vm, other=0.0).to(tl.float32)
            vz = tl.load(Vz + vs_ptr, mask=vm, other=0.0).to(tl.float32)
            vs = tl.reshape(tl.broadcast_to(vs[:, :, None], (BLOCK, DG, G)), (BLOCK, D))
            vz = tl.reshape(tl.broadcast_to(vz[:, :, None], (BLOCK, DG, G)), (BLOCK, D))
            v = (vq * vs + vz).to(tl.float16)
            m, l, acc = _attend_tile(q, k, v, valid, m, l, acc, sm_scale, QB)
    else:
        r_base = bh * res_cap * D
        for n0 in range(0, res_len, BLOCK):
            offs = n0 + tl.arange(0, BLOCK)
            valid = offs < res_len
            ptr = r_base + offs[:, None] * D + d[None, :]
            k = tl.load(Kr + ptr, mask=valid[:, None], other=0.0)
            v = tl.load(Vr + ptr, mask=valid[:, None], other=0.0)
            m, l, acc = _attend_tile(q, k, v, valid, m, l, acc, sm_scale, QB)

    _store_partial(M, Lsum, Acc, m, l, acc, b, hkv, split, Hq, S, GROUPS, QB, D)


def decode_kivi(q: torch.Tensor, cache, num_splits: int | None = None) -> torch.Tensor:
    """Attention of one query token over a KIVICache, dequantizing in registers.

    q: (B, Hq, 1, D) fp16 with Hq % cache.heads == 0. Returns (B, Hq, 1, D) fp16.
    ``num_splits`` covers the quantized region; the residual window is one extra split.
    """
    Hkv, D = cache.heads, cache.head_dim
    B, Hq = _check_shapes(q, Hkv, D)
    if cache.length == 0:
        raise ValueError("cache is empty")
    if BLOCK_N % cache.group or D % cache.group:
        raise ValueError(f"group {cache.group} must divide the {BLOCK_N}-token tile and head dim {D}")
    q = q.contiguous()
    S_q = _num_splits(cache.q_len, num_splits)
    chunk = _chunk(cache.q_len, S_q, BLOCK_N)
    S = S_q + 1
    groups = Hq // Hkv
    m, l, acc = _alloc_partials(B, Hq, S, D, q.device)
    _kivi_partial_kernel[(B * Hkv, S)](
        q, cache.k_packed, cache.k_scale, cache.k_zero, cache.v_packed, cache.v_scale, cache.v_zero,
        cache.k_res, cache.v_res, m, l, acc,
        cache.q_len, cache.res_len, cache.k_packed.shape[2], cache.k_res.shape[2], chunk,
        Hq, Hkv, groups, S, 1.0 / math.sqrt(D),
        D=D, QB=_device_query_block(groups, q.device), BLOCK=BLOCK_N, BITS=cache.bits, G=cache.group,
    )
    return _reduce_partials(m, l, acc)
