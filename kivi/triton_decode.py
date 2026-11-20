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

import torch
import triton
import triton.language as tl

BLOCK_N = 64  # tokens per tile
MAX_SPLITS = 64
TOKENS_PER_SPLIT = 512


def _num_splits(length: int, num_splits: int | None) -> int:
    if num_splits is None:
        num_splits = math.ceil(length / TOKENS_PER_SPLIT)
    return max(1, min(MAX_SPLITS, num_splits))


def _chunk(length: int, splits: int, multiple: int) -> int:
    """Tokens per split, rounded up to a multiple of ``multiple``."""
    per = math.ceil(length / splits) if length else 0
    return max(multiple, math.ceil(per / multiple) * multiple)


@triton.jit
def _attend_tile(q, k, v, valid, m, l, acc, sm_scale):
    """One online-softmax step. q (QB, D) fp16, k/v (BLOCK_N, D) fp16, valid (BLOCK_N,)."""
    qk = tl.dot(q, tl.trans(k)) * sm_scale
    qk = tl.where(valid[None, :], qk, float("-inf"))
    m_new = tl.maximum(m, tl.max(qk, 1))
    alpha = tl.exp(m - m_new)
    p = tl.exp(qk - m_new[:, None])
    l = l * alpha + tl.sum(p, 1)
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
        m, l, acc = _attend_tile(q, k, v, valid, m, l, acc, sm_scale)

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


def _query_block(groups: int) -> int:
    # tl.dot needs at least 16 rows, so small GQA groups (and MHA, groups=1) are padded.
    return max(16, triton.next_power_of_2(groups))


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
        D=D, QB=_query_block(groups), BLOCK=BLOCK_N,
    )
    return _reduce_partials(m, l, acc)
