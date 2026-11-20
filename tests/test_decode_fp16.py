import pytest
import torch
import torch.nn.functional as F

from kivi import decode_fp16

ATOL = RTOL = 2e-3


def reference(q, k, v):
    """fp32 SDPA with KV heads expanded to the query head count (GQA reference)."""
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float())


def make(B, Hq, Hkv, L, D, device, q_scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(0)
    q = (torch.randn(B, Hq, 1, D, generator=g) * q_scale).half().to(device)
    k = torch.randn(B, Hkv, L, D, generator=g).half().to(device)
    v = torch.randn(B, Hkv, L, D, generator=g).half().to(device)
    return q, k, v


def check(q, k, v, **kw):
    out = decode_fp16(q, k, v, **kw)
    assert out.shape == q.shape and out.dtype == torch.float16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), reference(q, k, v), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("L", [1, 127, 512])
def test_mha_matches_sdpa(device, L):
    check(*make(1, 4, 4, L, 128, device))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="long context only on GPU")
def test_mha_long_context_matches_sdpa(device):
    check(*make(1, 32, 32, 16384, 128, device))


def test_gqa_matches_sdpa(device):
    check(*make(1, 8, 2, 300, 128, device))


def test_more_splits_than_tiles(device):
    check(*make(1, 4, 4, 16, 128, device), num_splits=8)


def test_large_logits(device):
    check(*make(1, 4, 4, 256, 128, device, q_scale=30.0))


def test_batch(device):
    check(*make(3, 4, 4, 200, 128, device))


def test_head_dim_64(device):
    check(*make(1, 4, 4, 100, 64, device))


@pytest.mark.parametrize("capability,groups,expected", [
    ((7, 5), 1, 1),    # Turing: Triton's tl.dot is FMA-only, so MHA takes the single-row path
    ((8, 0), 1, 16),   # Ampere and newer: tensor-core tl.dot beats the row path for MHA
    ((8, 9), 1, 16),
    ((7, 5), 4, 16),   # GQA always goes through tl.dot
    ((8, 0), 32, 32),
])
def test_query_block_depends_on_tensor_core_dot(capability, groups, expected):
    from kivi.triton_decode import _query_block
    assert _query_block(groups, capability) == expected
