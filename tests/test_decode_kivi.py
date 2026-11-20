import pytest
import torch
import torch.nn.functional as F

from kivi import KIVICache, decode_kivi

ATOL = RTOL = 2e-3


def build(device, L, bits=2, Hq=4, Hkv=4, D=128, residual=128, B=1, q_scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    cache = KIVICache(B, Hkv, D, max(L, 1) + 64, bits, group=32, residual=residual, device=device)
    k = torch.randn(B, Hkv, L, D, generator=g).half().to(device)
    v = torch.randn(B, Hkv, L, D, generator=g).half().to(device)
    cache.append(k, v)
    q = (torch.randn(B, Hq, 1, D, generator=g) * q_scale).half().to(device)
    return q, cache


def reference(q, cache):
    """fp32 SDPA over the dequantized cache. Tests the kernel, not quantization error."""
    k, v = cache.dequantized()
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1).float()
    v = v.repeat_interleave(groups, dim=1).float()
    return F.scaled_dot_product_attention(q.float(), k, v)


def check(q, cache, **kw):
    out = decode_kivi(q, cache, **kw)
    assert out.shape == q.shape and out.dtype == torch.float16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), reference(q, cache), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("L", [200, 1000])
def test_kivi_matches_reference(device, bits, L):
    check(*build(device, L, bits=bits))


def test_kivi_gqa(device):
    check(*build(device, 500, Hq=8, Hkv=2))


def test_kivi_all_residual(device):
    q, cache = build(device, 50)
    assert cache.q_len == 0
    check(q, cache)


def test_kivi_residual_zero(device):
    q, cache = build(device, 64, residual=0)
    assert cache.res_len == 0
    check(q, cache)


def test_kivi_more_splits_than_tiles(device):
    check(*build(device, 96, residual=0), num_splits=16)


def test_kivi_large_logits(device):
    check(*build(device, 300, q_scale=30.0))


def test_kivi_batch_and_head_dim_64(device):
    check(*build(device, 333, B=2, D=64, bits=4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="long context only on GPU")
@pytest.mark.parametrize("bits", [2, 4])
def test_kivi_long_context(device, bits):
    check(*build(device, 16384, bits=bits, Hq=32, Hkv=32))


def test_kivi_rejects_group_larger_than_tile(device):
    """The kernel expands scales in registers, so a group must fit in one 64-token tile."""
    from kivi import KIVICache, decode_kivi

    cache = KIVICache(1, 2, 128, 512, 2, group=128, residual=0, device=device)
    x = torch.randn(1, 2, 256, 128, device=device, dtype=torch.float16)
    cache.append(x, x)
    q = torch.randn(1, 2, 1, 128, device=device, dtype=torch.float16)
    with pytest.raises(ValueError, match="group"):
        decode_kivi(q, cache)
