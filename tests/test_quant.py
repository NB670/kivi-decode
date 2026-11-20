import pytest
import torch

from kivi.quant import dequantize_k, dequantize_v, pack, quantize_k, quantize_v, unpack

G = 32


def slack(x):
    # fp16 output rounding: half an ulp of the value, plus a small absolute floor
    return 1e-3 + x.float().abs() * 2**-11


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).half()


@pytest.mark.parametrize("bits", [2, 4])
def test_pack_roundtrip(bits):
    x = torch.randint(0, 2**bits, (3, 5, 128), dtype=torch.uint8)
    p = pack(x, bits)
    assert p.dtype == torch.uint8 and p.shape == (3, 5, 128 * bits // 8)
    assert torch.equal(unpack(p, bits, 128), x)


def test_pack_layout():
    # Planar layout: with W = D*bits/8 bytes, element d lives in byte d % W at bit offset (d // W) * bits.
    p = pack(torch.arange(8, dtype=torch.uint8), 4)
    assert p.tolist() == [0 | (4 << 4), 1 | (5 << 4), 2 | (6 << 4), 3 | (7 << 4)]


def _k_scale_full(scale):  # (B,H,L/G,D) -> (B,H,L,D)
    return scale.float().repeat_interleave(G, dim=2)


def _v_scale_full(scale):  # (B,H,L,D/G) -> (B,H,L,D)
    return scale.float().repeat_interleave(G, dim=3)


@pytest.mark.parametrize("bits", [2, 4])
def test_k_roundtrip_error_bound(bits):
    k = rand(2, 3, 128, 64)
    packed, scale, zero = quantize_k(k, bits, G)
    assert packed.shape == (2, 3, 128, 64 * bits // 8)
    assert scale.shape == zero.shape == (2, 3, 128 // G, 64) and scale.dtype == torch.float16
    k_hat = dequantize_k(packed, scale, zero, bits, G)
    assert k_hat.dtype == torch.float16 and k_hat.shape == k.shape
    err = (k.float() - k_hat.float()).abs()
    assert (err <= _k_scale_full(scale) / 2 + slack(k)).all()


@pytest.mark.parametrize("bits", [2, 4])
def test_v_roundtrip_error_bound(bits):
    v = rand(2, 3, 50, 128, seed=1)
    packed, scale, zero = quantize_v(v, bits, G)
    assert packed.shape == (2, 3, 50, 128 * bits // 8)
    assert scale.shape == zero.shape == (2, 3, 50, 128 // G)
    v_hat = dequantize_v(packed, scale, zero, bits, G)
    err = (v.float() - v_hat.float()).abs()
    assert (err <= _v_scale_full(scale) / 2 + slack(v)).all()


@pytest.mark.parametrize("value", [0.0, 3.0])
def test_constant_group_no_nan(value):
    k = torch.full((1, 1, 64, 128), value, dtype=torch.float16)
    for quant, dequant in [(quantize_k, dequantize_k), (quantize_v, dequantize_v)]:
        for bits in (2, 4):
            out = dequant(*quant(k, bits, G), bits, G)
            assert torch.isfinite(out).all()
            assert torch.equal(out, k)


def test_k_is_per_channel():
    # An outlier channel must not widen the quantization step of the other channels.
    k = rand(1, 1, 128, 64, seed=2)
    k_out = k.clone()
    k_out[..., 5] *= 100
    base = (dequantize_k(*quantize_k(k, 2, G), 2, G).float() - k.float()).abs()
    hit = (dequantize_k(*quantize_k(k_out, 2, G), 2, G).float() - k_out.float()).abs()
    others = [c for c in range(64) if c != 5]
    assert hit[..., others].max() <= base[..., others].max() * 1.01


def test_rejects_ragged_k_groups():
    with pytest.raises(ValueError):
        quantize_k(rand(1, 1, 40, 64), 2, G)
