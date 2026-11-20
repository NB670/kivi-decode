import pytest
import torch

from kivi.cache import KIVICache


def tokens(B, H, n, D, seed=0):
    return torch.randn(B, H, n, D, generator=torch.Generator().manual_seed(seed)).half()


def new_cache(bits=4, residual=128, B=1, H=2, D=64, max_len=2048):
    return KIVICache(B, H, D, max_len, bits, group=32, residual=residual, device="cpu")


def test_token_order_preserved():
    c = new_cache(bits=4)
    k, v = tokens(1, 2, 300, 64, 0), tokens(1, 2, 300, 64, 1)
    for t in range(300):
        c.append(k[:, :, t : t + 1], v[:, :, t : t + 1])
    assert c.length == 300
    k_hat, v_hat = c.dequantized()
    assert k_hat.shape == v_hat.shape == (1, 2, 300, 64)
    # the fp16 residual window is stored exactly
    r = c.res_len
    assert torch.equal(k_hat[:, :, -r:], k[:, :, -r:]) and torch.equal(v_hat[:, :, -r:], v[:, :, -r:])
    # quantized tokens are close (4-bit, unit-normal data)
    assert (k_hat[:, :, :-r].float() - k[:, :, :-r].float()).abs().max() < 0.5
    assert (v_hat[:, :, :-r].float() - v[:, :, :-r].float()).abs().max() < 0.5


def test_prefill_then_decode():
    c = new_cache()
    c.append(tokens(1, 2, 1000, 64), tokens(1, 2, 1000, 64, 1))
    for t in range(5):
        c.append(tokens(1, 2, 1, 64, 10 + t), tokens(1, 2, 1, 64, 20 + t))
    assert c.length == 1005
    assert c.q_len % 32 == 0
    assert c.res_len <= 128


def test_residual_zero():
    c = new_cache(residual=0)
    c.append(tokens(1, 2, 70, 64), tokens(1, 2, 70, 64, 1))
    assert (c.q_len, c.res_len) == (64, 6)


def test_short_cache_all_residual():
    c = new_cache()
    c.append(tokens(1, 2, 50, 64), tokens(1, 2, 50, 64, 1))
    assert (c.q_len, c.res_len) == (0, 50)


def test_nbytes_2bit():
    c = KIVICache(1, 32, 128, 16384, 2, group=32, residual=0, device="cpu")
    c.append(tokens(1, 32, 16384, 128), tokens(1, 32, 16384, 128, 1))
    # per token per head: 32 B packed K + 32 B packed V + 16 B K scale/zero + 16 B V scale/zero
    assert c.nbytes() == 16384 * 32 * (32 + 32 + 16 + 16)


def test_nbytes_counts_residual():
    c = new_cache(bits=2, residual=128, H=1, D=128)
    c.append(tokens(1, 1, 100, 128), tokens(1, 1, 100, 128, 1))
    assert c.nbytes() == 100 * 2 * 128 * 2  # all fp16 residual: K and V, 2 bytes each


def test_overflow_raises():
    c = new_cache(max_len=64)
    with pytest.raises(RuntimeError):
        c.append(tokens(1, 2, 65, 64), tokens(1, 2, 65, 64, 1))
