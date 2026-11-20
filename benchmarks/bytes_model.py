"""Exact bytes one decode step must read or write, used to turn latency into bandwidth."""

FP16 = 2


def bytes_fp16(B: int, Hq: int, Hkv: int, L: int, D: int) -> int:
    """fp16 K and V for L tokens, plus the query and the output."""
    return 2 * B * Hkv * L * D * FP16 + 2 * B * Hq * D * FP16


def bytes_kivi(cache, Hq: int) -> int:
    """Packed K/V, their scales and zeros, the fp16 residual window, plus the query and the output."""
    return cache.nbytes() + 2 * cache.batch * Hq * cache.head_dim * FP16
