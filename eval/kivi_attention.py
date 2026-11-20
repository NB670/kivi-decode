"""Run a Hugging Face model with a KIVI-quantized KV cache, for accuracy checks.

Rather than replacing the transformers Cache class, whose API changes between
releases, we register a custom attention function. At each decode step it
quantizes the cached history and leaves the fp16 residual window exact.

This matches a persistent KIVI cache bit for bit, because which tokens are
quantized, and in which 32-token groups, depends only on the cache length.
``tests/test_kivi_attention.py`` checks this against ``KIVICache``.

Prefill (more than one query token) stays full precision, as in the paper.
"""
import math

import torch

from kivi.quant import dequantize_k, dequantize_v, quantize_k, quantize_v

GROUP = 32


def quantized_len(L: int, residual: int, group: int = GROUP) -> int:
    """How many of L tokens a KIVICache holds in quantized form (see KIVICache._groups_to_flush)."""
    if residual == 0:
        return (L // group) * group
    return math.ceil(max(0, L - residual) / group) * group


def fake_quant_kv(k: torch.Tensor, v: torch.Tensor, bits: int, residual: int, group: int = GROUP):
    """k, v (B, H, L, D). Returns them as a KIVICache of this length would hold them."""
    if bits == 16:
        return k, v
    n = quantized_len(k.shape[2], residual, group)
    if n == 0:
        return k, v
    dtype = k.dtype
    kq = dequantize_k(*quantize_k(k[:, :, :n].half(), bits, group), bits, group).to(dtype)
    vq = dequantize_v(*quantize_v(v[:, :, :n].half(), bits, group), bits, group).to(dtype)
    return torch.cat([kq, k[:, :, n:]], dim=2), torch.cat([vq, v[:, :, n:]], dim=2)


def register(bits: int, residual: int) -> str:
    """Register a KIVI attention function with transformers and return its name for attn_implementation."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def kivi_attention(module, query, key, value, attention_mask, **kwargs):
        if query.shape[2] == 1:  # decode step: the history is read from the quantized cache
            key, value = fake_quant_kv(key, value, bits, residual)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    name = f"kivi_b{bits}_r{residual}"
    AttentionInterface.register(name, kivi_attention)
    return name
