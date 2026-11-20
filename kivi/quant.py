"""Reference KIVI quantization (Liu et al., ICML 2024, arXiv 2402.02750), in plain PyTorch.

K is quantized per channel: a group of ``group`` consecutive tokens shares one
scale and zero point for each channel. Key caches have a few channels with much
larger values, and per-channel groups keep those outliers from widening the
step size of every other channel.

V is quantized per token: a group of ``group`` consecutive channels in one
token shares one scale and zero point.

Both are asymmetric: zero = min, scale = (max - min) / (2**bits - 1).
Scale and zero are stored in fp16, and dequantization uses those fp16 values,
so the Triton kernel and this reference produce the same numbers.

Packing is planar along the head dimension. With W = D * bits / 8 bytes per row,
element d lives in byte d % W at bit offset (d // W) * bits. A kernel can then
unpack any element with one byte load, one shift and one mask.
"""
import torch


def pack(x: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 values < 2**bits, shape (..., D) -> uint8 (..., D * bits // 8)."""
    D = x.shape[-1]
    per_byte = 8 // bits
    W = D // per_byte
    planes = x.reshape(*x.shape[:-1], per_byte, W).to(torch.int32)
    shifts = (torch.arange(per_byte, device=x.device, dtype=torch.int32) * bits).view(per_byte, 1)
    return (planes << shifts).sum(dim=-2).to(torch.uint8)


def unpack(p: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    """Inverse of ``pack``."""
    per_byte = 8 // bits
    shifts = (torch.arange(per_byte, device=p.device, dtype=torch.int32) * bits).view(per_byte, 1)
    planes = (p.to(torch.int32).unsqueeze(-2) >> shifts) & (2**bits - 1)
    return planes.reshape(*p.shape[:-1], D).to(torch.uint8)


def _quantize(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, bits: int):
    """x and lo/hi broadcastable. Returns (q uint8, scale fp16, zero fp16)."""
    levels = 2**bits - 1
    zero = lo.half()  # x is fp16 so its min is exactly representable
    rng = hi.float() - zero.float()
    scale = (rng / levels).half()
    # fp16 rounding can push scale down so that levels * scale < range; nudge it up one ulp.
    short = scale.float() * levels < rng
    scale = torch.where(short, torch.nextafter(scale, torch.full_like(scale, float("inf"))), scale)
    s = scale.float()
    safe = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round((x.float() - zero.float()) / safe).clamp_(0, levels)
    q = torch.where(s == 0, torch.zeros_like(q), q)  # constant group: every value equals zero
    return q.to(torch.uint8), scale, zero


def _dequantize(q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    return (q.float() * scale.float() + zero.float()).half()


def quantize_k(k: torch.Tensor, bits: int, group: int = 32):
    """k (B, H, L, D) with L % group == 0.

    Returns packed uint8 (B, H, L, D*bits//8), scale and zero fp16 (B, H, L//group, D).
    """
    B, H, L, D = k.shape
    if L % group:
        raise ValueError(f"K length {L} must be a multiple of group {group}")
    g = k.view(B, H, L // group, group, D)
    lo, hi = g.amin(dim=3, keepdim=True), g.amax(dim=3, keepdim=True)
    q, scale, zero = _quantize(g, lo, hi, bits)
    return pack(q.view(B, H, L, D), bits), scale.squeeze(3), zero.squeeze(3)


def dequantize_k(packed, scale, zero, bits: int, group: int = 32) -> torch.Tensor:
    B, H, L, W = packed.shape
    D = W * 8 // bits
    q = unpack(packed, bits, D).view(B, H, L // group, group, D)
    return _dequantize(q, scale.unsqueeze(3), zero.unsqueeze(3)).view(B, H, L, D)


def quantize_v(v: torch.Tensor, bits: int, group: int = 32):
    """v (B, H, L, D) with D % group == 0.

    Returns packed uint8 (B, H, L, D*bits//8), scale and zero fp16 (B, H, L, D//group).
    """
    B, H, L, D = v.shape
    if D % group:
        raise ValueError(f"head dim {D} must be a multiple of group {group}")
    g = v.view(B, H, L, D // group, group)
    lo, hi = g.amin(dim=4, keepdim=True), g.amax(dim=4, keepdim=True)
    q, scale, zero = _quantize(g, lo, hi, bits)
    return pack(q.view(B, H, L, D), bits), scale.squeeze(4), zero.squeeze(4)


def dequantize_v(packed, scale, zero, bits: int, group: int = 32) -> torch.Tensor:
    B, H, L, W = packed.shape
    D = W * 8 // bits
    q = unpack(packed, bits, D).view(B, H, L, D // group, group)
    return _dequantize(q, scale.unsqueeze(4), zero.unsqueeze(4)).view(B, H, L, D)
