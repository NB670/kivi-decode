"""KV cache with KIVI quantization and an fp16 residual window.

New tokens land in an fp16 residual buffer. Once it holds more than
``residual`` tokens, the oldest full groups of ``group`` tokens are quantized
and moved to packed storage. Recent tokens therefore stay exact, which the KIVI
paper shows matters most for accuracy. Per-channel K quantization also needs a
whole group of tokens before it can compute a group's scale.
"""
import math

import torch

from kivi.quant import dequantize_k, dequantize_v, quantize_k, quantize_v


class KIVICache:
    def __init__(self, batch, heads, head_dim, max_len, bits, group=32, residual=128,
                 device="cuda", dtype=torch.float16):
        if bits not in (2, 4):
            raise ValueError(f"bits must be 2 or 4, got {bits}")
        if head_dim % group or residual % group:
            raise ValueError("head_dim and residual must be multiples of group")
        if dtype != torch.float16:
            raise ValueError("only fp16 caches are supported")
        self.batch, self.heads, self.head_dim = batch, heads, head_dim
        self.max_len, self.bits, self.group, self.residual = max_len, bits, group, residual
        self.device = device

        W = head_dim * bits // 8
        cap = math.ceil(max_len / group) * group
        u8, f16 = dict(device=device, dtype=torch.uint8), dict(device=device, dtype=torch.float16)
        self.k_packed = torch.zeros(batch, heads, cap, W, **u8)
        self.k_scale = torch.zeros(batch, heads, cap // group, head_dim, **f16)
        self.k_zero = torch.zeros_like(self.k_scale)
        self.v_packed = torch.zeros(batch, heads, cap, W, **u8)
        self.v_scale = torch.zeros(batch, heads, cap, head_dim // group, **f16)
        self.v_zero = torch.zeros_like(self.v_scale)
        self.k_res = torch.zeros(batch, heads, residual + group, head_dim, **f16)
        self.v_res = torch.zeros_like(self.k_res)
        self.q_len = 0
        self.res_len = 0

    @property
    def length(self) -> int:
        return self.q_len + self.res_len

    def _groups_to_flush(self, total: int) -> int:
        if self.residual == 0:
            return total // self.group
        return math.ceil(max(0, total - self.residual) / self.group)

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """k_new, v_new: (B, H, n, D) fp16, n >= 1 (prefill or one decode token)."""
        n = k_new.shape[2]
        if self.length + n > self.max_len:
            raise RuntimeError(f"cache full: {self.length + n} > {self.max_len}")
        k_all = torch.cat([self.k_res[:, :, : self.res_len], k_new.to(self.k_res.dtype)], dim=2)
        v_all = torch.cat([self.v_res[:, :, : self.res_len], v_new.to(self.v_res.dtype)], dim=2)
        total = k_all.shape[2]

        f = self._groups_to_flush(total) * self.group
        if f:
            a, b = self.q_len, self.q_len + f
            g0, g1 = a // self.group, b // self.group
            self.k_packed[:, :, a:b], self.k_scale[:, :, g0:g1], self.k_zero[:, :, g0:g1] = \
                quantize_k(k_all[:, :, :f], self.bits, self.group)
            self.v_packed[:, :, a:b], self.v_scale[:, :, a:b], self.v_zero[:, :, a:b] = \
                quantize_v(v_all[:, :, :f], self.bits, self.group)
            self.q_len = b

        keep = total - f
        self.k_res[:, :, :keep] = k_all[:, :, f:]
        self.v_res[:, :, :keep] = v_all[:, :, f:]
        self.res_len = keep

    def dequantized(self):
        """Full fp16 K and V, (B, H, length, D), in token order: quantized tokens first."""
        q, g = self.q_len, self.q_len // self.group
        k_q = dequantize_k(self.k_packed[:, :, :q], self.k_scale[:, :, :g], self.k_zero[:, :, :g], self.bits, self.group)
        v_q = dequantize_v(self.v_packed[:, :, :q], self.v_scale[:, :, :q], self.v_zero[:, :, :q], self.bits, self.group)
        k = torch.cat([k_q, self.k_res[:, :, : self.res_len]], dim=2)
        v = torch.cat([v_q, self.v_res[:, :, : self.res_len]], dim=2)
        return k, v

    def nbytes(self) -> int:
        """Bytes a decode step reads for the valid tokens (capacity padding not counted)."""
        bh, D, G = self.batch * self.heads, self.head_dim, self.group
        packed = 2 * self.q_len * D * self.bits // 8               # K and V data
        k_meta = 2 * (self.q_len // G) * D * 2                     # K scale + zero, fp16
        v_meta = 2 * self.q_len * (D // G) * 2                     # V scale + zero, fp16
        residual = 2 * self.res_len * D * 2                        # K and V fp16
        return bh * (packed + k_meta + v_meta + residual)
