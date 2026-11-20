import torch
from src.attention import scaled_dot_product_attention


class KVCache:
    def __init__(self, batch, heads, max_seq, head_dim, dtype=torch.float32, device="cpu"):
        # k, v: (batch, heads, max_seq, head_dim)
        # max_seq slots are reserved; only the first `length` slots are valid
        self.k = torch.empty(batch, heads, max_seq, head_dim, dtype=dtype, device=device)
        self.v = torch.empty(batch, heads, max_seq, head_dim, dtype=dtype, device=device)
        self.length = 0
        self.max_seq = max_seq

    def append(self, k_new, v_new):
        # k_new, v_new: (batch, heads, n_new, head_dim)
        n_new = k_new.shape[2]
        end = self.length + n_new
        if end > self.max_seq:
            raise RuntimeError(f"cache full: {end} > {self.max_seq}")
        self.k[:, :, self.length:end, :] = k_new
        self.v[:, :, self.length:end, :] = v_new
        self.length = end

    def get(self):
        # views of the valid prefix, shape (batch, heads, length, head_dim)
        return self.k[:, :, :self.length, :], self.v[:, :, :self.length, :]


def decode_step(q, k_new, v_new, cache):
    # q, k_new, v_new: (batch, heads, 1, head_dim)
    cache.append(k_new, v_new)
    k, v = cache.get()
    return scaled_dot_product_attention(q, k, v, causal=True)