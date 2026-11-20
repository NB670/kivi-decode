import torch

seq = 16384
q = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.float16)
k = torch.randn(1, 32, seq, 128, device="cuda", dtype=torch.float16)
v = torch.randn_like(k)

for _ in range(5):
    torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
torch.cuda.synchronize()

torch.cuda.profiler.start()
torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
torch.cuda.synchronize()
torch.cuda.profiler.stop()