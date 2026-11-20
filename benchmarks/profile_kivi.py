"""One 2-bit KIVI decode call at context 16384 for Nsight Compute (mirrors profile_one.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from kivi import KIVICache, decode_kivi  # noqa: E402

seq = 16384
q = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.float16)
cache = KIVICache(1, 32, 128, seq, 2, group=32, residual=128, device="cuda")
for i in range(0, seq, 4096):
    cache.append(torch.randn(1, 32, min(4096, seq - i), 128, device="cuda", dtype=torch.float16),
                 torch.randn(1, 32, min(4096, seq - i), 128, device="cuda", dtype=torch.float16))
print("q_len", cache.q_len, "res_len", cache.res_len, "nbytes", cache.nbytes(), flush=True)

for _ in range(5):
    decode_kivi(q, cache)
torch.cuda.synchronize()

torch.cuda.profiler.start()
decode_kivi(q, cache)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
