"""One decode call each for Triton fp16, KIVI 4-bit and KIVI 2-bit at context 16384, for Nsight Compute.

Prints the bytes model for each call, so the report can set it beside Nsight's
dram__bytes_read. The fp16 kernel is the reference for how closely DRAM bytes
track the model on this GPU. Warm-up (and Triton autotuning) runs before
profiler.start().
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import torch  # noqa: E402

from bytes_model import bytes_fp16, bytes_kivi  # noqa: E402
from kivi import KIVICache, decode_fp16, decode_kivi  # noqa: E402

seq, B, H, D = 16384, 1, 32, 128
torch.manual_seed(0)
q = torch.randn(B, H, 1, D, device="cuda", dtype=torch.float16)
k = torch.randn(B, H, seq, D, device="cuda", dtype=torch.float16)
v = torch.randn_like(k)

calls = [("triton_fp16", lambda: decode_fp16(q, k, v), bytes_fp16(B, H, H, seq, D))]
for bits in (4, 2):
    cache = KIVICache(B, H, D, seq, bits, group=32, residual=128, device="cuda")
    for i in range(0, seq, 4096):
        cache.append(k[:, :, i:i + 4096], v[:, :, i:i + 4096])
    calls.append((f"kivi{bits}", (lambda c: lambda: decode_kivi(q, c))(cache), bytes_kivi(cache, H)))

for name, fn, nbytes in calls:
    for _ in range(5):
        fn()
    print(f"MODEL {name} bytes={nbytes}", flush=True)
torch.cuda.synchronize()

torch.cuda.profiler.start()
for name, fn, _ in calls:  # profiled in this order: fp16, kivi4, kivi2
    fn()
torch.cuda.synchronize()
torch.cuda.profiler.stop()
