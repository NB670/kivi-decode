"""Decode latency sweep: torch SDPA vs our Triton fp16 kernel vs KIVI 4-bit and 2-bit.

Every Triton result is checked for correctness before it is timed. Rows go to
results/raw/<gpu>-<job id>.csv and are also printed as they finish.

``ms`` is GPU time from CUDA-graph replay, the way a serving engine runs a decode
step. ``ms_eager`` is Part 1's method: back-to-back Python calls, which includes
launch cost. Bandwidth columns use ``ms``.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bytes_model import bytes_fp16, bytes_kivi  # noqa: E402
from timing import median_graph_ms, median_ms  # noqa: E402

# DRAM ratings in GB/s, same figures as Part 1.
GPUS = {"A100": ("a100", 1555), "L40S": ("l40s", 864), "RTX 6000": ("rtx6000", 672)}
SHAPES = {"mha": (32, 32), "gqa": (32, 8)}
D = 128
GROUP, RESIDUAL = 32, 128
FIELDS = ["gpu", "variant", "batch", "hq", "hkv", "ctx", "bits", "ms", "ms_eager", "bytes", "gbps", "pct_peak", "job_id"]
TOL = dict(atol=2e-3, rtol=2e-3)


def gpu_info():
    name = torch.cuda.get_device_name(0)
    for key, (slug, peak) in GPUS.items():
        if key in name:
            return slug, peak
    raise SystemExit(f"unknown GPU {name!r}; add it to GPUS")


def ints(s):
    return [int(x) for x in s.split(",")]


def build_cache(k, v, bits, chunk=4096):
    # Imported here so --skip-triton runs never touch Triton.
    from kivi import KIVICache

    B, Hkv, L, _ = k.shape
    cache = KIVICache(B, Hkv, D, L, bits, group=GROUP, residual=RESIDUAL, device="cuda")
    for i in range(0, L, chunk):  # chunked so quantization temporaries stay small
        cache.append(k[:, :, i : i + chunk], v[:, :, i : i + chunk])
    return cache


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, enable_gqa=k.shape[1] != q.shape[1])


def expand(x, groups):
    return x.repeat_interleave(groups, dim=1) if groups > 1 else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=ints, default=ints("512,1024,2048,4096,8192,16384,32768"))
    ap.add_argument("--batch", type=ints, default=ints("1,2,4,8"))
    ap.add_argument("--shape", choices=["mha", "gqa", "both"], default="both")
    ap.add_argument("--skip-triton", action="store_true", help="only time torch SDPA")
    args = ap.parse_args()

    slug, peak = gpu_info()
    job = os.environ.get("SLURM_JOB_ID", "local")
    out_dir = ROOT / "results" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slug}-{job}.csv"
    print(torch.cuda.get_device_name(0), "torch", torch.__version__, "->", out_path, flush=True)

    if not args.skip_triton:
        from kivi import decode_fp16, decode_kivi

    shapes = ["mha", "gqa"] if args.shape == "both" else [args.shape]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        writer.writeheader()

        def emit(variant, B, Hq, Hkv, L, bits, fn, nbytes):
            ms, ms_eager = median_graph_ms(fn), median_ms(fn)
            gbps = nbytes / (ms * 1e-3) / 1e9
            row = dict(gpu=slug, variant=variant, batch=B, hq=Hq, hkv=Hkv, ctx=L, bits=bits,
                       ms=f"{ms:.4f}", ms_eager=f"{ms_eager:.4f}", bytes=nbytes, gbps=f"{gbps:.1f}", pct_peak=f"{100 * gbps / peak:.1f}", job_id=job)
            writer.writerow(row)
            fh.flush()
            print(" ".join(f"{k}={row[k]}" for k in FIELDS[:-1]), flush=True)

        for shape in shapes:
            Hq, Hkv = SHAPES[shape]
            groups = Hq // Hkv
            for B in args.batch:
                for L in args.ctx:
                    kv_bytes = 2 * B * Hkv * L * D * 2
                    free, _ = torch.cuda.mem_get_info()
                    if kv_bytes * 4 > 0.8 * free:  # fp16 K/V + quantized copies + reference temporaries
                        print(f"SKIP shape={shape} batch={B} ctx={L} needs ~{kv_bytes * 4 / 1e9:.1f} GB", flush=True)
                        continue
                    torch.manual_seed(0)
                    q = torch.randn(B, Hq, 1, D, device="cuda", dtype=torch.float16)
                    k = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.float16)
                    v = torch.randn_like(k)
                    fp16_bytes = bytes_fp16(B, Hq, Hkv, L, D)

                    emit("sdpa_fp16", B, Hq, Hkv, L, 16, lambda: sdpa(q, k, v), fp16_bytes)
                    if args.skip_triton:
                        continue

                    ref = sdpa(q, k, v).float()
                    torch.testing.assert_close(decode_fp16(q, k, v).float(), ref, **TOL)
                    emit("triton_fp16", B, Hq, Hkv, L, 16, lambda: decode_fp16(q, k, v), fp16_bytes)

                    for bits in (4, 2):
                        cache = build_cache(k, v, bits)
                        kd, vd = cache.dequantized()
                        ref = F.scaled_dot_product_attention(q.float(), expand(kd, groups).float(), expand(vd, groups).float())
                        torch.testing.assert_close(decode_kivi(q, cache).float(), ref, **TOL)
                        del kd, vd, ref
                        emit(f"kivi{bits}", B, Hq, Hkv, L, bits, lambda: decode_kivi(q, cache), bytes_kivi(cache, Hq))
                        del cache
                    del q, k, v
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
