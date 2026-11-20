# KV-cache decode benchmark

Decoding one token at a long context is limited by reading the KV cache from DRAM. The attention math is about 1 FLOP per byte, so the math units wait on memory. This was measured on an A100-PCIe-40GB, an L40S, and a Quadro RTX 6000.

On the A100 at context 8192, copying `K` and `V` reaches 1578 GB/s, matching the 1555 GB/s DRAM rating. The skinny `QKᵀ` and `PV` products sit near 1300 GB/s. Softmax, which never touches the cache, takes 0.010 ms. From context 8192 to 16384, fused decode time almost doubles on all three GPUs. Nsight Compute on the A100 fused kernel reports 74.7% of DRAM peak, 44% compute throughput, and about 271 MB moved, against a 268 MB count of `Q`, `K`, `V`, and the output.

While the cache fits in L2, time stays flat. The L40S is fastest in that region. The A100 is fastest once the cache is large, because it has the most DRAM bandwidth.

The full measurements, job ids, and the grouped-query attention check are in [REPORT.md](REPORT.md).

## Layout

```
src/attention.py          scaled dot-product attention
src/kv_cache.py           preallocated KV cache and one-token decode
src/gqa.py                grouped-query attention without copying K and V
benchmarks/timing.py      CUDA-event median timing
benchmarks/bench_kv_copy.py
benchmarks/bench_sweep.py
benchmarks/bench_batch.py
benchmarks/profile_one.py
scripts/                  Slurm batch scripts
logs/                     job output
REPORT.md
```

## Run

Jobs use the PACE PyTorch 25.10 container and one GPU on partition `ice-gpu`, account `coc`, QOS `coc-ice`. Submit from this directory.

```bash
sbatch scripts/bench_kv_copy.sbatch
sbatch --gres=gpu:l40s:1 -J sweep-l40s scripts/bench_kv_copy.sbatch
sbatch --gres=gpu:rtx_6000:1 -J sweep-rtx6000 scripts/bench_kv_copy.sbatch
sbatch scripts/profile_a100.sbatch
```

`scripts/bench_kv_copy.sbatch` requests an A100 and runs whichever benchmark is named on its last line. Output is written to `logs/`.
