# KV-cache decode: measuring the bottleneck, then cutting the bytes

At long context, fp16 decode attention is limited by reading the KV cache from DRAM. It does only about 1 FLOP per byte, so the math units wait on memory.

Quantizing the cache cuts those bytes by 3-5×. **On an L40S that makes decode attention 2.5-3.1× faster. On an A100 it gains only about 1.1×**, because fewer bytes only help while DRAM is the limit. This repo measures both cases.

This repo has two parts.

1. **Part 1, measurement.** On an A100, an L40S and a Quadro RTX 6000, decode time tracks bytes moved once the cache is larger than L2. At 16K tokens, Nsight on the A100 counts 271 MB against a 268 MB model.
2. **Part 2, KIVI.** If bytes set the time, what happens when you store fewer of them? This part implements [KIVI](https://arxiv.org/abs/2402.02750): 2- and 4-bit asymmetric quantization of the KV cache with an fp16 window for recent tokens. It is served by a fused split-K Triton decode kernel that reads the packed cache directly.

![decode latency](results/plots/decode_latency.png)

## Results

### Speed

Time for one decode-attention call at batch 1, 32 query heads and 32 KV heads, head dim 128, 16K tokens of context. Times are GPU time from CUDA-graph replay, and the speedup column is against PyTorch SDPA on the same GPU.

| GPU | PyTorch SDPA fp16 | Triton fp16 (this repo) | KIVI 4-bit | KIVI 2-bit | KIVI 2-bit speedup |
|---|---|---|---|---|---|
| A100-PCIe-40GB | 0.204 ms | 0.195 ms | 0.186 ms | 0.179 ms | 1.1× |
| L40S | 0.365 ms | 0.362 ms | 0.146 ms | 0.118 ms | **3.1×** |
| Quadro RTX 6000 | 0.894 ms | 0.542 ms | 0.672 ms | 0.586 ms | 1.5× |

The byte model says KIVI 4-bit reads 3.15× fewer bytes than fp16 at this shape, and KIVI 2-bit reads 5.16× fewer. What that buys depends on the GPU:

- **L40S:** 2.5× and 3.1×. With 32 KV heads, the speedups are similar at 32K tokens (2.5× and 3.1×) and at batch 8 (2.4× and 2.8×). With 8 KV heads (grouped-query attention) they are 2.5× and 3.0× at 32K. At 16K, batch 1, KIVI doesn't beat this repo's fp16 kernel. Both fp16 paths run well above the DRAM rating there, so L2 must be serving much of the cache.
- **A100:** 1.09× and 1.14× over SDPA, and 1.05× and 1.09× over this repo's fp16 kernel. At batch 8 SDPA drops to 59% of the DRAM rating, so KIVI 2-bit looks 1.7× faster than SDPA but is only 1.1× faster than Triton fp16. At 1K-2K tokens KIVI is slower than SDPA.
- **RTX 6000:** 1.3× and 1.5× over SDPA, but slower than this repo's fp16 kernel.

![speedup vs bytes](results/plots/speedup_vs_bytes.png)

The dashed lines in this plot are the byte ratio, the ceiling if time tracked bytes exactly. The [limitations](#limitations) section covers what is known about the gap below them.

### Accuracy

Qwen2.5-1.5B on WikiText-2, 49,120 scored tokens. Each 2048-token chunk is prefilled for 512 tokens in full precision. The rest of the chunk is decoded one token at a time, so every scored prediction reads its history through the quantized cache.

| KV cache | fp16 window | Perplexity | Change |
|---|---|---|---|
| fp16 | – | 8.647 | – |
| KIVI 4-bit | 128 tokens | 8.666 | +0.2% |
| KIVI 4-bit | none | 8.678 | +0.4% |
| KIVI 2-bit | 128 tokens | 9.201 | +6.4% |
| KIVI 2-bit | none | 9.552 | +10.5% |

For this model and dataset, 4-bit costs 0.2-0.4% in perplexity. At 2 bits the fp16 window of recent tokens recovers about 40% of the loss (9.55 → 9.20), matching the paper's argument for keeping recent tokens exact.

## How it works

**Quantization.** K is quantized per channel, in groups of 32 tokens. V is quantized per token, in groups of 32 channels. The split follows KIVI: outliers in K sit in fixed channels, while V errors matter per token because V is mixed by the attention weights. Each group stores an fp16 scale and zero point (`zero = min`, `scale = (max − min) / (2^b − 1)`).

**Residual window.** New tokens land in an fp16 buffer. Once it holds more than 128 tokens, the oldest full 32-token groups are quantized and packed. Per-channel K quantization needs a whole group before it can compute that group's scale, so packing happens a group at a time.

**Planar bit packing.** For `b` bits there are `8/b` planes. Element `d` is stored in byte `d mod W` at bit offset `(d div W)·b`, where `W = D·b/8`. Unpacking a 64-token tile is then one load of the packed bytes, a broadcast shift, a mask and a reshape. No per-element gather is needed.

**Split-K decode kernel** (`kivi/triton_decode.py`). This is Flash-Decoding:
- The quantized history is cut into chunks of about 512 tokens, with at most 64 chunks, so chunks grow at longer contexts. Each (batch × KV head, chunk) pair is one program, so even batch 1 gives the GPU many programs to run in parallel.
- Each program dequantizes tile by tile, without writing the fp16 cache back to DRAM, and runs an online softmax in fp32.
- One extra split per head reads the fp16 residual window.
- A small reduce kernel merges the partial maxima, sums and outputs.

With grouped-query attention, all query heads that share a KV head are handled by the same program, so each KV byte is read once. The fp16 path is a separate kernel that shares the attention step. That makes Triton fp16 a closer baseline than SDPA, but the two kernels also differ in how they load data, and each is autotuned separately.

**Autotuning.** `num_warps` ∈ {2, 4, 8} × `num_stages` ∈ {1, 2, 3}, keyed on head dim, query block, chunk size and length, plus bits for KIVI. Configs that exceed a GPU's shared memory are dropped. The L40S has 99 KB of shared memory against the A100's 163 KB.

## Limitations

- **The A100 gains little.** KIVI reads 3-5× fewer bytes, but at 16K, batch 1 it reaches only 30% (4-bit) and 19% (2-bit) of the DRAM rating, against 88% for this repo's fp16 kernel.
- **KIVI is no longer limited by DRAM bandwidth.** Nsight Compute at 16K, batch 1, 32 KV heads:

  | GPU (job) | Kernel | DRAM | L1/TEX | SM | Mem pipes busy | Theoretical occupancy |
  |---|---|---|---|---|---|---|
  | A100 (7190356) | fp16 | 78% | 37% | 22% | 16% | 12.5% |
  | | KIVI 4-bit | 17% | 79% | 59% | 59% | 18.75% |
  | | KIVI 2-bit | 11% | 80% | 60% | 60% | 18.75% |
  | L40S (7190346) | fp16 | 95% | 24% | 19% | 19% | 33.3% |
  | | KIVI 4-bit | 32% | 66% | 61% | 61% | 8.3% |
  | | KIVI 2-bit | 25% | 80% | 75% | 75% | 16.7% |

  In the KIVI kernels, L1 is the busiest of the DRAM, L2, L1 and SM throughput counters. SM throughput equals "Mem Pipes Busy", which tracks memory instructions, so the high SM number doesn't show an arithmetic limit. On the A100, Nsight also flags an L1 bottleneck. That points to on-chip memory traffic, which includes shared memory as well as cached loads. These counters don't show which loads or layout changes cause it. Compare Nsight durations only with each other: it ran the GPUs at lower clocks (765 MHz SM on the A100, 1.06 GHz on the L40S), so they don't match benchmark times. The L40S profile also predates the 2-warp autotune configs, so it may not match the config behind the L40S times above. The A100 profile ran on a different node from the benchmark, and that node's memory size (40 or 80 GB) wasn't recorded.
- **Turing gains little.** KIVI reaches only 13-19% of the DRAM rating at 16K, so DRAM is not its limit. There is no Nsight profile for this GPU, so what limits it instead is unknown. With 32 KV heads, KIVI 2-bit is slower than this repo's Triton fp16 kernel (0.586 against 0.542 ms). It beats SDPA only because SDPA at batch 1 reaches 45% of the rating there. On sm75, Triton also compiles `tl.dot` to FMAs instead of tensor cores, so single-row MHA uses a dot-free path on that GPU.
- **SDPA with `enable_gqa` falls back on sm75.** It runs at 2% of the rating on the RTX 6000 (5.09 ms at 16K), so GQA comparisons against SDPA on that GPU are not meaningful.
- **Above 100% of the DRAM rating** means L2 is serving much of the working set, so those points don't measure DRAM bandwidth. On the L40S this happens up to a 64 MiB cache but not at 128 MiB. That fits the 96 MB L2 size given by third-party specs (not confirmed against an NVIDIA source).
- **Byte model check.** On the A100 (job 7190356), Nsight's DRAM reads at 16K are within 0.1% of the model for all three kernels: 268.50 MB against 268.45 for fp16, 85.39 against 85.34 for 4-bit, and 52.09 against 52.05 for 2-bit. On the L40S, reads are 12% (fp16), 13% (4-bit) and 16% (2-bit) above the model. The cause is unknown. Inline ECC on its GDDR6 memory is one possibility, but it hasn't been tested.
- **Batch-1 times on the A100 vary between runs.** Part 1 timed the same 16K SDPA call at 0.269, 0.246 and 0.209 ms on one node. Part 2 gets 0.210 ms with the same eager timing method. Compare A100 times only within one job. REPORT.md has the details.
- **Timing.** `ms` is CUDA-graph replay time, which is pure GPU time. `ms_eager` is the Part 1 method, events around eager Python calls. Triton's Python launch path adds about 0.09 ms in eager mode, which hides everything at short context. A serving stack would capture graphs.
- **Scope.** NVIDIA only, head dim 64 or 128, one query token per step. Quantization runs in PyTorch, not fused into the kernel. The accuracy check uses a fake-quantized attention function that matches `KIVICache` bit for bit (`tests/test_kivi_attention.py`), not the Triton kernel.

## Layout

```
kivi/quant.py              per-channel K / per-token V quantization, planar packing
kivi/cache.py              KIVICache: packed history plus an fp16 residual window
kivi/triton_decode.py      split-K decode kernels: fp16 and fused-dequant KIVI
eval/kivi_attention.py     Hugging Face attention hook with KIVI-quantized history
eval/ppl.py                WikiText-2 decode-time perplexity
benchmarks/bench_kivi.py   SDPA vs Triton fp16 vs KIVI 4/2-bit, one CSV row per shape
benchmarks/bytes_model.py  bytes each call must read and write
benchmarks/profile_kivi.py one call per kernel for Nsight Compute
benchmarks/timing.py       CUDA-event and CUDA-graph median timing
plots/make_plots.py        figures from results/raw/*.csv
src/, benchmarks/bench_*   Part 1: attention, KV cache, GQA, copy/sweep/batch benchmarks
scripts/                   Slurm batch scripts (PACE ICE)
results/raw, logs/         CSVs and job output behind every number here
REPORT.md                  full measurements with job ids
```

## Run

Tests run on CPU through the Triton interpreter. GPU-only tests skip.

```bash
pip install torch triton pytest numpy "transformers==5.23.0"
TRITON_INTERPRET=1 python -m pytest -q
```

On PACE ICE, jobs use the PyTorch 25.10 container on partition `ice-gpu`. The test and benchmark scripts request an A100 by default. Override with `--gres`. The perplexity script takes any sm80+ GPU.

```bash
sbatch scripts/test_gpu.sbatch
sbatch scripts/bench_kivi.sbatch
sbatch --gres=gpu:l40s:1 -J bench-l40s scripts/bench_kivi.sbatch
sbatch -J ppl-b2-r128 scripts/ppl.sbatch --bits 2 --residual 128
python plots/make_plots.py
```

## Reference

Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024. [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
