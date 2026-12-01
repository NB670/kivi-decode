KV-cache bottleneck

Finding
For a long context, decoding one token is limited by reading the KV cache from DRAM. The matrix multiplies do very little arithmetic per byte, about 1 FLOP/byte, so the math units wait on memory. Nsight Compute measures about the same bytes on the fused attention kernel as a count of Q, K, V, and the output.

This holds once the cache is larger than L2. While the cache fits in L2, time stays flat and kernel launch matters more than DRAM.

Setup
PACE ice-gpu. PyTorch 2.9.0a0 (NGC 25.10 container, CUDA 13.0). Nsight Compute 2025.3.1.0.
Decode shape: batch 1, 32 heads, head size 128, float16, one new query.
A100-PCIe-40GB: 40 GB, 1555 GB/s, 40 MB L2, 250 W. Driver 615.71.09.
L40S: 864 GB/s, 96 MB L2 (from third-party specs, not confirmed against an NVIDIA source). Correction (2026-12-01): an earlier version said 48 MB, and the explanations below that used it have been updated.
Quadro RTX 6000: 672 GB/s, 6 MB L2. Compute capability 7.5, the oldest GPU this PyTorch build supports.

Operation breakdown, A100, context 8192
Correction (2026-12-01): job 6123940 ran on atl1-1-01-005-13-0, which Slurm lists as an A100-80GB node, not the 40 GB card in Setup. An earlier version said the copy hit the 1555 GB/s rating. That rating is for the 40 GB card, so the claim is withdrawn. Don't compare these times with the other A100 results. The two totals below (eager, no mask and fused SDPA) are not in this job's saved log, so their source is unconfirmed.

K and V are 64 MB each, larger than the 40 MB L2. Job 6123940.

copy K and V:  0.170 ms, 268 MB moved, 1578 GB/s
QK^T:          0.051 ms, 68 MB, 1328 GB/s
softmax:       0.010 ms, 1 MB, 109 GB/s
PV:            0.050 ms, 68 MB, 1347 GB/s
eager, no mask: 0.111 ms
fused SDPA:     0.101 ms

QK^T and PV each read one 64 MB cache tensor and land near 1300 GB/s. Softmax only touches the 1 MB score row. QK^T is about 67 million FLOPs in 0.051 ms, which is 1.3 TFLOP/s, far below the A100's FP16 peak of about 312 TFLOP/s. The eager total matches the sum of the separate kernels. The fused call is slightly faster because it does not write the score row out between kernels.

Context length
Fused decode time in milliseconds. A100 job 6124182, L40S job 6124223, RTX 6000 job 6124224.

Context  K+V    A100   L40S   Quadro RTX 6000
512       8 MB   0.033  0.021  0.041
1024      16 MB  0.042  0.021  0.075
2048      32 MB  0.053  0.021  0.143
4096      64 MB  0.083  0.033  0.233
8192      128 MB 0.147  0.187  0.451
16384     256 MB 0.269  0.368  0.895

From 8192 to 16384 the time scales by 1.83x, 1.96x, and 1.98x. Doubling the cache nearly doubles the time on every card. The L40S is flat at 0.021 ms through 2048 tokens because that 32 MB cache fits in its 96 MB L2. At 4096 tokens, the 64 MB cache also fits but takes 0.033 ms. The jump to 0.187 ms comes at 8192 tokens, when the cache reaches 128 MB. The A100 starts rising earlier. The RTX 6000 L2 is 6 MB, so it misses from the first row. At 16384 the A100 is fastest because it has the most DRAM bandwidth. At short context the L40S is fastest. The card with the highest math peak is not the fastest decode when the working set fits in cache.

At context 16384 the fused call moves 268,451,840 bytes. Achieved bandwidth from the measured time:

A100:  0.269 ms, 997 GB/s of 1555 GB/s
L40S:  0.368 ms, 730 GB/s of 864 GB/s
RTX 6000: 0.895 ms, 300 GB/s of 672 GB/s

Note (2026-12-01): the A100 batch-1 time varies between runs. On node atl1-1-03-007-33-0, the same 16K fused call took 0.269 ms (job 6124182, used above), 0.246 ms (6124303) and 0.209 ms (6124293). Part 2 measured 0.210 ms with the same timing method (7216146). Batches 2 and 4 agree closely between Part 1 and Part 2: 0.401 against 0.398 ms, and 0.775 against 0.775 ms. The cause of the batch-1 spread is not established. The 997 GB/s above comes from the slowest run. The 0.209 ms run works out to 1286 GB/s.

Batch size at context 16384 scales the same way. On the L40S, batches 1, 2, 4, and 8 take 0.368, 0.724, 1.433, and 2.839 ms. Each step doubles the bytes and doubles the time. At context 512 the L40S stays at 0.021 ms through batch 4, then rises to 0.045 ms at batch 8, when the cache grows from 32 MB to 64 MB. That still fits in a 96 MB L2, so running out of L2 does not explain the rise. The cause has not been measured.

Nsight Compute, A100, fused decode, context 16384, batch 1
Job 6124409. The kernel is flash_fwd_splitkv_kernel.

Duration: 233 us
DRAM throughput: 74.7% of peak, 1.16 TB/s
Compute throughput: 44.4%
L2 hit rate: 23%
L1 hit rate: 0.02%

1.16 TB/s times 233 us is about 271 MB. The byte model for this shape is 268 MB. The kernel is streaming K and V from DRAM. A combine kernel after it takes 14 us and does not use DRAM. Nsight's note on the main kernel is that memory is utilized more heavily than compute.

Grouped-query attention
GQA keeps 32 query heads and stores fewer KV heads. Four query heads can share one K head and one V head. The implementation broadcasts that head with a view. It does not repeat the KV tensors in memory. Against an expanded reference, the maximum error was 3.6e-7. The shared cache was 32,768 bytes and the expanded cache was 131,072 bytes, a 4x reduction. Speedup from that reduction was not measured in this run. The mechanism matches the bottleneck above: a smaller KV cache is fewer bytes to read.


Part 2: KIVI

Setup
KIVI 2-bit and 4-bit KV cache, 32-token K groups, 32-channel V groups, and a 128-token fp16 residual window. Head size 128, 32 query heads, one new query. "ms" is CUDA-graph replay time. "ms_eager" in the CSVs is Part 1's timing method.
Benchmarks: A100-PCIe-40GB job 7216146, L40S job 7192187, Quadro RTX 6000 job 7190798. All rows are in results/raw/.

Speed, context 16384, batch 1, 32 KV heads (ms, speedup over SDPA in parentheses)

GPU       SDPA    Triton fp16  KIVI 4-bit       KIVI 2-bit
A100      0.2038  0.1950       0.1862 (1.09x)   0.1785 (1.14x)
L40S      0.3647  0.3617       0.1463 (2.49x)   0.1176 (3.10x)
RTX 6000  0.8935  0.5421       0.6721 (1.33x)   0.5859 (1.53x)

The byte model gives 268.5 MB for fp16, 85.3 MB for 4-bit (3.15x fewer) and 52.1 MB for 2-bit (5.16x fewer). Only the L40S turns much of that into speed. On the A100, KIVI is 1.05x and 1.09x faster than the Triton fp16 kernel. On the RTX 6000 it is slower than that kernel.

Other shapes (ms)

GPU   Shape                       SDPA    Triton fp16  KIVI 4-bit  KIVI 2-bit
A100  32K, batch 1, 32 KV heads   0.3948  0.3760       0.3611      0.3409
A100  16K, batch 8, 32 KV heads   2.3396  1.4886       1.4175      1.3377
A100  16K, batch 1, 8 KV heads    0.0906  0.0792       0.0589      0.0564
A100  32K, batch 1, 8 KV heads    0.1129  0.1054       0.1023      0.0923
L40S  32K, batch 1, 32 KV heads   0.7220  0.7213       0.2921      0.2351
L40S  16K, batch 8, 32 KV heads   2.8375  2.8742       1.1995      1.0076
L40S  16K, batch 1, 8 KV heads    0.0340  0.0211       0.0393      0.0334
L40S  32K, batch 1, 8 KV heads    0.1884  0.1841       0.0759      0.0638

At batch 8 on the A100, SDPA reaches only 59% of the DRAM rating and Triton fp16 reaches 93%, so Triton fp16 is the fairer baseline there. On the L40S, the 16K, 8 KV head fp16 cache is 64 MiB. Its SDPA and Triton fp16 rows reach 228% and 367% of the DRAM rating, so much of that data must come from L2. On the RTX 6000, SDPA with enable_gqa takes 5.09 ms at 16K (2% of the rating), so it is not a useful grouped-query baseline.

Nsight Compute, context 16384, batch 1, 32 KV heads
A100 job 7190356 (node atl1-1-03-007-35-0, on the current kernel; its A100 memory size was not recorded) and L40S job 7190346 (before the 2-warp autotune configs were added).

GPU   Kernel      DRAM read / model  DRAM  L1/TEX  SM     Mem pipes busy  Theoretical occupancy
A100  fp16        268.50/268.45 MB   78%   37.0%   21.6%  15.9%           12.5%
A100  KIVI 4-bit  85.39/85.34 MB     17%   78.8%   58.6%  58.6%           18.75%
A100  KIVI 2-bit  52.09/52.05 MB     11%   80.3%   59.9%  59.9%           18.75%
L40S  fp16        1.116x             95%   23.5%   18.5%  18.5%           33.3%
L40S  KIVI 4-bit  1.125x             32%   66.4%   61.3%  61.3%           8.3%
L40S  KIVI 2-bit  1.161x             25%   80.0%   75.3%  75.3%           16.7%

The quantized kernels use much less DRAM bandwidth. L1 is the busiest of the DRAM, L2, L1 and SM throughput counters. SM throughput equals Mem Pipes Busy in all four KIVI profiles, so it does not show an arithmetic limit. Nsight also flags an L1 bottleneck for both A100 KIVI kernels. This points to on-chip memory traffic, including shared memory, but the counters do not show which instructions cause it. The L40S read excess is unexplained; inline ECC is an untested possibility. On the A100, the Nsight durations are 224 us for fp16, 327 us for 4-bit and 319 us for 2-bit. They are not comparable to the benchmark times.

Perplexity
Qwen2.5-1.5B on WikiText-2, 49,120 scored tokens. Jobs 7189433 to 7189437.

Cache   fp16 window  Perplexity
fp16    none         8.6465
4-bit   128          8.6661
4-bit   0            8.6775
2-bit   128          9.2010
2-bit   0            9.5522

The window recovers 39% of the 2-bit loss. This is one model and one dataset. The evaluation uses a fake-quantized attention function that matches KIVICache bit for bit, not the Triton kernel.

Tests
A100: 56 passed (job 7216145). L40S: 56 passed (7192186), before the timing test changed. RTX 6000: 51 passed (7190525), before the 2-warp configs and the compute-capability check were added, so the current code has not been retested there.
An earlier A100 run (7190327) had 55 passes and 1 failure. The timing test measured 0.924 ms eager against 0.701 ms with a graph. It passed after the test was given a longer warm-up and a second eager measurement. One passing run does not prove that clock speed caused the failure.
