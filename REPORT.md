KV-cache bottleneck

Finding
For a long context, decoding one token is limited by reading the KV cache from DRAM. The matrix multiplies do very little arithmetic per byte, about 1 FLOP/byte, so the math units wait on memory. A pure copy of K and V reaches the A100's DRAM rating. Nsight Compute measures about the same bytes on the fused attention kernel as a count of Q, K, V, and the output.

This holds once the cache is larger than L2. While the cache fits in L2, time stays flat and kernel launch matters more than DRAM.

Setup
PACE ice-gpu. PyTorch 2.9.0a0 (NGC 25.10 container, CUDA 13.0). Nsight Compute 2025.3.1.0.
Decode shape: batch 1, 32 heads, head size 128, float16, one new query.
A100-PCIe-40GB: 40 GB, 1555 GB/s, 40 MB L2, 250 W. Driver 615.71.09.
L40S: 864 GB/s, 48 MB L2.
Quadro RTX 6000: 672 GB/s, 6 MB L2. Compute capability 7.5, the oldest GPU this PyTorch build supports.

Operation breakdown, A100, context 8192
K and V are 64 MB each, larger than the 40 MB L2. Job 6123940.

copy K and V:  0.170 ms, 268 MB moved, 1578 GB/s
QK^T:          0.051 ms, 68 MB, 1328 GB/s
softmax:       0.010 ms, 1 MB, 109 GB/s
PV:            0.050 ms, 68 MB, 1347 GB/s
eager, no mask: 0.111 ms
fused SDPA:     0.101 ms

The copy hits the 1555 GB/s rating, so the timer and the byte count are consistent. QK^T and PV each read one 64 MB cache tensor and land near 1300 GB/s. Softmax only touches the 1 MB score row. QK^T is about 67 million FLOPs in 0.051 ms, which is 1.3 TFLOP/s, far below the A100's FP16 peak of about 312 TFLOP/s. The eager total matches the sum of the separate kernels. The fused call is slightly faster because it does not write the score row out between kernels.

Context length
Fused decode time in milliseconds. A100 job 6124182, L40S job 6124223, RTX 6000 job 6124224.

Context  K+V    A100   L40S   Quadro RTX 6000
512       8 MB   0.033  0.021  0.041
1024      16 MB  0.042  0.021  0.075
2048      32 MB  0.053  0.021  0.143
4096      64 MB  0.083  0.033  0.233
8192      128 MB 0.147  0.187  0.451
16384     256 MB 0.269  0.368  0.895

From 8192 to 16384 the time scales by 1.83x, 1.96x, and 1.98x. Doubling the cache nearly doubles the time on every card. The L40S is flat at 0.021 ms through 2048 tokens because that 32 MB cache fits in its 48 MB L2. The A100 starts rising earlier. The RTX 6000 L2 is 6 MB, so it misses from the first row. At 16384 the A100 is fastest because it has the most DRAM bandwidth. At short context the L40S is fastest. The card with the highest math peak is not the fastest decode when the working set fits in cache.

At context 16384 the fused call moves 268,451,840 bytes. Achieved bandwidth from the wall-clock time:

A100:  0.269 ms, 997 GB/s of 1555 GB/s
L40S:  0.368 ms, 730 GB/s of 864 GB/s
RTX 6000: 0.895 ms, 300 GB/s of 672 GB/s

Batch size at context 16384 scales the same way. On the L40S, batches 1, 2, 4, and 8 take 0.368, 0.724, 1.433, and 2.839 ms. Each step doubles the bytes and doubles the time. At context 512 the L40S stays at 0.021 ms through batch 4, then rises at batch 8, when the cache grows from 32 MB to 64 MB and no longer fits in L2.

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
