import torch
from timing import median_ms


def main():
    # Larger than the A100's 40 MB L2 cache, so the copy has to reach DRAM.
    k = torch.randn(1, 32, 8192, 128, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    dst_k = torch.empty_like(k)
    dst_v = torch.empty_like(v)

    def copy_kv():
        dst_k.copy_(k)
        dst_v.copy_(v)

    ms = median_ms(copy_kv)
    # copy_ reads the source and writes the destination
    bytes_moved = 2 * (k.nbytes + v.nbytes)
    gb_per_s = (bytes_moved / 1e9) / (ms / 1e3)
    print(f"shape={tuple(k.shape)} dtype={k.dtype}")
    print(f"ms={ms:.4f} bytes={bytes_moved} GB/s={gb_per_s:.1f}")

    q = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.float16)
    scores = torch.empty(1, 32, 1, 8192, device="cuda", dtype=torch.float16)

    def qk():
        torch.matmul(q, k.transpose(-2, -1), out=scores)

    qk_ms = median_ms(qk)
    qk_bytes = q.nbytes + k.nbytes + scores.nbytes
    qk_gbps = (qk_bytes / 1e9) / (qk_ms / 1e3)
    print(f"qk ms={qk_ms:.4f} bytes={qk_bytes} GB/s={qk_gbps:.1f}")

    weights = torch.empty_like(scores)

    def softmax_scores():
        torch.softmax(scores, dim=-1, out=weights)

    sm_ms = median_ms(softmax_scores)
    sm_bytes = scores.nbytes + weights.nbytes
    sm_gbps = (sm_bytes / 1e9) / (sm_ms / 1e3)
    print(f"softmax ms={sm_ms:.4f} bytes={sm_bytes} GB/s={sm_gbps:.1f}")

    out = torch.empty(1, 32, 1, 128, device="cuda", dtype=torch.float16)

    def pv():
        torch.matmul(weights, v, out=out)

    pv_ms = median_ms(pv)
    pv_bytes = weights.nbytes + v.nbytes + out.nbytes
    pv_gbps = (pv_bytes / 1e9) / (pv_ms / 1e3)
    print(f"pv ms={pv_ms:.4f} bytes={pv_bytes} GB/s={pv_gbps:.1f}")

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.attention import scaled_dot_product_attention

    def eager():
        return scaled_dot_product_attention(q, k, v, causal=True)

    def eager_nomask():
        return scaled_dot_product_attention(q, k, v, causal=False)

    def fused():
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)

    for name, fn in [("eager", eager), ("eager_nomask", eager_nomask), ("fused", fused)]:
        ms = median_ms(fn)
        print(f"{name} ms={ms:.4f}")

if __name__ == "__main__":
    main()
