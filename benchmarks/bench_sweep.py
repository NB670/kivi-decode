import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from timing import median_ms
from src.attention import scaled_dot_product_attention

def main():
    print(torch.cuda.get_device_name(0), flush=True)
    for seq in [512, 1024, 2048, 4096, 8192, 16384]:
        q = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 32, seq, 128, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)

        def eager_nomask():
            return scaled_dot_product_attention(q, k, v, causal=False)

        def fused():
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=False
            )

        print(
            f"seq={seq} eager_nomask={median_ms(eager_nomask):.4f} "
            f"fused={median_ms(fused):.4f}",
            flush=True,
        )

if __name__ == "__main__":
    main()