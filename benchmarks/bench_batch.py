import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from timing import median_ms

def main():
    print(torch.cuda.get_device_name(0), flush=True)
    for seq in [512, 16384]:
        for batch in [1, 2, 4, 8]:
            q = torch.randn(batch, 32, 1, 128, device="cuda", dtype=torch.float16)
            k = torch.randn(batch, 32, seq, 128, device="cuda", dtype=torch.float16)
            v = torch.randn_like(k)

            def fused():
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=False
                )

            print(f"seq={seq} batch={batch} fused={median_ms(fused):.4f}", flush=True)

if __name__ == "__main__":
    main()