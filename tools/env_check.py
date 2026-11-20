"""Print versions and run a tiny Triton fp16 dot product on the current GPU."""
import torch
import triton
import triton.language as tl

print("torch", torch.__version__, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))


@triton.jit
def _dot(a_ptr, b_ptr, c_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    m = tl.arange(0, M)
    k = tl.arange(0, K)
    n = tl.arange(0, N)
    a = tl.load(a_ptr + m[:, None] * K + k[None, :])
    b = tl.load(b_ptr + k[:, None] * N + n[None, :])
    tl.store(c_ptr + m[:, None] * N + n[None, :], tl.dot(a, b))


a = torch.randn(16, 64, device="cuda", dtype=torch.float16)
b = torch.randn(64, 16, device="cuda", dtype=torch.float16)
c = torch.empty(16, 16, device="cuda", dtype=torch.float32)
try:
    _dot[(1,)](a, b, c, 16, 64, 16)
    err = (c - a.float() @ b.float()).abs().max().item()
    print(f"TRITON_OK max_err={err:.2e}" if err < 1e-2 else f"TRITON_BAD max_err={err:.2e}")
except Exception as e:  # report and continue so the package check still runs
    print("TRITON_FAIL", type(e).__name__, e)

for pkg in ["transformers", "datasets", "matplotlib", "pytest", "numpy"]:
    try:
        print(pkg, __import__(pkg).__version__)
    except Exception as e:
        print("MISSING", pkg, e)
