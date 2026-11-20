import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA timing")


@cuda
def test_graph_timing_removes_launch_overhead():
    """Ten tiny kernels per call: eager timing is CPU-bound, graph replay is not."""
    from timing import median_graph_ms, median_ms

    x = torch.zeros(16, device="cuda")

    def many_small():
        for _ in range(10):
            x.add_(1)

    eager, graph = median_ms(many_small), median_graph_ms(many_small)
    assert 0 < graph < eager


@cuda
def test_graph_timing_matches_eager_when_gpu_bound():
    from timing import median_graph_ms, median_ms

    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    eager, graph = median_ms(lambda: a @ a), median_graph_ms(lambda: a @ a)
    assert graph == pytest.approx(eager, rel=0.15)
