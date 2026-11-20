import os

import torch

# Without a GPU, run Triton kernels through the CPU interpreter. This must be set
# before triton is first imported, which is why it lives at the top of conftest.
if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"
