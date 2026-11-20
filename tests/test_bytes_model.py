import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from bytes_model import bytes_fp16, bytes_kivi  # noqa: E402
from kivi import KIVICache  # noqa: E402


def test_fp16_matches_part1():
    # Part 1 REPORT.md: "At context 16384 the fused call moves 268,451,840 bytes."
    assert bytes_fp16(1, 32, 32, 16384, 128) == 268_451_840


def test_kivi_adds_q_and_output():
    c = KIVICache(1, 8, 128, 64, 2, residual=0, device="cpu")
    assert bytes_kivi(c, Hq=32) == c.nbytes() + 2 * 1 * 32 * 128 * 2
