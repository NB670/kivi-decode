"""Build the README figures from results/raw/*.csv (one CSV per benchmark job).

No GPU needed: python plots/make_plots.py
"""
import csv
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "plots"

# Fixed categorical order (slots 1-4 of a CVD-validated palette); a variant keeps its color everywhere.
VARIANTS = [
    ("sdpa_fp16", "PyTorch SDPA fp16", "#2a78d6"),
    ("triton_fp16", "Triton split-K fp16", "#eb6834"),
    ("kivi4", "KIVI 4-bit", "#1baf7a"),
    ("kivi2", "KIVI 2-bit", "#eda100"),
]
GPU_ORDER = [("a100", "A100-PCIe-40GB"), ("l40s", "L40S"), ("rtx6000", "Quadro RTX 6000")]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def load():
    rows = []
    for path in sorted(glob.glob(str(ROOT / "results" / "raw" / "*.csv"))):
        if Path(path).name == "ppl.csv":
            continue
        with open(path) as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def series(rows, gpu, variant, field, batch=1, hkv=32):
    pts = sorted((int(r["ctx"]), float(r[field])) for r in rows
                 if r["gpu"] == gpu and r["variant"] == variant and int(r["batch"]) == batch and int(r["hkv"]) == hkv)
    return [p[0] for p in pts], [p[1] for p in pts]


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context length (tokens)", color=INK2, fontsize=9)


def label_ends(ax, ends, gap=11):
    """Direct labels at each line's last point, nudged apart vertically so none overlap."""
    fig = ax.figure
    fig.canvas.draw()
    pts = sorted((ax.transData.transform((x, y))[1], x, y, text) for x, y, text in ends)
    placed = []
    for ypx, x, y, text in pts:
        target = max(ypx, placed[-1] + gap) if placed else ypx
        placed.append(target)
        ax.annotate(text, (x, y), xytext=(4, (target - ypx) * 72 / fig.dpi), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")


def panels(rows, field, ylabel, fname, logy, suptitle):
    gpus = [g for g in GPU_ORDER if any(r["gpu"] == g[0] for r in rows)]
    if not gpus:
        return
    fig, axes = plt.subplots(1, len(gpus), figsize=(4.6 * len(gpus), 3.8), squeeze=False, facecolor=SURFACE)
    for ax, (slug, name) in zip(axes[0], gpus):
        style(ax, name)
        ends = []
        for variant, label, color in VARIANTS:
            x, y = series(rows, slug, variant, field)
            if not x:
                continue
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=4, label=label)
            ends.append((x[-1], y[-1], label.split(" ")[-1] if variant.startswith("kivi") else label.split(" ")[0]))
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        if field == "pct_peak":  # above 100%: the cache fits in L2, so DRAM is not the limit
            ax.axhline(100, color=INK2, linewidth=1, linestyle=":")
            ax.annotate("DRAM rating", (0.92, 100), xycoords=("axes fraction", "data"), xytext=(0, 4),
                        textcoords="offset points", fontsize=7, color=INK2, ha="right")
        label_ends(ax, ends)
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.suptitle(suptitle, color=INK, fontsize=12, y=1.08)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / fname, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", OUT / fname)


def speedup(rows):
    gpus = [g for g in GPU_ORDER if any(r["gpu"] == g[0] for r in rows)]
    if not gpus:
        return
    fig, axes = plt.subplots(1, len(gpus), figsize=(4.6 * len(gpus), 3.8), squeeze=False, facecolor=SURFACE)
    for ax, (slug, name) in zip(axes[0], gpus):
        style(ax, name)
        bx, base = series(rows, slug, "sdpa_fp16", "ms")
        _, base_bytes = series(rows, slug, "sdpa_fp16", "bytes")
        for variant, label, color in VARIANTS[2:]:
            x, ms = series(rows, slug, variant, "ms")
            _, b = series(rows, slug, variant, "bytes")
            common = [c for c in x if c in bx]
            if not common:
                continue
            sp = [base[bx.index(c)] / ms[x.index(c)] for c in common]
            ratio = [base_bytes[bx.index(c)] / b[x.index(c)] for c in common]
            ax.plot(common, sp, color=color, linewidth=2, marker="o", markersize=4, label=f"{label} measured")
            ax.plot(common, ratio, color=color, linewidth=1.5, linestyle="--", label=f"{label} byte ratio")
        ax.axhline(1, color=INK2, linewidth=1)
        ax.set_ylabel("speedup over PyTorch SDPA fp16", color=INK2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0),
               labelcolor=INK)
    fig.suptitle("Speedup vs. bytes saved (batch 1, 32 heads)", color=INK, fontsize=12, y=1.08)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "speedup_vs_bytes.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", OUT / "speedup_vs_bytes.png")


def main():
    rows = load()
    panels(rows, "ms", "decode attention time (ms)", "decode_latency.png", True,
           "One-token decode attention, batch 1, 32 heads, head dim 128")
    panels(rows, "pct_peak", "% of DRAM bandwidth rating", "pct_peak.png", False,
           "Effective bandwidth (bytes model / time)")
    speedup(rows)


if __name__ == "__main__":
    main()
