"""WikiText-2 perplexity with a KIVI-quantized KV cache, measured during decoding.

Each 2048-token chunk is prefilled for 512 tokens in full precision. The
remaining tokens are then fed one at a time (teacher forcing), so every
prediction after the prefill reads its history through the quantized cache.
Only those decode-step predictions are scored.
"""
import argparse
import csv
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from eval.kivi_attention import register  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, choices=[16, 4, 2], required=True)
    ap.add_argument("--residual", type=int, default=128)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--prefill", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16, help="chunks decoded together")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation=register(args.bits, args.residual)
    ).cuda().eval()

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    chunks = ids[: args.chunks * args.ctx].view(args.chunks, args.ctx).cuda()

    nll, count = 0.0, 0
    with torch.inference_mode():
        for batch in chunks.split(args.batch):
            past = model(batch[:, : args.prefill], use_cache=True).past_key_values
            for t in range(args.prefill, args.ctx - 1):
                out = model(batch[:, t : t + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                logp = torch.log_softmax(out.logits[:, -1].float(), dim=-1)
                nll -= logp.gather(1, batch[:, t + 1 : t + 2]).sum().item()
                count += batch.shape[0]
            print(f"chunks done, running ppl {math.exp(nll / count):.4f}", flush=True)

    ppl = math.exp(nll / count)
    job = os.environ.get("SLURM_JOB_ID", "local")
    print(f"PPL bits={args.bits} residual={args.residual} ppl={ppl:.4f} tokens={count} job={job}", flush=True)

    out_path = ROOT / "results" / "raw" / "ppl.csv"
    new = not out_path.exists()
    with open(out_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["bits", "residual", "ppl", "tokens", "job_id"])
        w.writerow([args.bits, args.residual, f"{ppl:.4f}", count, job])


if __name__ == "__main__":
    main()
