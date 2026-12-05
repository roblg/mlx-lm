"""Decoding speed and MTP acceptance per Spec-Bench category.

For each prompt: plain greedy decoding, then MTP speculative decoding (the
overlapped decoder) with each --num-draft. Speeds are total tokens over total
time per category, so long answers weigh more. Uses local/fuse.py unless
--no-fuse; honours QEVAL_DTYPE like the other scripts.

    python local/quality/specbench_speed.py --model ~/models/qwen4/Qwen4-35B-A3B-e6-n6-o8 \
        --out results/e6-n6-o8-speed.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from common import chat_ids, load_model, log, spec_bench  # noqa: E402
from mtp_generate import DECODERS, baseline  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--per-category", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--num-draft", type=int, nargs="+", default=[1, 2])
    p.add_argument("--no-fuse", action="store_true")
    p.add_argument("--out")
    args = p.parse_args()
    if not args.no_fuse:
        import fuse

        fuse.apply()
    model, tok = load_model(args.model)
    eos = set(tok.eos_token_ids)
    decode = DECODERS["overlap"]

    warm = chat_ids(tok, "Hi")
    baseline(model, tok, warm, 16)
    for k in args.num_draft:
        decode(model, warm, 16, eos, num_draft=k)

    rows, t0 = [], time.time()
    for n, s in enumerate(spec_bench(args.per_category)):
        ids = chat_ids(tok, s["prompt"])
        tic = time.perf_counter()
        base, _ = baseline(model, tok, ids, args.max_tokens)
        row = {"category": s["category"], "plain": (len(base), time.perf_counter() - tic)}
        for k in args.num_draft:
            tic = time.perf_counter()
            out, st = decode(model, ids, args.max_tokens, eos, num_draft=k)
            row[f"k{k}"] = (len(out), time.perf_counter() - tic, st["tokens_per_round"])
        rows.append(row)
        log(f"{n:3d} {s['category']:15s} " + "  ".join(
            f"{key} {v[0] / v[1]:.1f}" for key, v in row.items() if key != "category")
            + f"  {time.time() - t0:.0f}s")

    def summarize(sel):
        out = {}
        for key in ["plain"] + [f"k{k}" for k in args.num_draft]:
            toks = sum(r[key][0] for r in sel)
            secs = sum(r[key][1] for r in sel)
            out[key] = {"tps": toks / secs}
            if key != "plain":
                out[key]["tokens_per_round"] = sum(r[key][2] for r in sel) / len(sel)
        return out

    result = {"model": str(Path(args.model).resolve()), "fuse": not args.no_fuse,
              "dtype": os.environ.get("QEVAL_DTYPE", "default"),
              "overall": summarize(rows), "by_category": {}}
    for cat in sorted({r["category"] for r in rows}):
        result["by_category"][cat] = summarize([r for r in rows if r["category"] == cat])

    def line(name, s):
        parts = [f"plain {s['plain']['tps']:5.1f}"]
        for k in args.num_draft:
            v = s[f"k{k}"]
            parts.append(f"k={k} {v['tps']:5.1f} ({v['tps'] / s['plain']['tps']:.2f}x, "
                         f"{v['tokens_per_round']:.2f} tok/round)")
        return f"  {name:15s} " + "  ".join(parts)

    print(f"{Path(args.model).name} [{result['dtype']}]  {time.time() - t0:.0f}s")
    print(line("overall", result["overall"]))
    for cat, c in result["by_category"].items():
        print(line(cat, c))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
