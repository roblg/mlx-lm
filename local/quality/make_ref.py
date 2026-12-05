"""Build the KL reference: the reference model's greedy answers to Spec-Bench
prompts, and its top-k log-probabilities at every answer position.

Prompts alternate thinking (the template default) and thinking off, so the
corpus has both reasoning text and final answers.

    python local/quality/make_ref.py --model ~/models/qwen4/Qwen4-35B-A3B-8bit-mtp \
        --out ~/models/qwen4/eval/ref-8bit
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm import stream_generate

from common import chat_ids, load_model, log, long_prompts, response_logits, spec_bench


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-category", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--top-k", type=int, default=128)
    p.add_argument("--long-tokens", type=int, default=0,
                   help="instead of Spec-Bench prompts, --long-n stacked prompts of this many tokens")
    p.add_argument("--long-n", type=int, default=20)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(args.model)
    samples, idx, logp = [], [], []
    t0 = time.time()
    prompts = (long_prompts(tok, args.long_n, args.long_tokens) if args.long_tokens
               else spec_bench(args.per_category))
    for n, s in enumerate(prompts):
        effort = None if n % 2 == 0 else "off"
        ids = chat_ids(tok, s["prompt"], effort)
        resp = [r.token for r in stream_generate(model, tok, ids, max_tokens=args.max_tokens)]
        lp = response_logits(model, ids, resp).astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        top = mx.argsort(-lp, axis=-1)[:, : args.top_k]
        vals = mx.take_along_axis(lp, top, axis=-1)
        mx.eval(top, vals)
        greedy_match = float((top[:, 0] == mx.array(resp)).astype(mx.float32).mean())
        idx.append(np.array(top, dtype=np.int32))
        logp.append(np.array(vals, dtype=np.float32))
        samples.append({**s, "thinking": effort is None, "prompt_ids": ids, "response_ids": resp})
        log(f"{n:3d} {s['category']:15s} prompt {len(ids):5d} resp {len(resp):4d} "
            f"argmax==generated {greedy_match:.3f}  {time.time() - t0:.0f}s")
    np.savez(out / "topk.npz", idx=np.concatenate(idx), logp=np.concatenate(logp))
    with open(out / "samples.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    meta = {"model": str(Path(args.model).resolve()), **{k: v for k, v in vars(args).items() if k != "out"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(samples)} samples, {sum(len(s['response_ids']) for s in samples)} positions, "
          f"{time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
