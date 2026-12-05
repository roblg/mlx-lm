"""KL divergence of a model's next-token distributions from the reference's.

Teacher-forced on the reference's own answers (make_ref.py). The reference
stored only its top-k log-probs, so KL is computed over those k tokens plus one
lumped "everything else" bucket. Lumping can only lower KL, so this is a
slight underestimate; with k = 128 the tail mass is usually negligible.

Reports, overall and per Spec-Bench category:
  kl        mean KL(ref || model), nats per token
  kl_p99    99th percentile per-token KL (rare large disagreements)
  top1      how often the model's argmax equals the reference's
  nll       mean negative log-likelihood of the reference's answer tokens
            (exp of it is the perplexity on that text)

    python local/quality/kl.py --model ~/models/qwen4/Qwen4-35B-A3B-6bit-mtp \
        --ref ~/models/qwen4/eval/ref-8bit --out results/6bit.json
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from common import load_model, log, response_logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out")
    p.add_argument("--stepwise", action="store_true",
                   help="score one token at a time, as generation does, instead of one batched pass")
    p.add_argument("--fuse", action="store_true", help="apply local/fuse.py first")
    args = p.parse_args()
    if args.fuse:
        import sys

        sys.path.insert(0, str(Path(__file__).parents[1]))
        import fuse

        fuse.apply()

    ref = Path(args.ref)
    samples = [json.loads(l) for l in open(ref / "samples.jsonl")]
    topk = np.load(ref / "topk.npz")
    model, _ = load_model(args.model)

    rows, pos, t0 = [], 0, time.time()
    for n, s in enumerate(samples):
        m = len(s["response_ids"])
        ridx = mx.array(topk["idx"][pos : pos + m])
        rlp = mx.array(topk["logp"][pos : pos + m])
        pos += m
        lq = response_logits(model, s["prompt_ids"], s["response_ids"], stepwise=args.stepwise).astype(mx.float32)
        lq = lq - mx.logsumexp(lq, axis=-1, keepdims=True)
        q = mx.take_along_axis(lq, ridx, axis=-1)
        pr = mx.exp(rlp)
        tail_p = mx.maximum(1 - pr.sum(-1), 1e-12)
        tail_q = mx.maximum(1 - mx.exp(q).sum(-1), 1e-12)
        kl = (pr * (rlp - q)).sum(-1) + tail_p * (mx.log(tail_p) - mx.log(tail_q))
        top1 = lq.argmax(-1) == ridx[:, 0]
        nll = -mx.take_along_axis(lq, mx.array(s["response_ids"])[:, None], axis=-1)[:, 0]
        mx.eval(kl, top1, nll)
        rows.append({"category": s["category"], "thinking": s["thinking"],
                     "kl": np.array(kl), "top1": np.array(top1), "nll": np.array(nll)})
        log(f"{n:3d} {s['category']:15s} kl {float(kl.mean()):.4f} top1 {float(top1.mean()):.3f}"
            f"  {time.time() - t0:.0f}s")

    def summarize(sel):
        kl = np.concatenate([r["kl"] for r in sel])
        return {"kl": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
                "top1": float(np.concatenate([r["top1"] for r in sel]).mean()),
                "nll": float(np.concatenate([r["nll"] for r in sel]).mean()),
                "positions": int(kl.size)}

    result = {"model": str(Path(args.model).resolve()), "ref": str(ref.resolve()),
              "fuse": args.fuse, "stepwise": args.stepwise,
              "dtype": __import__("os").environ.get("QEVAL_DTYPE", "default"), "overall": summarize(rows), "by_category": {},
              "thinking": summarize([r for r in rows if r["thinking"]]),
              "no_thinking": summarize([r for r in rows if not r["thinking"]])}
    for cat in sorted({r["category"] for r in rows}):
        result["by_category"][cat] = summarize([r for r in rows if r["category"] == cat])

    o = result["overall"]
    print(f"{Path(args.model).name}: KL {o['kl']:.4f} (p99 {o['kl_p99']:.3f})  "
          f"top-1 {o['top1']:.3%}  NLL {o['nll']:.4f}  [{o['positions']} positions, "
          f"{time.time() - t0:.0f}s]")
    for cat, c in result["by_category"].items():
        print(f"  {cat:15s} KL {c['kl']:.4f}  top-1 {c['top1']:.3%}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
