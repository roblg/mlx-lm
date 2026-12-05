"""The rounding floor: KL between a model's own batched and one-token-at-a-time
next-token distributions on the reference answers. Same weights, same inputs;
only the order and grouping of the floating-point work differ.

    QEVAL_DTYPE=float32 python local/quality/floor.py --model ... --ref ~/models/qwen4/eval/ref-8bit
"""

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from common import load_model, log, response_logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ref", required=True, help="a make_ref.py directory; only its texts are used")
    p.add_argument("--out")
    args = p.parse_args()
    samples = [json.loads(l) for l in open(Path(args.ref) / "samples.jsonl")]
    model, _ = load_model(args.model)
    kls, top1, t0 = [], [], time.time()
    for n, s in enumerate(samples):
        a = response_logits(model, s["prompt_ids"], s["response_ids"]).astype(mx.float32)
        b = response_logits(model, s["prompt_ids"], s["response_ids"], stepwise=True).astype(mx.float32)
        la = a - mx.logsumexp(a, -1, keepdims=True)
        lb = b - mx.logsumexp(b, -1, keepdims=True)
        kl = (mx.exp(la) * (la - lb)).sum(-1)
        same = la.argmax(-1) == lb.argmax(-1)
        mx.eval(kl, same)
        kls.append(np.array(kl))
        top1.append(np.array(same))
        log(f"{n:3d} kl {float(kl.mean()):.4f}  {time.time() - t0:.0f}s")
    kl, same = np.concatenate(kls), np.concatenate(top1)
    r = {"model": str(Path(args.model).resolve()), "dtype": os.environ.get("QEVAL_DTYPE", "default"),
         "kl": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)), "top1": float(same.mean())}
    print(f"{Path(args.model).name} [{r['dtype']}]: floor KL {r['kl']:.4f} (p99 {r['kl_p99']:.3f})  "
          f"top-1 same {r['top1']:.2%}  {time.time() - t0:.0f}s")
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
