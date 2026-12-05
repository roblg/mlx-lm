"""GSM8K accuracy, greedy, thinking off.

Thinking off keeps answers short (minutes, not hours, per variant) and leaves
the model no room to notice and fix its own slips, which makes the score more
sensitive to quantization damage. 200 problems give a standard error of about
3 points at 75%, so this is a coarse check; KL is the sensitive one.

    python local/quality/gsm8k.py --model ~/models/qwen4/Qwen4-35B-A3B-6bit-mtp \
        --out results/6bit-gsm8k.jsonl
"""

import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import stream_generate

from common import DATA, chat_ids, load_model, log

INSTRUCTION = (
    "\n\nSolve the problem step by step. End with a final line of the form "
    "'Answer: <number>'."
)
NUM = r"-?[\d,]*\.?\d+"


def extract(text):
    m = re.findall(r"Answer:\s*\$?\s*(" + NUM + ")", text)
    if not m:
        m = re.findall(NUM, text)
    if not m:
        return None
    v = m[-1].replace(",", "")
    try:
        return float(v)
    except ValueError:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--out")
    args = p.parse_args()

    model, tok = load_model(args.model)
    rows = [json.loads(l) for l in open(DATA / "gsm8k_test.jsonl")][: args.n]
    out = open(args.out, "w") if args.out else None
    correct, tokens, t0 = 0, 0, time.time()
    for i, r in enumerate(rows):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        ids = chat_ids(tok, r["question"] + INSTRUCTION, effort="off")
        text, n = "", 0
        for resp in stream_generate(model, tok, ids, max_tokens=args.max_tokens):
            text += resp.text
            n += 1
        pred = extract(text)
        ok = pred is not None and abs(pred - gold) < 1e-6
        correct += ok
        tokens += n
        if out:
            out.write(json.dumps({"i": i, "gold": gold, "pred": pred, "ok": ok,
                                  "tokens": n, "text": text}) + "\n")
        log(f"{i:4d} {'ok ' if ok else 'BAD'} gold {gold:g} pred {pred}  tokens {n}  "
            f"acc {correct / (i + 1):.3f}  {time.time() - t0:.0f}s")
    acc = correct / len(rows)
    se = (acc * (1 - acc) / len(rows)) ** 0.5
    print(f"{Path(args.model).name}: GSM8K {correct}/{len(rows)} = {acc:.1%} (± {se:.1%} s.e.)  "
          f"{tokens / len(rows):.0f} tokens/answer  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
