"""MATH-500 accuracy, greedy, thinking off.

Harder than GSM8K (competition maths, levels 1-5), so it still separates
variants where GSM8K is saturated. Answers are taken from the last \\boxed{}
and compared after the usual MATH string normalisation, or numerically.

Decoding is launch-bound at batch 1, so batching costs little per step:
--batch 8 runs about as many problems per minute as 8 single-stream runs.

    python local/quality/math500.py --model ~/models/qwen4/Qwen4-35B-A3B-6bit-mtp \
        --out results/6bit-math500.jsonl
"""

import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import batch_generate, stream_generate

from common import DATA, chat_ids, load_model, log

INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def last_boxed(text):
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1 : k]
    return None


def _fix_fracs(s):
    # \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}
    return re.sub(r"\\frac(?!\{)(\w)(?!\})(\w)?", lambda m: "\\frac{%s}{%s}" % (m[1], m[2] or ""), s)


def normalize(s):
    s = s.strip().replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"^[a-zA-Z]\w{0,1}=", "", s)  # "x=5" -> "5"
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = _fix_fracs(s)
    s = re.sub(r"(?<![\d])\.(\d)", r"0.\1", s)
    s = s.rstrip(".")
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", s):
        s = s.replace(",", "")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
    return s


def equivalent(pred, gold):
    if pred is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--out")
    args = p.parse_args()

    model, tok = load_model(args.model)
    rows = [json.loads(l) for l in open(DATA / "math500.jsonl")][: args.n]
    prompts = [chat_ids(tok, r["problem"] + INSTRUCTION, effort="off") for r in rows]
    texts, t0 = [], time.time()
    for i in range(0, len(rows), args.batch):
        chunk = prompts[i : i + args.batch]
        if len(chunk) == 1:
            texts.append("".join(r.text for r in stream_generate(
                model, tok, chunk[0], max_tokens=args.max_tokens)))
        else:
            texts += batch_generate(model, tok, chunk, max_tokens=args.max_tokens).texts
        done = len(texts)
        acc = sum(equivalent(last_boxed(t), r["answer"]) for t, r in zip(texts, rows)) / done
        log(f"{done:4d}/{len(rows)}  acc {acc:.3f}  {time.time() - t0:.0f}s")

    results = []
    for r, t in zip(rows, texts):
        pred = last_boxed(t)
        results.append({"id": r["unique_id"], "level": r["level"], "subject": r["subject"],
                        "gold": r["answer"], "pred": pred, "ok": equivalent(pred, r["answer"]),
                        "chars": len(t), "text": t})
    if args.out:
        with open(args.out, "w") as f:
            for x in results:
                f.write(json.dumps(x) + "\n")
    n = len(results)
    acc = sum(x["ok"] for x in results) / n
    se = (acc * (1 - acc) / n) ** 0.5
    by_level = {}
    for x in results:
        by_level.setdefault(x["level"], []).append(x["ok"])
    levels = "  ".join(f"L{k} {sum(v) / len(v):.0%}" for k, v in sorted(by_level.items()))
    unboxed = sum(x["pred"] is None for x in results)
    print(f"{Path(args.model).name}: MATH-500 {sum(x['ok'] for x in results)}/{n} = {acc:.1%} "
          f"(± {se:.1%} s.e.)  {levels}  no \\boxed: {unboxed}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
