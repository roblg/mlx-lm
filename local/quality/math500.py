"""MATH-500 accuracy, greedy, thinking off (or on with --thinking).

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
    s = s.strip().replace("\n", "")
    s = re.split(r"\\q?quad", s)[0]  # "x \quad (remainder ...)": keep the answer
    s = re.sub(r"\\text\{\s+[^}]*\}\s*$", "", s)  # trailing units: "5 \text{ cm}"
    s = s.replace("{,}", ",")
    s = re.sub(r"\\[,;:! ]", "", s)  # spacing commands
    s = s.replace("\\textbf", "\\text").replace("\\\\", "\\")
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
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?|-?\d+(\.\d+)?", s):  # 58,500 but not -2,1
        s = s.replace(",", "")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
    return s


def _choice(s):
    m = re.fullmatch(r"\(?([A-E])\)?", s)
    return m[1] if m else s


def equivalent(pred, gold):
    if pred is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if a == b or a.lower() == b.lower() or _choice(a) == _choice(b):
        return True
    # Unordered lists of solutions: "1,-2" vs "-2,1" (not intervals or tuples).
    if "," in a and not re.search(r"[()\[\]{}]", a + b):
        if sorted(a.split(",")) == sorted(b.split(",")):
            return True
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch", type=int, default=8, help="sequences generating at once")
    p.add_argument("--chunk", type=int, default=0,
                   help="prompts per batch_generate call (default --batch); finished slots refill "
                        "within a call, so a larger chunk keeps long answers from stalling a batch")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--cache-limit-gb", type=float, default=4,
                   help="cap MLX's buffer cache: long batched runs otherwise exhaust Metal's "
                        "buffer count (metal::malloc resource limit)")
    p.add_argument("--max-chunks", type=int, default=0,
                   help="stop after this many chunks (results stay in .partial); exit status 3")
    p.add_argument("--thinking", action="store_true",
                   help="use the template's default (thinking, high effort); raise --max-tokens")
    p.add_argument("--out")
    args = p.parse_args()

    import mlx.core as mx

    mx.set_cache_limit(int(args.cache_limit_gb * 2**30))
    model, tok = load_model(args.model)
    rows = [json.loads(l) for l in open(DATA / "math500.jsonl")][: args.n]
    effort = None if args.thinking else "off"
    prompts = [chat_ids(tok, r["problem"] + INSTRUCTION, effort=effort) for r in rows]
    texts, ntoks, t0 = [], [], time.time()
    if args.out and Path(args.out + ".partial").exists():  # resume
        for line in open(args.out + ".partial"):
            x = json.loads(line)
            texts.append(x["text"])
            ntoks.append(x["tokens"])
        log(f"resuming after {len(texts)} done")
    step = args.chunk or args.batch
    chunks = 0
    for i in range(len(texts), len(rows), step):
        if args.max_chunks and chunks == args.max_chunks:
            log(f"stopping after {chunks} chunks at {len(texts)}")
            raise SystemExit(3)
        chunks += 1
        chunk = prompts[i : i + step]
        if len(chunk) == 1:
            toks = [r.token for r in stream_generate(model, tok, chunk[0], max_tokens=args.max_tokens)]
            texts.append(tok.decode(toks))
            ntoks.append(len(toks))
        else:
            r = batch_generate(model, tok, chunk, max_tokens=args.max_tokens, return_token_ids=True,
                               completion_batch_size=args.batch,
                               prefill_batch_size=min(8, args.batch))
            texts += r.texts
            ntoks += [len(t) for t in r.token_ids]
        mx.clear_cache()
        done = len(texts)
        if args.out:  # partial results, so a crash keeps what's done
            with open(args.out + ".partial", "w") as f:
                for row, t, n in zip(rows, texts, ntoks):
                    f.write(json.dumps({"id": row["unique_id"], "tokens": n, "text": t}) + "\n")
        acc = sum(equivalent(last_boxed(t), r["answer"]) for t, r in zip(texts, rows)) / done
        log(f"{done:4d}/{len(rows)}  acc {acc:.3f}  {time.time() - t0:.0f}s")

    results = []
    for r, t, n in zip(rows, texts, ntoks):
        pred = last_boxed(t)
        results.append({"id": r["unique_id"], "level": r["level"], "subject": r["subject"],
                        "gold": r["answer"], "pred": pred, "ok": equivalent(pred, r["answer"]),
                        "chars": len(t), "tokens": n, "text": t})
    if args.out:
        with open(args.out, "w") as f:
            for x in results:
                f.write(json.dumps(x) + "\n")
        Path(args.out + ".partial").unlink(missing_ok=True)
    n = len(results)
    acc = sum(x["ok"] for x in results) / n
    se = (acc * (1 - acc) / n) ** 0.5
    by_level = {}
    for x in results:
        by_level.setdefault(x["level"], []).append(x["ok"])
    levels = "  ".join(f"L{k} {sum(v) / len(v):.0%}" for k, v in sorted(by_level.items()))
    unboxed = sum(x["pred"] is None for x in results)
    cut = sum(x["tokens"] >= args.max_tokens for x in results)
    mean_tokens = sum(x["tokens"] for x in results) / n
    print(f"{Path(args.model).name}: MATH-500 {sum(x['ok'] for x in results)}/{n} = {acc:.1%} "
          f"(± {se:.1%} s.e.)  {levels}  no \\boxed: {unboxed}  cut off: {cut}  "
          f"{mean_tokens:.0f} tokens/answer  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
