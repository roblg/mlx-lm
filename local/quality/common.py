"""Shared pieces of the quality harness: model loading, prompts, teacher-forced logits."""

import json
import os
import sys
from pathlib import Path

import mlx.core as mx

from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

DATA = Path(os.environ.get("QEVAL_DATA", Path.home() / "models/qwen4/eval/data"))
DEBUG = bool(os.environ.get("DEBUG"))

# Spec-Bench's 80 MT-Bench prompts come in 8 categories of 10; the rest are 80 each.
MT_BENCH = {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}


def log(*a):
    if DEBUG:
        print(*a, file=sys.stderr, flush=True)


def load_model(path):
    """QEVAL_DTYPE=float32 casts every floating-point parameter (norms, quantization
    scales and biases, unquantized weights) so activations are computed in fp32."""
    model, tok = load(path, tokenizer_config={"trust_remote_code": True})
    dtype = os.environ.get("QEVAL_DTYPE")
    if dtype:
        model.set_dtype(getattr(mx, dtype))
        log(f"parameters cast to {dtype}")
    return model, tok


def spec_bench(per_category=10):
    """`per_category` prompts from each Spec-Bench task, spread evenly; first turn only."""
    groups = {}
    for line in open(DATA / "spec_bench.jsonl"):
        row = json.loads(line)
        cat = "mt_bench" if row["category"] in MT_BENCH else row["category"]
        groups.setdefault(cat, []).append(row)
    out = []
    for cat, rows in groups.items():
        step = len(rows) // per_category
        for row in rows[::step][:per_category]:
            out.append({"id": row["question_id"], "category": cat, "prompt": row["turns"][0]})
    return out


def long_prompts(tok, n, target_tokens):
    """`n` long-context prompts of about `target_tokens` tokens: Spec-Bench
    summarization, RAG and QA prompts stacked as numbered tasks, of which the
    model is asked to answer only the last. Earlier tasks are long context."""
    pool = []
    for line in open(DATA / "spec_bench.jsonl"):
        row = json.loads(line)
        if row["category"] in ("summarization", "rag", "qa"):
            pool.append(row["turns"][0])
    out, j = [], 0
    for i in range(n):
        parts, size = [], 0
        while size < target_tokens:
            text = pool[j % len(pool)]
            j += 1
            parts.append(text)
            size += len(tok.encode(text))
        body = "\n\n".join(f"### Task {k + 1}\n{t}" for k, t in enumerate(parts))
        prompt = (f"Below are {len(parts)} tasks. Read them all, but answer only "
                  f"Task {len(parts)}.\n\n{body}")
        out.append({"id": f"long{i}", "category": f"long{target_tokens // 1000}k", "prompt": prompt})
    return out


def chat_ids(tok, prompt, effort=None):
    # mlx-lm's wrapper passes enable_thinking=True, which conflicts with effort "off".
    kw = {} if effort is None else {"reasoning_effort": effort, "enable_thinking": effort != "off"}
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, **kw
    )


def response_logits(model, prompt_ids, response_ids, chunk=2048, stepwise=False):
    """Teacher-forced logits [len(response), vocab] predicting each response token.

    The prompt is prefilled through the cache in chunks (logits discarded), so
    only the response positions go through the LM head at full width.
    """
    cache = make_prompt_cache(model)
    head = prompt_ids[:-1]
    for i in range(0, len(head), chunk):
        model(mx.array(head[i : i + chunk])[None], cache=cache)
        mx.eval([c.state for c in cache])
    feed = prompt_ids[-1:] + response_ids[:-1]
    if not stepwise:
        return model(mx.array(feed)[None], cache=cache)[0]
    # One token at a time, as generation computes them.
    out = []
    for t in feed:
        out.append(model(mx.array([[t]]), cache=cache)[0, 0])
        mx.eval(out[-1])
    return mx.stack(out)
