"""Check Server V2's MTP decoding against plain decoding, in process.

For each --mtp-drafts value, start an engine and run:
  solo    the three mtp_generate.py prompts and a code prompt, one at a time,
          greedy: tokens must match the plain run (0 drafts), and decode tok/s
  follow  a second turn on the first answer: the cache store entry must carry
          the MTP cache (logged acceptance stays high), tokens match
  pair    two requests at once: the first starts alone, then joins the batch
          when the second arrives; tokens match the plain run
  sampled temperature 0.7: the rate of drafts kept, and the run completes

    PYTHONPATH=. python local/server_mtp_check.py ~/models/qwen4/Qwen4-35B-A3B
"""

import argparse
import asyncio
import json
import logging
import time

from mlx_lm import load
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.engine import core, protocol

PROMPTS = [
    "Explain how a hash map handles collisions, with a short Python example.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List the planets of the solar system with one fact about each.",
    "Write a Python function that parses an ISO 8601 duration like P3DT4H5M "
    "into seconds, with unit tests.",
]


def chat(tok, messages):
    return tuple(
        tok.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
    )


async def run(engine, tokens, params):
    """The generated tokens, and the decode tok/s after the first token."""
    handle = engine.submit(protocol.Request(tokens=tokens, params=params))
    out, first = [], None
    async for update in engine.updates(handle):
        for event in update.events:
            if first is None:
                first = time.perf_counter()
            out += event.token_ids
    tps = (len(out) - 1) / (time.perf_counter() - first) if len(out) > 1 else 0
    return out, tps


async def check(model, tok, drafts, max_tokens):
    engine = core.Engine(
        model,
        tok,
        config=settings.EngineConfig(mtp_drafts=drafts, max_tokens=max_tokens),
    )
    await engine.start()
    greedy = settings.GenerationParams(max_tokens=max_tokens)
    res = {"drafts": drafts, "solo": [], "follow": None, "pair": None}
    try:
        warm = chat(tok, [{"role": "user", "content": "Hi"}])
        await run(engine, warm, settings.GenerationParams(max_tokens=8))

        for prompt in PROMPTS:
            ids = chat(tok, [{"role": "user", "content": prompt}])
            out, tps = await run(engine, ids, greedy)
            res["solo"].append({"tokens": out, "tps": round(tps, 1)})

        first = res["solo"][0]["tokens"]
        follow = chat(
            tok,
            [
                {"role": "user", "content": PROMPTS[0]},
                {"role": "assistant", "content": tok.decode(first)},
                {"role": "user", "content": "Now show the same with open addressing."},
            ],
        )
        out, tps = await run(engine, follow, greedy)
        res["follow"] = {"tokens": out, "tps": round(tps, 1)}

        a = chat(tok, [{"role": "user", "content": PROMPTS[1]}])
        b = chat(tok, [{"role": "user", "content": PROMPTS[2]}])
        task_a = asyncio.create_task(run(engine, a, greedy))
        await asyncio.sleep(1.0)
        out_b = await run(engine, b, greedy)
        out_a = await task_a
        res["pair"] = {"a": out_a[0], "b": out_b[0]}

        sampled = settings.GenerationParams(
            max_tokens=max_tokens, temperature=0.7, top_p=0.95, top_k=40
        )
        ids = chat(tok, [{"role": "user", "content": PROMPTS[3]}])
        out, tps = await run(engine, ids, sampled)
        res["sampled"] = {"n": len(out), "tps": round(tps, 1)}
    finally:
        await engine.close()
    return res


def same_prefix(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--drafts", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    model, tok = load(a.model, tokenizer_config={"trust_remote_code": True})
    results = [asyncio.run(check(model, tok, d, a.max_tokens)) for d in a.drafts]
    base = results[0]
    for r in results:
        line = {"drafts": r["drafts"]}
        line["tps"] = [s["tps"] for s in r["solo"]] + [r["follow"]["tps"]]
        line["sampled_tps"] = r["sampled"]["tps"]
        if r is not base:
            line["identical"] = [
                f"{same_prefix(s['tokens'], t['tokens'])}/{len(t['tokens'])}"
                for s, t in zip(r["solo"] + [r["follow"]], base["solo"] + [base["follow"]])
            ]
            line["pair_identical"] = [
                f"{same_prefix(r['pair'][k], base['pair'][k])}/{len(base['pair'][k])}"
                for k in ("a", "b")
            ]
        print(json.dumps(line), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main()
