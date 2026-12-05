"""Greedy decoding with the Qwen4 MTP head as a drafter of num_draft tokens.

Each round feeds the main model [y, d1..dk]: y the last emitted token, d the
MTP drafts. The deltanet and PLE layers record their state after each token
(`cache.steps`), so a rejection rewinds them to the last accepted token and the
KV caches trim the rest: nothing is fed twice.

Compares against plain greedy decoding (mlx_lm.stream_generate) on the same
prompts and checks the tokens match.
"""

import argparse
import time

import mlx.core as mx

from mlx_lm import load, stream_generate
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, make_prompt_cache
from mlx_lm.models.qwen4_exp.layers import rewind_steps

PROMPTS = [
    "Explain how a hash map handles collisions, with a short Python example.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List the planets of the solar system with one fact about each.",
]


def _walk(cache):
    for c in cache:
        if isinstance(c, CacheList):
            yield from _walk(c.caches)
        else:
            yield c


def capture(cache):
    for c in _walk(cache):
        if isinstance(c, ArraysCache):
            c.steps = {}


def rewind(cache, kept, fed):
    for c in _walk(cache):
        if isinstance(c, ArraysCache) and c.steps is not None:
            rewind_steps(c, kept)
        elif isinstance(c, KVCache):
            c.trim(fed - kept)


def mtp_generate(model, prompt, max_tokens, eos, num_draft=1, prefill_step=2048):
    cache = make_prompt_cache(model)
    mcache = model.make_mtp_cache()
    x = mx.array(prompt)[None]

    # Prefill the main model in chunks, then the MTP over the same positions
    # with the token after each one.
    hidden_parts = []
    for s in range(0, x.shape[1], prefill_step):
        logits, h = model.forward_with_hidden(x[:, s : s + prefill_step], cache)
        mx.eval(logits, h)
        hidden_parts.append(h)
    hidden = mx.concatenate(hidden_parts, axis=1)
    y = logits[:, -1].argmax(-1)
    next_ids = mx.concatenate([x[:, 1:], y[:, None]], axis=1)
    for s in range(0, x.shape[1], prefill_step):
        mlog, mstreams = model.mtp_forward(
            hidden[:, s : s + prefill_step], next_ids[:, s : s + prefill_step], mcache
        )

    def draft(mlog, mstreams):
        """num_draft tokens: the first from the last real MTP position, the rest
        by feeding the MTP its own streams and draft (speculative MTP entries)."""
        d = mlog[:, -1:].argmax(-1)
        ds = [d]
        for _ in range(num_draft - 1):
            mlog, mstreams = model.mtp_forward(mstreams[:, -1:], d, mcache)
            d = mlog[:, -1:].argmax(-1)
            ds.append(d)
        return mx.concatenate(ds, axis=1)[0]

    ds = draft(mlog, mstreams)
    mx.eval(y, ds)
    out = [y.item()]
    rounds = fed = drafted_ok = 0
    accept_at = [0] * num_draft
    tic = time.perf_counter()
    while len(out) < max_tokens and out[-1] not in eos:
        m = 0
        ds = ds.tolist()
        inputs = mx.array([[out[-1]] + ds])
        capture(cache)
        logits, h = model.forward_with_hidden(inputs, cache)
        g = logits[0].argmax(-1)
        mx.eval(g, h)
        rounds += 1
        fed += inputs.shape[1]
        g = g.tolist()
        a = 0
        while a < num_draft and g[m + a] == ds[a]:
            accept_at[a] += 1
            a += 1
        drafted_ok += a
        emitted = ds[:a] + [g[m + a]]
        out += emitted
        # Drop the speculative MTP entries, then add the real positions.
        for c in mcache:
            c.trim(num_draft - 1)
        mlog, mstreams = model.mtp_forward(
            h[:, m : m + a + 1], mx.array([emitted]), mcache
        )
        rewind(cache, a + 1, inputs.shape[1])
        ds = draft(mlog, mstreams)
    mx.eval(ds)
    toc = time.perf_counter() - tic
    out = out[:max_tokens]
    if any(t in eos for t in out):
        out = out[: next(i for i, t in enumerate(out) if t in eos) + 1]
    return out, {
        "tps": (len(out) - 1) / toc,
        "accept_at": [c / max(rounds, 1) for c in accept_at],
        "tokens_per_round": (len(out) - 1) / max(rounds, 1),
        "fed_per_round": fed / max(rounds, 1),
    }


def baseline(model, tok, prompt, max_tokens):
    tokens, last = [], None
    for r in stream_generate(model, tok, prompt, max_tokens=max_tokens):
        tokens.append(r.token)
        last = r
    return tokens, last.generation_tps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--num-draft", type=int, nargs="+", default=[1, 2])
    args = p.parse_args()

    model, tok = load(args.model, tokenizer_config={"trust_remote_code": True})
    eos = set(tok.eos_token_ids)

    # Warm up both paths.
    warm = tok.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True)
    baseline(model, tok, warm, 16)
    for k in args.num_draft:
        mtp_generate(model, warm, 16, eos, num_draft=k)

    for prompt in PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        base, base_tps = baseline(model, tok, ids, args.max_tokens)
        print(f"{prompt[:40]}\n  base   {base_tps:6.1f} tok/s")
        for k in args.num_draft:
            spec, stats = mtp_generate(model, ids, args.max_tokens, eos, num_draft=k)
            same = next(
                (i for i, (a, b) in enumerate(zip(base, spec)) if a != b),
                min(len(base), len(spec)),
            )
            accept = "/".join(f"{x:.2f}" for x in stats["accept_at"])
            print(
                f"  k={k}    {stats['tps']:6.1f} tok/s ({stats['tps'] / base_tps:.2f}x)"
                f"  accept@pos {accept}  tok/round {stats['tokens_per_round']:.2f}"
                f"  fed/round {stats['fed_per_round']:.2f}  identical {same}/{len(base)}"
            )

if __name__ == "__main__":
    main()
