"""Greedy decoding with the Qwen4 MTP head as a one-token drafter.

Each round feeds the main model [pending..., y, d]: y is the last emitted token,
d the MTP draft for the token after it, and `pending` the tokens a rejected
round must feed again. The deltanet and PLE states cannot be trimmed, so each
round snapshots them; a rejection restores them, trims the KV caches, and feeds
the kept tokens again with the next round.

Compares against plain greedy decoding (mlx_lm.stream_generate) on the same
prompts and checks the tokens match.
"""

import argparse
import time

import mlx.core as mx

from mlx_lm import load, stream_generate
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, make_prompt_cache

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


def snapshot(cache):
    return [
        (c, list(c.cache), c.left_padding, c.lengths)
        for c in _walk(cache)
        if isinstance(c, ArraysCache)
    ]


def restore(cache, snap, n):
    for c, arrays, left_padding, lengths in snap:
        c.cache, c.left_padding, c.lengths = arrays, left_padding, lengths
    for c in _walk(cache):
        if isinstance(c, KVCache):
            c.trim(n)


def mtp_generate(model, prompt, max_tokens, eos, prefill_step=2048):
    cache = make_prompt_cache(model)
    mcache = model.make_mtp_cache()
    x = mx.array(prompt)[None]

    # Prefill the main model in chunks; the MTP takes each chunk's streams with
    # the token after each position, so it lags by one chunk boundary token.
    hidden_parts = []
    for s in range(0, x.shape[1], prefill_step):
        logits, h = model.forward_with_hidden(x[:, s : s + prefill_step], cache)
        mx.eval(logits, h)
        hidden_parts.append(h)
    hidden = mx.concatenate(hidden_parts, axis=1)
    y = logits[:, -1].argmax(-1)
    next_ids = mx.concatenate([x[:, 1:], y[:, None]], axis=1)
    for s in range(0, x.shape[1], prefill_step):
        mlog, _ = model.mtp_forward(
            hidden[:, s : s + prefill_step], next_ids[:, s : s + prefill_step], mcache
        )
    d = mlog[:, -1].argmax(-1)
    mx.eval(y, d)

    out = [y.item()]
    pending = []
    rounds = accepted = fed = 0
    tic = time.perf_counter()
    while len(out) < max_tokens and out[-1] not in eos:
        m = len(pending)
        inputs = mx.array([pending + [out[-1], d.item()]])
        snap = snapshot(cache)
        logits, h = model.forward_with_hidden(inputs, cache)
        g = logits[0].argmax(-1)
        mx.eval(g, h)
        rounds += 1
        fed += inputs.shape[1]
        g = g.tolist()
        y = out[-1]
        if g[m] == d.item():
            accepted += 1
            b = g[m + 1]
            out += [d.item(), b]
            mlog, _ = model.mtp_forward(
                h[:, m : m + 2], mx.array([[d.item(), b]]), mcache
            )
            pending = []
        else:
            z = g[m]
            out.append(z)
            mlog, _ = model.mtp_forward(h[:, m : m + 1], mx.array([[z]]), mcache)
            restore(cache, snap, inputs.shape[1])
            pending = pending + [y]
        d = mlog[:, -1].argmax(-1)
    mx.eval(d)
    toc = time.perf_counter() - tic
    out = out[:max_tokens]
    if any(t in eos for t in out):
        out = out[: next(i for i, t in enumerate(out) if t in eos) + 1]
    return out, {
        "tps": (len(out) - 1) / toc,
        "acceptance": accepted / max(rounds, 1),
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
    args = p.parse_args()

    model, tok = load(args.model, tokenizer_config={"trust_remote_code": True})
    eos = set(tok.eos_token_ids)

    # Warm up both paths.
    warm = tok.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True)
    baseline(model, tok, warm, 16)
    mtp_generate(model, warm, 16, eos)

    for prompt in PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        base, base_tps = baseline(model, tok, ids, args.max_tokens)
        spec, stats = mtp_generate(model, ids, args.max_tokens, eos)
        same = next(
            (i for i, (a, b) in enumerate(zip(base, spec)) if a != b),
            min(len(base), len(spec)),
        )
        print(
            f"base {base_tps:6.1f} tok/s | mtp {stats['tps']:6.1f} tok/s "
            f"({stats['tps'] / base_tps:.2f}x)  accept {stats['acceptance']:.2f}  "
            f"tok/round {stats['tokens_per_round']:.2f}  fed/round "
            f"{stats['fed_per_round']:.2f}  identical {same}/{len(base)} | {prompt[:30]}"
        )


if __name__ == "__main__":
    main()
