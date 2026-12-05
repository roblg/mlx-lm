"""Greedy decoding with the Qwen4 MTP head as a drafter of num_draft tokens.

Each round feeds the main model [y, d1..dk]: y the last emitted token, d the
MTP drafts. The deltanet and PLE layers record their state after each token
(`cache.steps`), so a rejection rewinds them to the last accepted token and the
KV caches trim the rest: nothing is fed twice.

Compares against plain greedy decoding (mlx_lm.stream_generate) on the same
prompts and checks the tokens match.
"""

import argparse
import statistics
import time

import os
import sys

import mlx.core as mx

from mlx_lm import load, stream_generate
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, make_prompt_cache
from mlx_lm.models.qwen4_exp.layers import rewind_steps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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


class Clock:
    """Wall time split into waiting on the GPU (`wait`) and the rest (host)."""

    def __init__(self):
        self.wait = 0.0

    def sync(self, *arrays):
        t = time.perf_counter()
        mx.eval(*arrays)
        self.wait += time.perf_counter() - t

    def read(self, x):
        t = time.perf_counter()
        v = x.tolist()
        self.wait += time.perf_counter() - t
        return v


def _prefill(model, prompt, cache, mcache, prefill_step):
    """Prefill the main model in chunks, then the MTP over the same positions
    with the token after each one."""
    x = mx.array(prompt)[None]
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
    return y, mlog[:, -1], mstreams[:, -1:]


def _chain(model, d, streams, mcache, num_draft):
    """Drafts 2..num_draft: feed the MTP its own streams and last draft
    (speculative MTP entries, trimmed next round). `d` has shape [1, 1]."""
    ds = [d]
    for _ in range(num_draft - 1):
        mlog, streams = model.mtp_forward(streams, d, mcache)
        d = mlog[:, -1:].argmax(-1)
        ds.append(d)
    return mx.concatenate(ds, axis=1)[0]


def _stats(out, rounds, fed, accept_at, toc, clock):
    return {
        "tps": (len(out) - 1) / toc,
        "accept_at": [c / max(rounds, 1) for c in accept_at],
        "tokens_per_round": (len(out) - 1) / max(rounds, 1),
        "fed_per_round": fed / max(rounds, 1),
        "ms_per_round": 1e3 * toc / max(rounds, 1),
        "wait_ms_per_round": 1e3 * clock.wait / max(rounds, 1),
    }


def _finish(out, max_tokens, eos):
    out = out[:max_tokens]
    if any(t in eos for t in out):
        out = out[: next(i for i, t in enumerate(out) if t in eos) + 1]
    return out


def mtp_generate(model, prompt, max_tokens, eos, num_draft=1, prefill_step=2048):
    """Two syncs a round: verify, then (after the MTP catches up on the
    accepted positions) the next drafts."""
    cache = make_prompt_cache(model)
    mcache = model.make_mtp_cache()
    y, mlog, mstreams = _prefill(model, prompt, cache, mcache, prefill_step)
    ds = _chain(model, mlog.argmax(-1)[:, None], mstreams, mcache, num_draft)
    mx.eval(y, ds)
    out = [y.item()]
    rounds = fed = 0
    accept_at = [0] * num_draft
    clock = Clock()
    tic = time.perf_counter()
    while len(out) < max_tokens and out[-1] not in eos:
        clock.sync(ds)
        ds = ds.tolist()
        inputs = mx.array([[out[-1]] + ds])
        capture(cache)
        logits, h = model.forward_with_hidden(inputs, cache)
        g = logits[0].argmax(-1)
        clock.sync(g, h)
        rounds += 1
        fed += inputs.shape[1]
        g = g.tolist()
        a = 0
        while a < num_draft and g[a] == ds[a]:
            accept_at[a] += 1
            a += 1
        emitted = ds[:a] + [g[a]]
        out += emitted
        # Drop the speculative MTP entries, then add the real positions.
        for c in mcache:
            c.trim(num_draft - 1)
        mlog, mstreams = model.mtp_forward(h[:, : a + 1], mx.array([emitted]), mcache)
        rewind(cache, a + 1, inputs.shape[1])
        ds = _chain(model, mlog[:, -1:].argmax(-1), mstreams[:, -1:], mcache, num_draft)
    mx.eval(ds)
    toc = time.perf_counter() - tic
    out = _finish(out, max_tokens, eos)
    return out, _stats(out, rounds, fed, accept_at, toc, clock)


def mtp_generate_fused(model, prompt, max_tokens, eos, num_draft=1, prefill_step=2048):
    """One sync a round.

    The tokens a round emits are always the main model's own argmax g[:a+1]
    (accepted drafts equal it), so the MTP can run over every fed position
    with g as its next ids in the same graph as the verification. Positions
    after a are wrong and trimmed once a is known. The drafts stay on the GPU
    and go straight into the next round's input.
    """
    cache = make_prompt_cache(model)
    mcache = model.make_mtp_cache()
    y, mlog, mstreams = _prefill(model, prompt, cache, mcache, prefill_step)
    ds = _chain(model, mlog.argmax(-1)[:, None], mstreams, mcache, num_draft)
    mx.eval(y, ds)
    out = [y.item()]
    last = y
    rounds = fed = 0
    accept_at = [0] * num_draft
    clock = Clock()
    tic = time.perf_counter()
    while len(out) < max_tokens and out[-1] not in eos:
        inputs = mx.concatenate([last, ds])[None]
        capture(cache)
        logits, h = model.forward_with_hidden(inputs, cache)
        g = logits[0].argmax(-1)
        ok = mx.cumprod((g[:num_draft] == ds).astype(mx.int32))
        for c in mcache:
            c.trim(num_draft - 1)
        mlog, mstreams = model.mtp_forward(h, g[None], mcache)
        firsts = mlog[0].argmax(-1)
        clock.sync(g, ok, firsts, mstreams)
        rounds += 1
        fed += num_draft + 1
        ok = ok.tolist()
        a = sum(ok)
        for i in range(a):
            accept_at[i] += 1
        out += g[: a + 1].tolist()
        for c in mcache:
            c.trim(num_draft - a)
        rewind(cache, a + 1, num_draft + 1)
        last = g[a : a + 1]
        ds = _chain(model, firsts[a : a + 1][None], mstreams[:, a : a + 1], mcache, num_draft)
    toc = time.perf_counter() - tic
    out = _finish(out, max_tokens, eos)
    return out, _stats(out, rounds, fed, accept_at, toc, clock)


def mtp_generate_overlap(model, prompt, max_tokens, eos, num_draft=1, prefill_step=2048):
    """The fused round, but the host waits only for the verification.

    The MTP pass is queued right behind the verification, so it runs on the
    GPU while the host reads the acceptance and builds the next round's graph.
    The MTP graph itself is built while the verification runs.
    """
    cache = make_prompt_cache(model)
    mcache = model.make_mtp_cache()
    y, mlog, mstreams = _prefill(model, prompt, cache, mcache, prefill_step)
    ds = _chain(model, mlog.argmax(-1)[:, None], mstreams, mcache, num_draft)
    mx.eval(y, ds)
    out = [y.item()]
    last = y
    rounds = fed = 0
    accept_at = [0] * num_draft
    clock = Clock()
    tic = time.perf_counter()
    while len(out) < max_tokens and out[-1] not in eos:
        inputs = mx.concatenate([last, ds])[None]
        capture(cache)
        logits, h = model.forward_with_hidden(inputs, cache)
        g = logits[0].argmax(-1)
        ok = mx.cumprod((g[:num_draft] == ds).astype(mx.int32))
        mx.async_eval(g, ok)
        for c in mcache:
            c.trim(num_draft - 1)
        mlog, mstreams = model.mtp_forward(h, g[None], mcache)
        firsts = mlog[0].argmax(-1)
        mx.async_eval(firsts, mstreams)
        clock.sync(g, ok)
        rounds += 1
        fed += num_draft + 1
        a = sum(clock.read(ok))
        for i in range(a):
            accept_at[i] += 1
        out += g[: a + 1].tolist()
        for c in mcache:
            c.trim(num_draft - a)
        rewind(cache, a + 1, num_draft + 1)
        last = g[a : a + 1]
        ds = _chain(model, firsts[a : a + 1][None], mstreams[:, a : a + 1], mcache, num_draft)
    toc = time.perf_counter() - tic
    out = _finish(out, max_tokens, eos)
    return out, _stats(out, rounds, fed, accept_at, toc, clock)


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
    p.add_argument("--decoder", nargs="+", default=["two", "fused"],
                   choices=list(DECODERS))
    p.add_argument("--repeats", type=int, default=3,
                   help="interleaved runs per configuration; medians reported")
    p.add_argument("--fuse", action="store_true", help="apply local/fuse.py")
    args = p.parse_args()
    if args.fuse:
        import fuse

        fuse.apply()

    model, tok = load(args.model, tokenizer_config={"trust_remote_code": True})
    eos = set(tok.eos_token_ids)
    configs = [(d, k) for d in args.decoder for k in args.num_draft]

    # Warm up every path.
    warm = tok.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True)
    baseline(model, tok, warm, 16)
    for d, k in configs:
        DECODERS[d](model, warm, 16, eos, num_draft=k)

    med = statistics.median
    for prompt in PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        base_tps, runs, base = [], {c: [] for c in configs}, None
        for _ in range(args.repeats):
            base, tps = baseline(model, tok, ids, args.max_tokens)
            base_tps.append(tps)
            for d, k in configs:
                runs[d, k].append(DECODERS[d](model, ids, args.max_tokens, eos, num_draft=k))
        b = med(base_tps)
        print(f"{prompt[:40]}\n  base        {b:6.1f} tok/s  "
              f"(runs {' '.join(f'{t:.1f}' for t in base_tps)})")
        for (d, k), rs in runs.items():
            spec = rs[-1][0]
            st = {key: med(r[1][key] for r in rs) for key in
                  ("tps", "tokens_per_round", "ms_per_round", "wait_ms_per_round")}
            accept = "/".join(f"{x:.2f}" for x in rs[-1][1]["accept_at"])
            same = next(
                (i for i, (x, y) in enumerate(zip(base, spec)) if x != y),
                min(len(base), len(spec)),
            )
            host = st["ms_per_round"] - st["wait_ms_per_round"]
            print(
                f"  {d:7s} k={k}  {st['tps']:6.1f} tok/s ({st['tps'] / b:.2f}x)"
                f"  accept {accept}  tok/round {st['tokens_per_round']:.2f}"
                f"  ms/round {st['ms_per_round']:.1f} (host {host:.1f})"
                f"  identical {same}/{len(base)}"
            )


DECODERS = {
    "two": mtp_generate,
    "fused": mtp_generate_fused,
    "overlap": mtp_generate_overlap,
}

if __name__ == "__main__":
    main()
