"""Score an existing reference's answers with a model too large to load, one
layer at a time.

Scoring needs no generation: the answers are fixed, so each sample is one
teacher-forced forward pass. This runs every sample through layer 0, frees it,
then layer 1, and so on, so only one layer's weights are in memory at a time.
The bf16 Qwen4-35B-A3B is 106 GB; its largest layer (the one holding the
n-gram tables) is 43 GB, the others 1.7-3.4 GB.

Computation is fp32, as with QEVAL_DTYPE=float32: every floating-point
parameter is cast, except the n-gram tables, whose looked-up rows are cast
instead (the same values; the whole table in fp32 would be 82 GB). The chunks
match `response_logits`: the prompt (all but its last token) in chunks of
2048, then the last prompt token and the answer in one pass.

    python local/quality/stream_ref.py --model ~/models/qwen4/src-bf16 \\
        --answers ~/models/qwen4/eval/ref-e8n8o16-fp32 --out ~/models/qwen4/eval/ref-bf16-fp32

The output has the same format as make_ref.py's, with the answers copied, so
kl.py scores against it unchanged. --check compares against `response_logits`
on a model that fits in memory instead.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen4_exp import layers as qwen4_layers
from mlx_lm.utils import load_model

from common import log, response_logits

CHUNK = 2048


def to_fp32(module):
    """Cast floating-point parameters to fp32, except unquantized n-gram tables
    (a quantized table's weight isn't floating point; its scales are cast)."""
    params = [
        (k, v.astype(mx.float32))
        for k, v in tree_flatten(module.parameters())
        if mx.issubdtype(v.dtype, mx.floating)
        and v.dtype != mx.float32
        and not ("ngram_embedding" in k and k.endswith(".weight"))
    ]
    if params:
        module.update(tree_unflatten(params))


def chunks(sample):
    """Token chunks in `response_logits`' order; the last one holds the answer."""
    head = sample["prompt_ids"][:-1]
    out = [head[i : i + CHUNK] for i in range(0, len(head), CHUNK)]
    return out + [sample["prompt_ids"][-1:] + sample["response_ids"][:-1]]


def free(owner, name, index=None):
    """Drop a module's weights from memory."""
    if index is None:
        setattr(owner, name, nn.Module())
    else:
        getattr(owner, name)[index] = nn.Module()
    gc.collect()
    mx.clear_cache()


def stream_logits(model, samples):
    """Yield each sample's answer log-probabilities, [len(response), vocab]."""
    inner = model.model
    # Rows looked up in a bf16 n-gram table become fp32 at once.
    ngram_call = qwen4_layers.NGramEmbedding.__call__
    qwen4_layers.NGramEmbedding.__call__ = lambda self, *a, **k: ngram_call(
        self, *a, **k
    ).astype(mx.float32)

    t0 = time.time()
    toks = [chunks(s) for s in samples]
    to_fp32(inner.embed_tokens)
    hidden = []
    for parts in toks:
        hs = [mx.tile(inner.embed_tokens(mx.array(p)[None]), (1, 1, inner.hc)) for p in parts]
        mx.eval(hs)
        hidden.append(hs)
    free(inner, "embed_tokens")
    caches = [model.make_cache() for _ in samples]
    n_tokens = sum(len(p) for parts in toks for p in parts)
    log(f"embedded {len(samples)} samples, {n_tokens} tokens, {time.time() - t0:.0f}s")

    for i in range(len(inner.layers)):
        t = time.time()
        layer = inner.layers[i]
        to_fp32(layer)
        mx.eval(layer.parameters())
        loaded = time.time() - t
        for s, parts in enumerate(toks):
            offset = 0
            for c, p in enumerate(parts):
                h = hidden[s][c]
                probe = KVCache()
                probe.offset = offset
                mask = create_attention_mask(h, cache=probe)
                h = layer(h, mask=mask, conv_mask=None, cache=caches[s][i],
                          ids=mx.array(p)[None], positions=None)
                mx.eval(h, caches[s][i].state)
                hidden[s][c] = h
                offset += len(p)
            caches[s][i] = None
        peak = mx.get_peak_memory() / 2**30
        free(inner, "layers", i)
        mx.reset_peak_memory()
        log(f"layer {i:2d}: load {loaded:5.1f}s, total {time.time() - t:5.1f}s, "
            f"peak {peak:5.1f} GB, {time.time() - t0:.0f}s")

    to_fp32(inner.hyper_connection_mixer)
    to_fp32(model.lm_head)
    for s in range(len(samples)):
        last = hidden[s][-1]
        hidden[s] = None
        yield model.lm_head(inner.hyper_connection_mixer(last))[0]
    qwen4_layers.NGramEmbedding.__call__ = ngram_call


def topk(logits, k):
    lp = logits.astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    top = mx.argsort(-lp, axis=-1)[:, :k]
    vals = mx.take_along_axis(lp, top, axis=-1)
    mx.eval(top, vals)
    return np.array(top, dtype=np.int32), np.array(vals, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--answers", required=True, help="a make_ref.py output directory")
    p.add_argument("--out")
    p.add_argument("--top-k", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="only the first N samples")
    p.add_argument("--check", action="store_true",
                   help="also run response_logits on the whole model and compare")
    args = p.parse_args()

    answers = Path(args.answers)
    samples = [json.loads(l) for l in open(answers / "samples.jsonl")]
    if args.limit:
        samples = samples[: args.limit]
    t0 = time.time()

    if args.check:
        model, _ = load_model(Path(args.model).expanduser())
        model.set_dtype(mx.float32)
        expect = [topk(response_logits(model, s["prompt_ids"], s["response_ids"]), args.top_k)
                  for s in samples]
        del model
        gc.collect()
        mx.clear_cache()

    model, _ = load_model(Path(args.model).expanduser(), lazy=True)
    idx, logp = [], []
    for n, logits in enumerate(stream_logits(model, samples)):
        i, v = topk(logits, args.top_k)
        idx.append(i)
        logp.append(v)
        if args.check:
            ei, ev = expect[n]
            print(f"sample {n}: top-{args.top_k} indices identical {np.array_equal(i, ei)}, "
                  f"max |logp diff| {np.abs(v - ev).max():.2e}")
    print(f"{len(samples)} samples, {sum(len(x) for x in idx)} positions, "
          f"{time.time() - t0:.0f}s")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "topk.npz", idx=np.concatenate(idx), logp=np.concatenate(logp))
        with open(out / "samples.jsonl", "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
        meta = {"model": str(Path(args.model).expanduser().resolve()),
                "answers": str(answers.resolve()), "method": "stream_ref.py, fp32",
                "top_k": args.top_k, "samples": len(samples)}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
