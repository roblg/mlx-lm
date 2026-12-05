"""Count the primitives (about one GPU kernel each) one decode step builds,
attributed to the module call that created them.

Each module call's new primitives are those reachable from its outputs but not
from its inputs (MLX's dot export). View-like primitives launch no kernel and
are counted apart. Nested modules are counted in each enclosing one too, so
read the table as a tree.

Primitives are counted per declaration in the export, not per id: every call
of a compiled function reuses its graph's primitives, ids included, so
counting unique ids counts a compiled helper once however often it runs.
"""

import argparse
import collections
import os
import re
import tempfile

import sys

import mlx.core as mx
import mlx.nn as nn

from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import layers as L
from mlx_lm.models.qwen4_exp import model as M

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VIEWS = {"Reshape", "Slice", "Split", "ExpandDims", "Squeeze", "Transpose", "AsStrided",
         "Broadcast", "StopGradient", "Unflatten", "Flatten", "BroadcastAxes"}
_tmp = tempfile.mkdtemp()
# The graph must stay unevaluated to be exported: no layer-by-layer submission.
M._submit = lambda x: False


def _arrays(x):
    if isinstance(x, mx.array):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _arrays(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _arrays(y)


def prims(arrays):
    """The primitives in the graph of `arrays`, by name, one per call."""
    arrays = [a for a in arrays if isinstance(a, mx.array)]
    if not arrays:
        return collections.Counter()
    path = os.path.join(_tmp, "g.dot")
    mx.export_to_dot(path, *arrays)
    return collections.Counter(re.findall(r'\{ \d+ \[label ="([^"]+)"', open(path).read()))


calls = collections.defaultdict(list)   # name -> [Counter per call]


def wrap(cls, name=None):
    name = name or cls.__name__
    orig = cls.__call__

    def call(self, *args, **kwargs):
        before = prims(list(_arrays(args)) + list(_arrays(kwargs)))
        out = orig(self, *args, **kwargs)
        after = prims(list(_arrays(out)))
        calls[name].append(after - before)
        return out

    cls.__call__ = call


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", type=int, default=1)
    p.add_argument("--top", type=int, default=12)
    args = p.parse_args()

    model, tok = load(args.model, tokenizer_config={"trust_remote_code": True})
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array(tok.encode("Hello there, how are you today?"))[None], cache))

    for cls in (L.DecoderLayer, L.GatedResidual, L.GatedDeltaNet, L.Attention,
                L.QSAIndexer, L.SparseMoeBlock, L.PLELayer, L.NGramEmbedding,
                L.RMSNorm, L.RMSNormGated, L.MRoPE, nn.Linear, nn.QuantizedLinear):
        wrap(cls)
    out = model(mx.array([[1000] * args.tokens]), cache)
    total = prims([out])

    def kernels(c):
        return sum(n for op, n in c.items() if op not in VIEWS)

    print(f"whole step: {kernels(total)} kernels ({sum(total.values())} primitives)")
    print(f"{'module':16s} {'calls':>5s} {'kernels/call':>12s} {'total':>6s}")
    for name, cs in sorted(calls.items(), key=lambda kv: -sum(map(kernels, kv[1]))):
        tot = sum(map(kernels, cs))
        print(f"{name:16s} {len(cs):5d} {tot / len(cs):12.1f} {tot:6d}")
    for name in ("GatedResidual", "GatedDeltaNet", "Attention", "QSAIndexer",
                 "SparseMoeBlock", "PLELayer", "DecoderLayer"):
        if calls.get(name):
            c = calls[name][-1]
            ops = ", ".join(f"{op} {n}" for op, n in c.most_common() if op not in VIEWS)
            print(f"\n{name} (one call): {ops}")
    ops = ", ".join(f"{op} {n}" for op, n in total.most_common(25) if op not in VIEWS)
    print(f"\nwhole step by op: {ops}")


if __name__ == "__main__":
    main()
