"""Fuse qwen4_exp's small elementwise ops with mx.compile (runtime patch).

`apply()` replaces the __call__ of the modules whose elementwise tails make up
most of a decode step's kernel launches. Every replacement computes the same
thing; compiles are per input shape (decoding sees a handful).
"""

from functools import partial

import math

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers import moe
from mlx_lm.models.qwen4_exp import layers as L

# Slice and Split cannot infer shapes, so compile per input shape.
SHAPELESS = False


@partial(mx.compile, shapeless=SHAPELESS)
def _inject(hyper, x, inj):
    """`inj` is the raw inject logits from the fused GatedResidual."""
    inject = 2 * mx.sigmoid(inj / inj.shape[-1])
    return hyper + mx.flatten(x[..., None, :] * inject[..., None], -2, -1)


def _group_norm(x, weight, eps, group):
    x = mx.fast.rms_norm(mx.unflatten(x, -1, (-1, group)), None, eps=eps)
    return mx.flatten(x, -2, -1) * weight


def rms_norm_call(self, x):
    if self.group_size is None:
        return mx.fast.rms_norm(x, self.weight, eps=self.eps)
    return _group_norm_c(x, self.weight, self.eps, self.group_size)


_group_norm_c = mx.compile(_group_norm, shapeless=SHAPELESS)


@partial(mx.compile, shapeless=SHAPELESS)
def _gated_norm_sigmoid(x, gate, weight, eps):
    out = mx.fast.rms_norm(x, weight, eps=eps)
    return (out * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)


@partial(mx.compile, shapeless=SHAPELESS)
def _gated_norm_silu(x, gate, weight, eps):
    out = mx.fast.rms_norm(x, weight, eps=eps)
    return (out * nn.silu(gate.astype(mx.float32))).astype(x.dtype)


def rms_norm_gated_call(self, x, gate):
    f = _gated_norm_sigmoid if self.activation == "sigmoid" else _gated_norm_silu
    return f(x, gate, self.weight, self.eps)


def _gated_residual(self, hyper):
    normed = _group_norm(hyper, self.hc_norm.weight, self.hc_norm.eps, self.d)
    down = self.input_mix_weight_down(normed)
    if self.use_combine:
        down, inj = mx.split(down, [self.lowrank], axis=-1)
    w = nn.silu(down / self.hc)
    prod = mx.sigmoid(self.input_mix_weight_up(w)) * normed * (1 / self.hc)
    mixed = mx.unflatten(prod, -1, (self.hc, self.d)).sum(axis=-2)
    if not self.use_combine:
        return mixed
    # _inject applies 2 * sigmoid(inj / hc), fused with the add.
    return mixed, inj


def gated_residual_call(self, hyper):
    if not hasattr(self, "_fused"):
        self._fused = mx.compile(partial(_gated_residual, self), shapeless=SHAPELESS)
    return self._fused(hyper)


def _moe_route(self, x):
    logits = self.gate(x.astype(mx.float32))
    idx = mx.split(mx.argpartition(-logits, self.top_k - 1, axis=-1), [self.top_k], axis=-1)[0]
    picked = mx.where(idx[..., None] == self._experts, logits[..., None, :], 0.0)
    w = mx.softmax(picked.sum(axis=-1), axis=-1)
    return idx, w


def _moe_combine(self, y, w, x):
    out = (y * w[..., None]).sum(axis=-2).astype(x.dtype)
    return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


def moe_call(self, x):
    if not hasattr(self, "_route"):
        self._experts = mx.arange(self.gate.weight.shape[0])
        mx.eval(self._experts)
        self._route = mx.compile(partial(_moe_route, self), shapeless=SHAPELESS)
        self._combine = mx.compile(partial(_moe_combine, self), shapeless=SHAPELESS)
    idx, w = self._route(x)
    return self._combine(self.switch_mlp(x, mx.stop_gradient(idx)), w, x)


_lhs = {}


def _lhs_indices(shape):
    """gather_qmm's default lhs_indices (an arange over x's batch), made once
    per shape instead of once per call."""
    if shape not in _lhs:
        n = 1
        for d in shape:
            n *= d
        _lhs[shape] = mx.arange(n, dtype=mx.uint32).reshape(shape)
        mx.eval(_lhs[shape])
    return _lhs[shape]


_switch_call = moe.QuantizedSwitchLinear.__call__


def switch_linear_call(self, x, indices, sorted_indices=False):
    if sorted_indices or "bias" in self:
        return _switch_call(self, x, indices, sorted_indices)
    return mx.gather_qmm(
        x,
        self["weight"],
        self["scales"],
        self.get("biases"),
        lhs_indices=_lhs_indices(x.shape[:-2]),
        rhs_indices=indices,
        transpose=True,
        group_size=self.group_size,
        bits=self.bits,
        mode=self.mode,
        global_scale=self.global_scale,
    )


def _ngram_rows(self, history):
    """Global row ids in the merged table: the hash per head plus its offset."""
    tokens = self._ngram_tokens(history.astype(mx.int64))
    mixed = tokens[0] * self._mults[0]
    rows = []
    for s in range(1, self.ngram_size):
        mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
        lo = (s - 1) * self.heads_per_ngram
        rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
    return mx.concatenate(rows, axis=-1) + self._offsets


def _merge_tables(self):
    """One quantized table for all heads: one gather instead of one per head.
    A one-time copy of the tables (16.6 GB for Qwen4-35B-A3B)."""
    t = self.ngram_embedding
    merged = nn.QuantizedEmbedding(
        1, t[0].weight.shape[-1] * 32 // t[0].bits, group_size=t[0].group_size, bits=t[0].bits
    )
    for name in ("weight", "scales", "biases"):
        setattr(merged, name, mx.concatenate([getattr(m, name) for m in t]))
        mx.eval(getattr(merged, name))
        for m in t:
            setattr(m, name, mx.array(0))
    self._merged = merged
    self.ngram_embedding = []
    self._rows = mx.compile(partial(_ngram_rows, self), shapeless=SHAPELESS)


def ngram_call(self, ids, cache=None):
    if not hasattr(self, "_merged"):
        _merge_tables(self)
    n, eos = self.ngram_size, self.eos_token_id
    if cache is not None and cache[3] is not None:
        prev = cache[3] ^ eos
    else:
        prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
    history = mx.concatenate([prev, ids], axis=1)
    if cache is not None:
        cache[3] = L._keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
        if getattr(cache, "steps", None) is not None:
            L._record(cache, 3, "window", history ^ eos, n - 1)
    return mx.flatten(self._merged(self._rows(history)), -2, -1)


def _ple_gate(self, key, value, hidden):
    key = _group_norm(key, self.norm_key.weight, self.norm_key.eps, self.d)
    query = _group_norm(hidden, self.norm_query.weight, self.norm_query.eps, self.d)
    key = mx.unflatten(key, -1, (self.hc, self.d))
    query = mx.unflatten(query, -1, (self.hc, self.d))
    gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    return mx.flatten(mx.sigmoid(gate) * value[..., None, :], -2, -1)


_ple_call = L.PLELayer.__call__


def ple_call(self, hidden, ids, cache=None, *, mask=None):
    if mask is not None:
        return _ple_call(self, hidden, ids, cache, mask=mask)
    if not hasattr(self, "_gate"):
        self._gate = mx.compile(partial(_ple_gate, self), shapeless=SHAPELESS)
    emb = self.ple_embedding(ids, cache)
    gated = self._gate(self.key_proj(emb), self.value_proj(emb), hidden)
    return gated + self._short_conv(self.norm_conv(gated), cache)


def apply(parts=("norm", "gated_norm", "residual", "moe", "switch", "ple")):
    if "norm" in parts:
        L.RMSNorm.__call__ = rms_norm_call
    if "gated_norm" in parts:
        L.RMSNormGated.__call__ = rms_norm_gated_call
    if "residual" in parts:
        # The two change the inject contract together.
        L.GatedResidual.__call__ = gated_residual_call
        L._inject = _inject
    if "moe" in parts:
        L.SparseMoeBlock.__call__ = moe_call
    if "switch" in parts:
        moe.QuantizedSwitchLinear.__call__ = switch_linear_call
    if "ple" in parts:
        L.NGramEmbedding.__call__ = ngram_call
        L.PLELayer.__call__ = ple_call
