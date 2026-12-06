# Copyright © 2026 Apple Inc.

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.common import splice
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import checkpoint
from mlx_lm.models.qwen4_exp.config import ModelArgs, TextArgs, VisionArgs
from mlx_lm.models.qwen4_exp.layers import (
    DecoderLayer,
    GatedResidual,
    RMSNorm,
    image_positions,
)
from mlx_lm.models.qwen4_exp.vision import VisionModel

__all__ = [
    "Model",
    "Qwen4ExpModel",
]


def _image_deltas(
    ids: np.ndarray, grids: list[tuple[int, int]], token_id: int
) -> np.ndarray:
    """The position minus the index of each token, as get_rope_index in HF."""
    deltas = np.zeros((ids.size, 3), dtype=np.int32)
    is_image = ids == token_id
    starts = np.flatnonzero(is_image & ~np.concatenate([[False], is_image[:-1]]))
    if len(starts) != len(grids):
        raise ValueError(f"The prompt has {len(starts)} images, not {len(grids)}.")
    shift = end = 0
    for start, (gh, gw) in zip(starts, grids):
        deltas[end:start] = shift
        rows, cols = np.divmod(np.arange(gh * gw), gw)
        pos = start + shift
        end = start + gh * gw
        deltas[start:end] = (
            pos
            + np.stack([0 * rows, rows, cols], axis=-1)
            - np.arange(start, end)[:, None]
        )
        shift = pos + max(gh, gw) - end
    deltas[end:] = shift
    return deltas


@dataclass
class _ImagePrompt:
    """The deltas from `embed_inputs`, taken by the next prefill calls."""

    deltas: mx.array
    start: int = 0
    carry: Any = 0


def _submit(x: mx.array) -> bool:
    """Start evaluating `x` without waiting for it. A decode step is a few
    thousand small kernels, and building and encoding them is a large share of
    the step's time: submitting layer by layer overlaps that with the GPU. False
    inside a function transformation (compile, grad, vmap), where MLX refuses
    it."""
    try:
        mx.async_eval(x)
    except ValueError:
        return False
    return True


class Qwen4ExpModel(nn.Module):
    def __init__(self, args: TextArgs, vision: VisionArgs | None = None):
        super().__init__()
        self.hc = args.hc_count
        self.block = args.indexer_compress_ratio
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        # No final norm: the mixer normalizes the streams before it merges them.
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.first_attention = args.layer_types.index("full_attention")
        self.first_linear = args.layer_types.index("linear_attention")
        if vision is not None:
            self.vision_tower = VisionModel(vision)

    def __call__(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        deltas: mx.array | None = None,
        return_hidden: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)

        # Each kind of layer shares the mask of its first layer.
        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        # The deltanet and PLE must skip the padding.
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        positions = image_positions(
            deltas,
            self.position_state(cache),
            attn_cache[0].offset if attn_cache is not None else 0,
            length=h.shape[1],
            block=self.block,
        )

        h = mx.tile(h, (1, 1, self.hc))
        # With a cache (inference), each layer goes to the GPU as soon as it is
        # built, so the GPU runs it while Python builds the next one.
        submit = cache[0] is not None
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(
                h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids, positions=positions
            )
            if submit:
                submit = _submit(h)
        if return_hidden:
            return self.hyper_connection_mixer(h), h
        return self.hyper_connection_mixer(h)

    def position_state(self, cache: list[Any] | None) -> ArraysCache | None:
        if cache is None or cache[self.first_attention] is None:
            return None
        if "vision_tower" not in self:
            return None
        return cache[self.first_attention][2]


class MTP(nn.Module):
    """The multi-token prediction head.

    At position i it takes the main model's hyper-connection streams at i and
    the embedding of token i + 1, and predicts token i + 2. The fusion follows
    SGLang's Qwen4-Exp MTP: `fc_hidden` maps each stream and the mapped
    embedding is added to all of them. It shares the embedding and the LM head
    with the main model.
    """

    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        self.d = args.hidden_size
        layer_args = replace(
            args,
            num_hidden_layers=args.mtp_num_hidden_layers,
            layer_types=["full_attention"] * args.mtp_num_hidden_layers,
            ple_layer_ids=[],
        )
        self.pre_fc_norm_embedding = RMSNorm(self.d, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(self.hc * self.d, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
        self.layers = [
            DecoderLayer(layer_args, layer_idx=i)
            for i in range(args.mtp_num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)

    def __call__(
        self,
        hidden: mx.array,
        embeddings: mx.array,
        ids: mx.array,
        cache: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """The mixed output [B, S, D] and the streams [B, S, hc * D]."""
        if cache is None:
            cache = [None] * len(self.layers)
        e = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
        h = self.pre_fc_norm_hidden(hidden)
        h = self.fc_hidden(h.reshape(*h.shape[:-1], self.hc, self.d))
        h = (h + e[..., None, :]).reshape(hidden.shape)
        mask = create_attention_mask(
            e, cache=cache[0][0] if cache[0] is not None else None
        )
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=None, cache=c, ids=ids)
        return self.hyper_connection_mixer(h), h


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args.text, args.vision)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )
        if args.text.mtp_num_hidden_layers > 0:
            self.mtp = MTP(args.text)
        self._image_prompt = None

    def logits(self, h: mx.array) -> mx.array:
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(h)
        return self.lm_head(h)

    def forward_with_hidden(
        self, inputs: mx.array, cache: list[Any] | None = None
    ) -> tuple[mx.array, mx.array]:
        """Text-only forward: the logits and the hyper-connection streams."""
        out, hidden = self.model(inputs, cache, return_hidden=True)
        return self.logits(out), hidden

    def mtp_forward(
        self,
        hidden: mx.array,
        next_ids: mx.array,
        cache: list[Any] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Logits for the token after `next_ids`, and the MTP streams."""
        out, streams = self.mtp(
            hidden, self.model.embed_tokens(next_ids), next_ids, cache
        )
        return self.logits(out), streams

    def mtp_prefill(
        self,
        inputs: mx.array,
        next_ids: mx.array,
        cache: list[Any],
        mtp_cache: list[Any],
    ) -> None:
        """Run the main model and the MTP head over the same prompt positions, with
        no LM head: `next_ids` holds the token after each input. Only the caches
        change; evaluate their state."""
        _, hidden = self.model(inputs, cache, return_hidden=True)
        self.mtp(hidden, self.model.embed_tokens(next_ids), next_ids, mtp_cache)

    def make_mtp_cache(self) -> list[Any]:
        return [CacheList(KVCache(), KVCache()) for _ in self.mtp.layers]

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        deltas = None
        if input_embeddings is not None and self._image_prompt is not None:
            deltas = self._take_deltas(input_embeddings.shape[1], cache)
        out = self.model(inputs, cache, input_embeddings, deltas)
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def _take_deltas(self, n: int, cache: list[Any] | None) -> mx.array:
        prompt = self._image_prompt
        if prompt.start == 0:
            # Continue from the positions in the cache.
            state = self.model.position_state(cache)
            if state is not None and state[0] is not None:
                prompt.carry = state[0][:, -1].max(axis=-1)[:, None, None]
        deltas = prompt.deltas[None, prompt.start : prompt.start + n] + prompt.carry
        prompt.start += n
        if prompt.start >= prompt.deltas.shape[0]:
            self._image_prompt = None
        return deltas

    def embed_inputs(
        self,
        inputs: mx.array,
        *,
        pixel_values: mx.array | list[mx.array] | None = None,
    ) -> mx.array:
        """Embeds the image rows; the next prefill calls take their positions."""
        self._image_prompt = None
        h = self.model.embed_tokens(inputs)
        if pixel_values is None:
            return h
        if isinstance(pixel_values, mx.array) and pixel_values.ndim == 3:
            pixel_values = [pixel_values]
        tower = self.model.vision_tower
        rows = mx.concatenate([tower(p) for p in pixel_values])
        h = splice(h, inputs, rows=rows, token_id=self.args.image_token_id)
        unit = tower.patch_size * tower.merge
        grids = [(p.shape[1] // unit, p.shape[2] // unit) for p in pixel_values]
        ids = np.array(inputs).reshape(-1)
        deltas = _image_deltas(ids, grids, self.args.image_token_id)
        self._image_prompt = _ImagePrompt(mx.array(deltas))
        return h

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool]:
        def predicate(path: str, _: nn.Module) -> bool:
            # The MoE router and the vision tower are not quantized.
            return not path.endswith("mlp.gate") and "vision_tower" not in path

        return predicate

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        caches = []
        for i, layer in enumerate(self.layers):
            if layer.layer_type == "full_attention":
                c = [KVCache(), KVCache()]
                if i == self.model.first_attention and "vision_tower" in self.model:
                    c.append(ArraysCache(1))
                caches.append(CacheList(*c))
            else:
                # The deltanet conv and recurrent state; a PLE layer adds its
                # conv state and n-gram context.
                caches.append(ArraysCache(2 if layer.ple is None else 4))
        return caches
