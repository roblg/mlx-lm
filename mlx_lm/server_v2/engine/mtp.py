# Copyright © 2026 Apple Inc.

"""Speculative decoding with a model's own multi-token prediction (MTP) head.

A request that decodes alone runs in rounds. Each round feeds the main model the
last token and the head's drafts; the main model's distribution at each position
decides how many drafts to keep, and gives one more token after them. The drafts
are the head's argmax, so a draft ``d`` is kept with probability ``p(d)`` under
the request's sampling distribution, and a rejection samples from ``p`` without
``d``: the tokens follow the same distribution as plain sampling. At temperature
0 that is an exact match with the main model's argmax.

The recurrent layers record their state after each fed token, so a rejection
rewinds them to the last kept token, and the attention caches drop the rest.

The model gives the head through ``forward_with_hidden``, ``mtp_forward``,
``mtp_prefill`` and ``make_mtp_cache``.
"""

import dataclasses
import logging
from collections.abc import Iterator
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm import sample_utils
from mlx_lm.models import cache as cache_lib
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.engine import generations

__all__ = ["SoloDecoding", "is_eligible", "supports_mtp"]

_logger = logging.getLogger(__name__)

_METHODS = ("forward_with_hidden", "mtp_forward", "mtp_prefill", "make_mtp_cache")


def supports_mtp(model: nn.Module) -> bool:
    """Whether the model has an MTP head to draft with."""
    return all(hasattr(model, name) for name in _METHODS) and "mtp" in model


def is_eligible(
    params: settings.GenerationParams,
    logits_processors: list[sample_utils.LogitsProcessor],
) -> bool:
    """Whether the rounds sample a request's tokens exactly as the batch does.

    Not with logits processors (they change the logits per token, in order), log
    probabilities (one entry per token), or XTC (random per token).
    """
    return (
        not logits_processors
        and params.logprobs is None
        and not params.xtc_probability > 0
    )


def _walk(prompt_cache: list[Any]) -> Iterator[Any]:
    """The layer caches, with each CacheList opened."""
    for c in prompt_cache:
        if isinstance(c, cache_lib.CacheList):
            yield from _walk(c.caches)
        else:
            yield c


def _capture(prompt_cache: list[Any]) -> None:
    """Make the recurrent caches record their state after each new token."""
    for c in _walk(prompt_cache):
        if isinstance(c, cache_lib.ArraysCache):
            c.steps = {}


def _rewind(prompt_cache: list[Any], *, kept: int, fed: int) -> None:
    """Keep the first ``kept`` of the ``fed`` tokens of the last forward."""
    from mlx_lm.models.qwen4_exp.layers import rewind_steps

    for c in _walk(prompt_cache):
        if isinstance(c, cache_lib.ArraysCache):
            if getattr(c, "steps", None) is not None:
                rewind_steps(c, kept)
        elif fed > kept:
            c.trim(fed - kept)


def _trim(prompt_cache: list[Any], n: int) -> None:
    """Drop the last ``n`` tokens of a trimmable cache."""
    if n > 0:
        for c in prompt_cache:
            c.trim(n)


@dataclasses.dataclass(eq=False)
class _Round:
    """A round whose tokens the host has read but not yet committed."""

    num_fed: int
    num_kept: int
    tokens: mx.array
    firsts: mx.array
    streams: mx.array


class _Sampler:
    """The request's sampling distribution over a round's positions, with the
    acceptance of the drafts."""

    def __init__(self, params: settings.GenerationParams):
        self.temperature = params.temperature
        filters = []
        # The order of sample_utils.make_sampler.
        if 0 < params.top_p < 1.0:
            filters.append(lambda x: sample_utils.apply_top_p(x, params.top_p))
        if params.min_p != 0.0:
            filters.append(lambda x: sample_utils.apply_min_p(x, params.min_p))
        if params.top_k > 0:
            filters.append(lambda x: sample_utils.apply_top_k(x, params.top_k))
        self._filters = filters

    def __call__(self, logits: mx.array, drafts: mx.array | None) -> mx.array:
        """The round's tokens: the kept drafts, then the main model's next token.

        ``logits`` has one row per fed position. Position ``i`` gives token ``i``,
        which is draft ``i`` while all drafts up to it are kept. Rows after the
        first rejection are not used.
        """
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        num_drafts = 0 if drafts is None else drafts.shape[0]

        if self.temperature == 0:
            # The argmax is the token whether the draft matches or not.
            return mx.argmax(logprobs, axis=-1)

        for f in self._filters:
            logprobs = f(logprobs)
        scaled = logprobs.astype(mx.float32) * (1 / self.temperature)
        samples = mx.random.categorical(scaled)
        if num_drafts == 0:
            return samples

        rows = scaled[:num_drafts]
        log_norm = mx.logsumexp(rows, axis=-1)
        draft_logprob = mx.take_along_axis(rows, drafts[:, None], axis=-1)[:, 0]
        u = mx.random.uniform(shape=(num_drafts,))
        keep = mx.log(u) < draft_logprob - log_norm
        # A rejected draft: sample the rest of the distribution.
        residual = mx.put_along_axis(
            rows, drafts[:, None], mx.array(-float("inf"), rows.dtype), axis=-1
        )
        fallback = mx.concatenate([mx.random.categorical(residual), samples[-1:]])
        kept = mx.cumprod(keep.astype(mx.int32))
        kept = mx.concatenate([kept, mx.zeros(1, mx.int32)])
        drafts = mx.concatenate([drafts, mx.zeros(1, drafts.dtype)])
        return mx.where(kept > 0, drafts.astype(fallback.dtype), fallback)


class SoloDecoding:
    """One request decoding alone, with drafts from the model's MTP head.

    ``tokens`` are the request's tokens so far: the cache holds all but the last.
    A round is ``propose``, then the caller reads its tokens and ends it with
    ``commit``.
    """

    def __init__(
        self,
        model: nn.Module,
        generation: generations.Generation,
        *,
        num_drafts: int,
    ):
        self.generation = generation
        self._model = model
        self._num_drafts = num_drafts
        self._sample = _Sampler(generation.request.params)

        self.prompt_cache = generation.prompt_cache
        self.mtp_cache = generation.mtp_cache
        generation.prompt_cache = None
        generation.mtp_cache = None

        self.tokens = list(generation.request.tokens)
        self._last = mx.array(self.tokens[-1:])
        self._drafts: mx.array | None = None
        # Draft entries in the MTP cache past the main cache.
        self._speculative = 0
        self._round: _Round | None = None

        self.num_rounds = 0
        self.num_drafted = 0
        self.num_accepted = 0

    @property
    def in_round(self) -> bool:
        """Whether a round waits for its commit."""
        return self._round is not None

    def propose(self) -> list[int]:
        """Run a round; return its tokens (the kept drafts and one more)."""
        model = self._model
        drafts = self._drafts
        inputs = self._last if drafts is None else mx.concatenate([self._last, drafts])
        num_fed = inputs.shape[0]

        _capture(self.prompt_cache)
        logits, hidden = model.forward_with_hidden(inputs[None], self.prompt_cache)
        tokens = self._sample(logits[0], drafts)
        num_kept = mx.array(0)
        if drafts is not None:
            num_kept = mx.cumprod((tokens[:-1] == drafts).astype(mx.int32)).sum()
        mx.async_eval(tokens, num_kept)

        # Queued behind the verification: the head sees every fed position with
        # the main model's token after it; the positions after the last kept one
        # are wrong, and the commit drops them.
        _trim(self.mtp_cache, self._speculative)
        self._speculative = 0
        mtp_logits, streams = model.mtp_forward(hidden, tokens[None], self.mtp_cache)
        firsts = mx.argmax(mtp_logits[0], axis=-1)
        mx.async_eval(firsts, streams)

        num_kept = num_kept.item()
        self._round = _Round(num_fed, num_kept, tokens, firsts, streams)
        self.num_rounds += 1
        self.num_drafted += num_fed - 1
        self.num_accepted += num_kept
        return tokens[: num_kept + 1].tolist()

    def commit(self, num_used: int, *, more: bool) -> None:
        """End the round with its first ``num_used`` tokens, and draft the next
        round if ``more``. Fewer than all of them end the request."""
        rnd = self._round
        self._round = None
        emitted = rnd.tokens[:num_used]
        # Keep the fed last token and the drafts before the last used token.
        _rewind(self.prompt_cache, kept=num_used, fed=rnd.num_fed)
        _trim(self.mtp_cache, rnd.num_fed - num_used)
        self.tokens += emitted.tolist()
        self._last = emitted[-1:]
        self._drafts = None

        if more and num_used == rnd.num_kept + 1:
            i = num_used - 1
            self._drafts = self._chain(rnd.firsts[i : i + 1], rnd.streams[:, i : i + 1])

    def _chain(self, first: mx.array, streams: mx.array) -> mx.array:
        """Drafts 2 and on: the head reads its own streams and last draft. Their
        entries in the MTP cache are dropped by the next round."""
        drafts = [first]
        d = first
        for _ in range(self._num_drafts - 1):
            mtp_logits, streams = self._model.mtp_forward(
                streams, d[None], self.mtp_cache
            )
            d = mx.argmax(mtp_logits[0, -1:], axis=-1)
            drafts.append(d)
        self._speculative = self._num_drafts - 1
        drafts = mx.concatenate(drafts)
        mx.async_eval(drafts)
        return drafts

    def release(self) -> tuple[list[Any], list[Any]]:
        """Between rounds: the main cache and the MTP cache, which both hold
        ``tokens[:-1]``. The decoding is done after this."""
        assert self._round is None
        _trim(self.mtp_cache, self._speculative)
        self._speculative = 0
        self._drafts = None
        caches = self.prompt_cache, self.mtp_cache
        self.prompt_cache = self.mtp_cache = None
        return caches

    def log_stats(self, reason: str) -> None:
        """Log the acceptance of the request's drafts."""
        if not self.num_rounds:
            return
        rate = self.num_accepted / max(self.num_drafted, 1)
        _logger.info(
            "Request %d MTP (%s): %d tokens in %d rounds, %.2f per round, "
            "%.0f%% of drafts kept.",
            self.generation.handle,
            reason,
            self.generation.num_generated,
            self.num_rounds,
            self.generation.num_generated / self.num_rounds,
            100 * rate,
        )
