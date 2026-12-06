# Copyright © 2026 Apple Inc.

import asyncio
import collections
import functools
import math
import unittest
from unittest import mock

import mlx.core as mx

from mlx_lm.models import qwen4_exp
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.engine import core, mtp, protocol

from .. import helpers


@functools.cache
def tiny_qwen4() -> qwen4_exp.Model:
    """A random Qwen4 model with an MTP head, in float32: one forward of several
    tokens matches the same tokens one at a time."""
    mx.random.seed(0)
    tokenizer = helpers.load_tokenizer()
    args = qwen4_exp.ModelArgs(
        model_type="qwen4_exp",
        text_config=dict(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=len(tokenizer.vocab) + 1000,
            rms_norm_eps=1e-6,
            full_attention_interval=4,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            hc_count=4,
            hc_lowrank=16,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=4,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=101,
            ple_embed_dim=128,
            ple_layer_ids=[2],
            mtp_num_hidden_layers=1,
            eos_token_id=1,
            rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25},
        ),
    )
    model = qwen4_exp.Model(args)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


class OracleDrafts:
    """The model, with an MTP head that drafts ``sequence`` exactly, shifted by
    ``shift`` positions (0: every draft is right)."""

    def __init__(self, model, sequence, shift=0):
        self._model = model
        self.sequence = sequence
        self.shift = shift

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __contains__(self, name):
        return name in self._model

    def __call__(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    def mtp_forward(self, hidden, next_ids, cache=None):
        start = cache[0][0].offset
        logits, streams = self._model.mtp_forward(hidden, next_ids, cache)
        # Position p predicts token p + 2.
        n = logits.shape[1]
        targets = [
            self.sequence[min(start + j + 2 + self.shift, len(self.sequence) - 1)]
            for j in range(n)
        ]
        onehot = mx.zeros(logits.shape).at[0, mx.arange(n), mx.array(targets)].add(1e4)
        return onehot, streams


class TestMTPEngine(unittest.IsolatedAsyncioTestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = tiny_qwen4()
        cls.tokenizer = helpers.load_tokenizer()
        cls.prompt = cls.tokenizer.encode("Count the stars in the sky one by one:")
        cls.other = cls.tokenizer.encode("The rain in Spain falls mainly")

    async def engine(self, model=None, **config) -> core.Engine:
        engine = core.Engine(
            model or self.model,
            self.tokenizer,
            config=settings.EngineConfig(**config),
        )
        self.addAsyncCleanup(engine.close)
        await engine.start()
        return engine

    async def request(self, engine, tokens, **params):
        """The token ids, the logprobs and the end of one request."""
        params = settings.GenerationParams(**{"max_tokens": 24, **params})
        handle = engine.submit(protocol.Request(tuple(tokens), params=params))
        ids, logprobs, end = [], [], None
        async with asyncio.timeout(delay=120):
            async for update in engine.updates(handle):
                for event in update.events:
                    ids += event.token_ids
                    logprobs += event.logprobs
                end = update.end
        return ids, logprobs, end

    async def plain(self, tokens, **params):
        engine = await self.engine(mtp_drafts=0)
        ids, _, _ = await self.request(engine, tokens, **params)
        await engine.close()
        return ids

    def record_stats(self):
        """The SoloDecoding objects whose request ended, with the reason."""
        ended = []
        log_stats = mtp.SoloDecoding.log_stats

        def record(solo, reason):
            ended.append((solo, reason))
            return log_stats(solo, reason)

        self.enterContext(mock.patch.object(mtp.SoloDecoding, "log_stats", record))
        return ended

    async def test_supports_mtp(self):
        self.assertTrue(mtp.supports_mtp(self.model))
        model, _ = helpers.load_model()
        self.assertFalse(mtp.supports_mtp(model))

    async def test_greedy_matches_plain(self):
        ended = self.record_stats()
        expected = await self.plain(self.prompt)
        for drafts in (1, 3):
            engine = await self.engine(mtp_drafts=drafts)
            ids, _, end = await self.request(engine, self.prompt)
            self.assertEqual(ids, expected)
            self.assertEqual(end.reason, protocol.FinishReason.LENGTH)
            self.assertEqual(end.usage.completion_tokens, len(expected))
        self.assertEqual([reason for _, reason in ended], ["finished"] * 2)

    async def test_right_drafts_are_kept(self):
        ended = self.record_stats()
        expected = await self.plain(self.prompt)
        oracle = OracleDrafts(self.model, list(self.prompt) + expected)
        engine = await self.engine(oracle, mtp_drafts=3)
        ids, _, _ = await self.request(engine, self.prompt)
        self.assertEqual(ids, expected)
        (solo, _), = ended
        self.assertEqual(solo.num_accepted, solo.num_drafted)
        # The first round has no drafts; each later one gives 4 tokens.
        self.assertEqual(solo.num_rounds, 1 + math.ceil((len(expected) - 1) / 4))

    async def test_wrong_drafts_are_rejected(self):
        ended = self.record_stats()
        expected = await self.plain(self.prompt)
        oracle = OracleDrafts(self.model, list(self.prompt) + expected, shift=1)
        engine = await self.engine(oracle, mtp_drafts=2)
        ids, _, _ = await self.request(engine, self.prompt)
        self.assertEqual(ids, expected)
        (solo, _), = ended
        self.assertLess(solo.num_accepted, solo.num_drafted)

    async def test_limit_inside_a_round_then_cached_turn(self):
        # A round of 4 tokens passes the limit: the cache keeps only what was sent,
        # so the next turn reuses it and continues as plain decoding does.
        long = await self.plain(self.prompt, max_tokens=40)
        oracle = OracleDrafts(self.model, list(self.prompt) + long)
        engine = await self.engine(oracle, mtp_drafts=3)
        ids, _, end = await self.request(engine, self.prompt, max_tokens=7)
        self.assertEqual(ids, long[:7])
        self.assertEqual(end.reason, protocol.FinishReason.LENGTH)

        turn = list(self.prompt) + ids + list(self.other)
        expected = await self.plain(turn)
        ids, _, end = await self.request(engine, turn)
        self.assertEqual(ids, expected)
        self.assertGreater(end.usage.cached_tokens, len(self.prompt))

    async def test_cache_entry_holds_the_mtp_cache(self):
        engine = await self.engine(mtp_drafts=2)
        ids, _, _ = await self.request(engine, self.prompt)
        worker = engine._worker
        num_layers = len(self.model.layers)
        tokens = list(self.prompt) + ids[:-1]
        entry, rest = worker._cache_store.fetch_nearest_cache(None, tokens)
        self.assertEqual(rest, [])
        self.assertEqual(len(entry), num_layers + len(self.model.mtp.layers))
        main_offset = entry[self.model.model.first_attention][0].offset
        self.assertEqual(main_offset, len(tokens))
        self.assertEqual(entry[num_layers][0].offset, len(tokens))

    async def test_second_request_joins_the_batch(self):
        ended = self.record_stats()
        expected_a = await self.plain(self.prompt, max_tokens=300)
        expected_b = await self.plain(self.other)
        engine = await self.engine(mtp_drafts=2)
        task_a = asyncio.create_task(self.request(engine, self.prompt, max_tokens=300))
        # Let the first request decode alone for a while.
        while not ended and engine._worker._solo is None:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        ids_b, _, _ = await self.request(engine, self.other)
        ids_a, _, _ = await task_a
        self.assertEqual(ids_a, expected_a)
        self.assertEqual(ids_b, expected_b)
        self.assertIn("joined the batch", [reason for _, reason in ended])

    async def test_ineligible_requests_use_the_batch(self):
        ended = self.record_stats()
        engine = await self.engine(mtp_drafts=2)
        _, logprobs, _ = await self.request(engine, self.prompt, logprobs=2)
        self.assertEqual(len(logprobs), 24)
        await self.request(engine, self.prompt, repetition_penalty=1.1)
        await self.request(engine, self.prompt, temperature=1.0, xtc_probability=0.5)
        self.assertEqual(ended, [])

    async def test_cancel_between_rounds(self):
        engine = await self.engine(mtp_drafts=2)
        params = settings.GenerationParams(max_tokens=10_000)
        handle = engine.submit(protocol.Request(tuple(self.prompt), params=params))
        async with asyncio.timeout(delay=60):
            async for update in engine.updates(handle):
                if update.end is not None:
                    break
                engine.cancel(handle)
        self.assertEqual(update.end.reason, protocol.FinishReason.CANCELLED)
        self.assertIsNone(engine._worker._solo)


class TestSampler(unittest.TestCase):
    """The tokens of a round follow the request's distribution, whatever the
    drafts."""

    def check(self, params, drafts):
        mx.random.seed(1)
        logits = mx.array(
            [[2.0, 1.0, 0.5, 0.0, -1.0], [0.0, 1.5, 1.0, 2.0, -0.5], [1.0, 0.0, 0.0, 0.0, 3.0]]
        )
        sampler = mtp._Sampler(params)
        n = 6000
        counts = [collections.Counter() for _ in range(3)]
        for _ in range(n):
            tokens = sampler(logits, mx.array(drafts)).tolist()
            for i, t in enumerate(tokens):
                counts[i][t] += 1
                if i < len(drafts) and t != drafts[i]:
                    break

        # The first token: the filtered, tempered distribution.
        lp = logits[0] - mx.logsumexp(logits[0])
        if params.top_k:
            lp = mx.where(mx.argsort(mx.argsort(-lp)) < params.top_k, lp, -float("inf"))
        p = mx.softmax(lp / params.temperature).tolist()
        for t in range(5):
            self.assertAlmostEqual(counts[0][t] / n, p[t], delta=0.025)

        # The second token, after the first draft was kept.
        p2 = mx.softmax(logits[1] / params.temperature).tolist()
        if not params.top_k and counts[1].total() > 1000:
            m = counts[1].total()
            for t in range(5):
                self.assertAlmostEqual(counts[1][t] / m, p2[t], delta=0.04)

    def test_temperature(self):
        self.check(settings.GenerationParams(temperature=0.8), drafts=[0, 3])

    def test_unlikely_draft(self):
        self.check(settings.GenerationParams(temperature=1.0), drafts=[4, 1])

    def test_top_k(self):
        self.check(settings.GenerationParams(temperature=1.0, top_k=2), drafts=[2, 1])

    def test_greedy(self):
        sampler = mtp._Sampler(settings.GenerationParams())
        logits = mx.array([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0], [0.0, 0.0, 5.0]])
        self.assertEqual(sampler(logits, mx.array([1, 2])).tolist(), [1, 0, 2])
        self.assertEqual(sampler(logits[:1], None).tolist(), [1])


if __name__ == "__main__":
    unittest.main()
