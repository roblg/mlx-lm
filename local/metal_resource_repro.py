"""Minimal reproduction, no model: `[metal::malloc] Resource limit (499000)
exceeded` in long batched decoding with mlx-lm's batch caches.

Each step, every recurrent layer updates its state and calls
ArraysCache.advance(), which does `left_padding -= 1` on an mx.array, and every
attention layer's BatchKVCache.update_and_fetch() does `offset = offset + 1`.
The model builds its masks from the first layer's cache only (qwen3_next,
qwen3_5 and qwen4_exp do), and qwen4_exp its positions too, so the other
layers' counters are never read or evaluated. Each becomes an ever-longer lazy graph whose every
link keeps its scalar operand's Metal buffer alive, until Metal's buffer
limit is hit: after about 10,000 steps here (499,000 / 49 unread counters).
With the fix in ArraysCache.advance and BatchKVCache.update_and_fetch, every
counter is evaluated with its layer's state and the loop runs to the end.

    python local/metal_resource_repro.py [steps]
"""
import sys, time
import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, BatchKVCache

B, steps = 4, int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
recurrent = [ArraysCache(size=1, left_padding=[3, 0, 5, 1]) for _ in range(30)]
attention = [BatchKVCache(left_padding=[3, 0, 5, 1]) for _ in range(20)]
print("Metal resource limit:", mx.device_info()["resource_limit"], flush=True)
t0 = time.time()
for step in range(1, steps + 1):
    x = mx.ones((B, 8))
    for c in recurrent:  # like a gated-deltanet layer
        state = c[0] if c[0] is not None else mx.zeros((B, 8))
        c[0] = state * 0.5 + x
        c.advance(1)
        x = c[0]
    for c in attention:  # like an attention layer whose RoPE offset comes from layer 0
        k, v = c.update_and_fetch(x[:, None, None, :], x[:, None, None, :])
        x = x + k[:, 0, -1, :] * v[:, 0, -1, :]
    mask = recurrent[0].make_mask(1)
    positions = attention[0].offset
    mx.eval(x, mask, positions)
    if step % 5000 == 0:
        print(f"step {step}: {time.time() - t0:.1f}s", flush=True)
print(f"done: {steps} steps without error")
