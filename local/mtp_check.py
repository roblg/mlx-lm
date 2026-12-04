"""Is the MTP output's divergence from plain greedy a rollback bug or numerics?

1. Self-consistency: a single full forward over prompt + output; how often is
   its argmax the next output token? Same for both decoders => no state damage.
2. At the first divergence, the top-2 logit gap of the full forward.
"""
import sys
import mlx.core as mx
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mtp_generate import DECODERS, PROMPTS, baseline
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model, tok = load(sys.argv[1], tokenizer_config={"trust_remote_code": True})
eos = set(tok.eos_token_ids)

def full_argmax(ids, out):
    x = mx.array(ids + out)[None]
    logits = model(x, make_prompt_cache(model))[0, len(ids) - 1 : -1].astype(mx.float32)
    top2 = mx.topk(logits, 2, axis=-1)
    return logits.argmax(-1).tolist(), (top2.max(-1) - top2.min(-1)).tolist()

for prompt in PROMPTS:
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    base, _ = baseline(model, tok, ids, 256)
    decoder = DECODERS[sys.argv[3] if len(sys.argv) > 3 else "overlap"]
    spec, _ = decoder(model, ids, 256, eos, num_draft=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    ab, _ = full_argmax(ids, base)
    asp, _ = full_argmax(ids, spec)
    sb = sum(a == b for a, b in zip(ab, base)) / len(base)
    ss = sum(a == b for a, b in zip(asp, spec)) / len(spec)
    i = next(i for i, (a, b) in enumerate(zip(base, spec)) if a != b)
    _, gap = full_argmax(ids, base[:i + 1])
    print(f"self-consistency base {sb:.3f} mtp {ss:.3f} | first diff @{i}: "
          f"base {tok.decode([base[i]])!r} vs mtp {tok.decode([spec[i]])!r}, "
          f"top-2 gap {gap[i]:.3f}")
