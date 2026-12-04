"""Teacher-forced MTP agreement: how often the MTP head's top token at i
matches the main model's greedy token at i + 2."""

import argparse

import mlx.core as mx

from mlx_lm import generate, load
from mlx_lm.models.cache import make_prompt_cache

PROMPTS = [
    "Explain how a hash map handles collisions, with a short Python example.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List the planets of the solar system with one fact about each.",
]

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--max-tokens", type=int, default=256)
args = p.parse_args()

model, tok = load(args.model, tokenizer_config={"trust_remote_code": True})
assert "mtp" in model, "this checkpoint has no MTP head"

for prompt in PROMPTS:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True
    )
    text = generate(model, tok, ids, max_tokens=args.max_tokens)
    seq = ids + tok.encode(text, add_special_tokens=False)
    x = mx.array(seq)[None]
    logits, hidden = model.forward_with_hidden(x, make_prompt_cache(model))
    greedy = logits.argmax(-1)[0]
    mtp_logits, _ = model.mtp_forward(
        hidden[:, :-1], x[:, 1:], model.make_mtp_cache()
    )
    mtp = mtp_logits.argmax(-1)[0]  # mtp[i] predicts seq[i + 2]
    n = len(ids)
    gen = slice(n - 1, len(seq) - 2)
    # Main agreement checks the re-encoded text matches greedy decoding.
    main_ok = (greedy[n - 1 : -1] == x[0, n:]).astype(mx.float32).mean().item()
    acc = (mtp[gen] == x[0, n + 1 :]).astype(mx.float32).mean().item()
    print(f"{len(seq) - n:4d} gen tokens  main self-agreement {main_ok:.3f}  "
          f"MTP agreement {acc:.3f}  | {prompt[:40]}")
