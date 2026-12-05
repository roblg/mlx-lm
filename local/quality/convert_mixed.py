"""Convert Qwen4 with separate bit widths for its three kinds of weight.

  experts  the routed experts (switch_mlp): most of the bytes, but a token reads
           only 8 of 256 of them
  ngram    the PLE n-gram tables: a third of the bytes, a few rows read per token
  other    everything else that is quantized (attention, deltanet, shared
           expert, embeddings, LM head, MTP head): small, read in full every token

A width of 16 leaves that kind unquantized (bf16). The MoE router and the
vision tower always stay unquantized, as in the model's own
quant_predicate.

    python local/quality/convert_mixed.py --hf-path ~/models/qwen4/src-bf16 \
        --mlx-path ~/models/qwen4/Qwen4-35B-A3B-e6-n6-o8 --experts 6 --ngram 6 --other 8
"""

import argparse
from collections import Counter

from mlx_lm.convert import convert


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-path", required=True)
    p.add_argument("--mlx-path", required=True)
    p.add_argument("--experts", type=int, default=6)
    p.add_argument("--ngram", type=int, default=6)
    p.add_argument("--other", type=int, default=8)
    p.add_argument("--group-size", type=int, default=64)
    args = p.parse_args()

    counts = Counter()

    def predicate(path, module):
        if path.endswith("mlp.gate") or "vision_tower" in path:
            return False
        if "switch_mlp" in path:
            kind = "experts"
        elif "ngram_embedding" in path:
            kind = "ngram"
        else:
            kind = "other"
        counts[kind] += 1
        if getattr(args, kind) >= 16:
            return False  # leave unquantized (bf16)
        return {"group_size": args.group_size, "bits": getattr(args, kind), "mode": "affine"}

    convert(args.hf_path, args.mlx_path, quantize=True, q_group_size=args.group_size,
            q_bits=args.experts, quant_predicate=predicate, trust_remote_code=True)
    print("quantized modules:", dict(counts))


if __name__ == "__main__":
    main()
