"""Convert Qwen4 with separate bit widths for its three kinds of weight.

  experts  the routed experts (switch_mlp): most of the bytes, but a token reads
           only 8 of 256 of them
  ngram    the PLE n-gram tables: a third of the bytes, a few rows read per token
  other    everything else that is quantized (attention, deltanet, shared
           expert, embeddings, LM head, MTP head): small, read in full every token

Each width is a spec: "6" (affine, --group-size), "4g32" (affine, group 32),
"mxfp4" / "nvfp4" / "mxfp8" (those modes with their own group sizes), or 16 to
leave that kind unquantized (bf16). --expert-layers overrides the experts'
spec for a range of layers, e.g. "0-4=6,35-39=6". The MoE router and the
vision tower always stay unquantized, as in the model's own
quant_predicate.

    python local/quality/convert_mixed.py --hf-path ~/models/qwen4/src-bf16 \
        --mlx-path ~/models/qwen4/Qwen4-35B-A3B-e6-n6-o8 --experts 6 --ngram 6 --other 8
"""

import argparse
from collections import Counter

from mlx_lm.convert import convert

MODES = {"mxfp4": (4, 32), "nvfp4": (4, 16), "mxfp8": (8, 32)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-path", required=True)
    p.add_argument("--mlx-path", required=True)
    p.add_argument("--experts", default="6")
    p.add_argument("--ngram", default="6")
    p.add_argument("--other", default="8")
    p.add_argument("--expert-layers", default="", help='e.g. "0-4=6,35-39=6"')
    p.add_argument("--group-size", type=int, default=64)
    args = p.parse_args()

    def params(spec):
        if spec in MODES:
            bits, gs = MODES[spec]
            return {"group_size": gs, "bits": bits, "mode": spec}
        bits, _, gs = spec.partition("g")
        if int(bits) >= 16:
            return False  # leave unquantized (bf16)
        return {"group_size": int(gs or args.group_size), "bits": int(bits), "mode": "affine"}

    overrides = []
    for item in filter(None, args.expert_layers.split(",")):
        rng, spec = item.split("=")
        lo, _, hi = rng.partition("-")
        overrides.append((int(lo), int(hi or lo), spec))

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
        spec = getattr(args, kind)
        if kind == "experts" and path.startswith("model.layers."):  # not the MTP head's
            layer = int(path.split(".")[2])
            for lo, hi, s in overrides:
                if lo <= layer <= hi:
                    spec = s
        counts[f"{kind}:{spec}"] += 1
        return params(spec)

    convert(args.hf_path, args.mlx_path, quantize=True, q_group_size=args.group_size,
            q_bits=6, quant_predicate=predicate, trust_remote_code=True)
    print("quantized modules:", dict(counts))


if __name__ == "__main__":
    main()
