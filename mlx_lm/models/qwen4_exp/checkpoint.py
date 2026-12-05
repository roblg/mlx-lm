# Copyright © 2026 Apple Inc.

import re

import mlx.core as mx

__all__ = [
    "sanitize",
]

# Norms stored as `w` for a `1 + w` scale; `linear_attn.norm` is not one.
_FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)

_NGRAM_CONSTANTS = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.")
_NGRAM_HEAD_RE = re.compile(r"\d+\.weight")

_EXPERT_RE = re.compile(
    r"(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight"
)


def _dequant_fp8(weight: mx.array, scale_inv: mx.array) -> mx.array:
    """An FP8 weight with one scale for each 128 x 128 block, in bfloat16."""
    b = 128
    m, n = weight.shape
    weight = mx.from_fp8(weight, dtype=mx.bfloat16)
    weight = mx.pad(weight, [(0, -m % b), (0, -n % b)])
    rows, cols = weight.shape
    weight = weight.reshape(rows // b, b, cols // b, b) * scale_inv[:, None, :, None]
    return weight.reshape(rows, cols)[:m, :n].astype(mx.bfloat16)


def _check_ngram_constant(model, key: str, value: mx.array) -> None:
    layer = int(key.split(".layers.")[1].split(".")[0])
    table = model.model.layers[layer].ple.ple_embedding
    rebuilt = {
        "layer_multipliers": table._mults,
        "ngram_heads_vocab_sizes": table._sizes,
        "ngram_heads_offsets": table._offsets,
    }[key.rsplit(".", 1)[1]]
    if not mx.array_equal(rebuilt, value.astype(rebuilt.dtype)):
        raise ValueError(
            f"{key}: the n-gram hash constants rebuilt from the config do "
            f"not match the checkpoint ({rebuilt.tolist()} vs "
            f"{value.tolist()}); check `seed` and the hash parameters"
        )


# Layers the model computes as one matmul (they read the same input), and the
# checkpoint layers each is made of, in order.
_MERGES = (
    (
        "linear_attn.in_proj",
        (
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.in_proj_b",
            "linear_attn.in_proj_a",
        ),
    ),
    (
        "self_attn.in_proj",
        (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.indexer.index_qk_proj",
        ),
    ),
    (
        "mlp.shared_expert.in_proj",
        (
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert_gate",
        ),
    ),
    (
        "mlp.switch_mlp.gate_up_proj",
        ("mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj"),
    ),
)


def _merge_linears(
    weights: dict[str, mx.array], parts: list[str], *, target: str
) -> None:
    """Concatenate the layers `parts` into `target` along the output axis,
    with their scales and biases when quantized. Quantized parts must share
    their bits, group size and mode."""
    for name in ("weight", "scales", "biases"):
        keys = [f"{p}.{name}" for p in parts]
        if not any(k in weights for k in keys):
            continue
        if not all(k in weights for k in keys):
            missing = [k for k in keys if k not in weights]
            raise ValueError(f"{target}: the checkpoint has no {', '.join(missing)}")
        vs = [weights[k] for k in keys]
        shapes = {(v.dtype, v.shape[:-2], v.shape[-1]) for v in vs}
        if len(shapes) > 1:
            raise ValueError(
                f"{target}: its parts {parts} were stored with different "
                f"quantization (shapes {[v.shape for v in vs]}); convert them "
                "with the same bits, group size and mode"
            )
        for k in keys:
            del weights[k]
        weights[f"{target}.{name}"] = mx.concatenate(vs, axis=-2)


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    # HF and mlx-vlm (flat layout, `shards.{i}` n-gram names) store these norms
    # as `w` for a `1 + w` scale; other checkpoints already hold `1 + w`.
    fold = any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in weights
    )

    # FP8 checkpoints store each expert on its own, with 128 x 128 block scales.
    weights = dict(weights)
    for k in [k for k in weights if k.endswith(".weight_scale_inv")]:
        w = k[: -len("_scale_inv")]
        weights[w] = _dequant_fp8(weights[w], weights.pop(k))
    for k in [k for k in weights if k.endswith("ngram_embedding.weight_scale")]:
        p, scale = k[: -len("weight_scale")], weights.pop(k)
        for q in [q for q in weights if q.startswith(p)]:
            v = weights[q]
            if v.dtype == mx.uint8 and q.endswith(".weight"):
                v = mx.from_fp8(v, dtype=scale.dtype)
            if mx.issubdtype(v.dtype, mx.floating):
                weights[q] = v * scale

    has_vision = "vision_tower" in model.model
    # A checkpoint without the MTP head (converted before it was kept) loads
    # without it.
    has_mtp = any(k.startswith(("mtp.", "model.mtp.")) for k in weights)
    if "mtp" in model and not has_mtp:
        del model["mtp"]
    out, experts = {}, {}
    for k, v in weights.items():
        if k.startswith(("mtp.", "model.mtp.")):
            if "mtp" not in model:
                continue
            k = k.removeprefix("model.")
        if k.startswith(("model.visual.", "model.vision_tower.", "vision_tower.")):
            if has_vision:
                # The Conv3d patch embedding as a Linear.
                if v.ndim == 5 and k.startswith("vision_tower."):
                    v = v.transpose(0, 4, 1, 2, 3)
                if v.ndim == 5:
                    v = v.reshape(v.shape[0], -1)
                k = k.removeprefix("model.").split(".", 1)[1]
                out["model.vision_tower." + k] = v
            continue
        if k.startswith("visual."):
            continue

        # Prefixes: HF `model.language_model.`, mlx-vlm `language_model.`.
        if k.startswith("model.language_model."):
            k = "model." + k[len("model.language_model.") :]
        elif k.startswith("language_model."):
            k = k[len("language_model.") :]

        # The n-gram hash constants: check them against the config, then drop.
        if k.endswith(_NGRAM_CONSTANTS):
            _check_ngram_constant(model, k, v)
            continue

        # Rename the n-gram shards to `shards.{i}`, as mlx-vlm saves them.
        k = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1.", k)

        # The experts stack as (E, out, in); gate_up_proj holds gate, then up,
        # as the model does.
        if k.endswith("mlp.experts.gate_up_proj"):
            base = k[: -len("experts.gate_up_proj")]
            out[base + "switch_mlp.gate_up_proj.weight"] = v
            continue
        if k.endswith("mlp.experts.down_proj"):
            base = k[: -len("experts.down_proj")]
            out[base + "switch_mlp.down_proj.weight"] = v
            continue
        if m := _EXPERT_RE.fullmatch(k):
            experts.setdefault((m[1], m[3]), {})[int(m[2])] = v
            continue

        # torch (C, 1, K) to mlx (C, K, 1); a converted weight has shape[1] > 1.
        if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        if fold and k.endswith(_FOLD_ONE):
            v = 1.0 + v
        out[k] = v

    for (base, proj), parts in experts.items():
        out[f"{base}.switch_mlp.{proj}.weight"] = mx.stack(
            [parts[i] for i in range(len(parts))]
        )

    # Layers that read the same input are one matmul; older MLX conversions and
    # the source store them apart.
    for target, parts in _MERGES:
        first = f".{parts[0]}.weight"
        for k in [k for k in out if k.endswith(first)]:
            p = k[: -len(first) + 1]
            _merge_linears(out, [p + q for q in parts], target=p + target)

    # Merge the checkpoint's block inject into the mix down.
    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down"
        _merge_linears(out, [down, p + "block_inject_weight"], target=down)

    # The model keeps every head's n-gram table in one (`NGramTable`). The
    # source has equal row shards (the last padded); an older MLX conversion
    # has one table per head. Either concatenates to the merged table, with
    # scales and biases by the same rows when quantized.
    for k in [k for k in out if k.endswith("ngram_embedding.shards.0.weight")]:
        p = k[: -len("shards.0.weight")]
        n = sum(q.startswith(p + "shards.") and q.endswith(".weight") for q in out)
        layer = int(k.split(".layers.")[1].split(".")[0])
        table = model.model.layers[layer].ple.ple_embedding.ngram_embedding
        rows = table.weight.shape[0]
        for name in ("weight", "scales", "biases"):
            if f"{p}shards.0.{name}" in out:
                shards = [out.pop(f"{p}shards.{i}.{name}") for i in range(n)]
                out[f"{p}{name}"] = mx.concatenate(shards)[:rows]
                if name == "weight" and mx.issubdtype(shards[0].dtype, mx.floating):
                    # Quantizing works piece by piece (`NGramTable.to_quantized`).
                    table._parts = shards
    for k in [k for k in out if k.endswith("ngram_embedding.0.weight")]:
        p = k[: -len("0.weight")]
        n = sum(
            _NGRAM_HEAD_RE.fullmatch(q[len(p) :]) is not None
            for q in out
            if q.startswith(p)
        )
        for name in ("weight", "scales", "biases"):
            if f"{p}0.{name}" in out:
                out[f"{p}{name}"] = mx.concatenate(
                    [out.pop(f"{p}{h}.{name}") for h in range(n)]
                )

    return out
