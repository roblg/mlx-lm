# Quality harness for quantized Qwen4 variants

Compares a quantized model against a higher-precision reference. The bf16
original (106 GB) does not fit in 96 GB. The best reference that does is
`convert_mixed.py --experts 8 --ngram 8 --other 16` run with
`QEVAL_DTYPE=float32`; the plain 8-bit conversion favours variants that share
its 8-bit layers.

Data lives in `~/models/qwen4/eval/data` (override with `QEVAL_DATA`):
`spec_bench.jsonl` (Spec-Bench, 480 prompts) and `gsm8k_test.jsonl`
(GSM8K test set, 1,319 problems). Set `DEBUG=1` for per-sample progress, and
`QEVAL_DTYPE=float32` to run a model with fp32 activations.

1. `make_ref.py`: once per reference. Greedy answers from the reference to
   10 Spec-Bench prompts per category (60 in all), alternating thinking on
   and off, plus the reference's top-128 log-probs at every answer position.
   `--long-tokens 8000` instead builds 8k-token prompts (several Spec-Bench
   tasks stacked, answer the last) to test long contexts.
2. `kl.py`: per variant. Teacher-forces the variant on those answers and
   reports KL(ref || variant), top-1 agreement and NLL, overall and per
   category. The reference scored against itself gives KL 0, top-1 100%.
3. `floor.py`: the rounding floor, KL between a model's own batched and
   one-token-at-a-time distributions.
4. `math500.py`: per variant. MATH-500, greedy, thinking off, batched
   (`--batch 16`); answers from the last `\boxed{}`, graded with MATH's
   string normalisation plus a few equivalences thinking answers need
   (units, unordered solution lists, `(B)` vs `B`); 500/500 on the gold
   solutions. `--thinking --max-tokens 16384` turns thinking on. Results
   resume from `OUT.partial`; `--max-chunks` stops early (exit 3) so a
   wrapper can retry a chunk at a smaller batch after a Metal
   resource-limit crash. `regrade_math.py` regrades saved results.
5. `convert_mixed.py`: separate bit widths for routed experts, n-gram tables
   and everything else (16 = leave in bf16; also `4g32`, `mxfp4`, `nvfp4`,
   `mxfp8`). `--expert-layers "0-4=6,35-39=6"` overrides experts per layer.
6. `gsm8k.py`: per variant. GSM8K accuracy, greedy, thinking off,
   200 problems by default.
7. `specbench_speed.py`: per variant. Plain and MTP decoding speed and
   tokens per round, per Spec-Bench category.

```
M=~/models/qwen4
python make_ref.py --model $M/Qwen4-35B-A3B-8bit-mtp --out $M/eval/ref-8bit
python kl.py --model $M/Qwen4-35B-A3B-6bit-mtp --ref $M/eval/ref-8bit --out $M/eval/results/6bit-kl.json
python gsm8k.py --model $M/Qwen4-35B-A3B-6bit-mtp --out $M/eval/results/6bit-gsm8k.jsonl
```
