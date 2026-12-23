# Stock-relative quality parity

The quick Xeon run (results commit `21029494b41b4cd3f44403711dfb256ef47aec1d`) scored
only four 16-token WikiText-2 windows. Stock Q4_K_M PPL was 24.6923; forced
W4/A8 25.5312, forced FP32 gate/up 25.8048, adaptive 25.3518.
The separate matched AOT/pruned deployment evaluation gave 25.3696 vs 24.6923.
These are preliminary results, not evidence that higher bit width intrinsically
harms quality. The gate/up FP32 reference is not full-model FP32.

In the calibration evaluation, the adaptive-minus-stock per-window NLL
differences were -0.74930, -0.64373, +3.16972 and -0.08987. Investigate
`wikitext-2` without using the held-out test data to tune the policy.

## 1. Build and reproduce the quality diagnosis

```bash
source ./env.sh
bash ./nm llm-build --jobs 4
bash ./nm llm-quality-parity --results results/xeon-quality-parity \\
  --threads 8 --context 512 --windows 4 --tokens 16 --prefix 256 --repetitions 2
```

Use the same verified quiet cores, model, corpus and tokenizer as the original
experiment. Where cores remain idle, pass the same explicit `--cpu-list` to
all comparisons; otherwise let strict CPU preflight choose one shared mask.
This reproduces the four original scored windows and records:

* Stock repacked vs stock raw: effect of stock weight-layout/kernel changes.
* Forced W4/A8 vs stock raw: same raw model and token windows, isolating changes
  introduced by the adaptive execution route; not a proof of individual causes.
* For each token, expected-token NLL, argmax and target/max logits; per-window
  NLL differences and matched token fingerprints.
* Gate/up local error vs the FP32 projection reference for the focused window,
  not a comparison against stock projection tensors. Zero local error violations
  do not establish global language-model quality.
* `--include-selective` optionally adds forced W4/A8 with selective repacking.
  Run into a fresh results directory if adding it after the initial experiment.

See `summary.md`, `quality-parity.json`, and `runs/*-focus-projections.json`.
These are instrumented numerical runs. Do not use their timings to claim speedup.
Use `llm-repack-ablation` for the independent quiet timing experiment.

For a larger independent quality assessment, use more windows/tokens, an
appropriate context, and a fresh output directory. Changing tokens per window
changes the window boundaries, so the original focus is only comparable with
the original 4 x 16 setting.

## 2. Enforce the stock-relative quality constraint offline

```bash
bash ./nm llm-framework --results results/xeon-framework-stock-gate \\
  --threads 8 --jobs 4 --profile quick --context 512 --quality-reference stock
```

The gate defaults to a zero relative PPL increase against stock Q4_K_M.
`--max-relative-perplexity-increase 0.01` would allow 1% only if agreed in
advance. The offline search uses calibration-validation prompts disjoint from
fitting and held-out evaluation prompts, and matching token fingerprints on
the same stock GGUF. It requires passing the local error budget, memory bounds
and model-level quality bound in both instrumented audit and timed validation.
The held-out WikiText-2 measurements remain evaluation-only.

If no candidate qualifies, the pipeline stops and writes
`calibration/k-search.json` with `status=infeasible` and
`recommended_mode=stock`; retain the stock executor. No new adaptive policy
is approved. The final matched ablation separately reports stock-relative PPL
and eligibility of the predeclared AOT-pruned arm; it never selects from held-out
results. A quality pass does not imply performance superiority; the report
continues to recommend stock if the matched AOT-pruned arm is slower.

Use the full profile, multiple sessions, and a predeclared tolerance for
research claims. This branch adds diagnostics and a fail-closed experimental
quality gate; it does not claim that the existing perplexity gap is resolved.
