# Native GGML adaptive experiment and compiler preparation

**Purpose:** determine whether adaptive execution can be worthwhile while restricting the executor to native GGML quantized dot kernels, plus the mandatory full-precision projection fallback. Keep the existing 21-path and AnyPrecision 29-path experiments unchanged by default.

## 1. Focused configuration registry

The opt-in `--native-only` profile keeps these six paths in this order (the order defines bit masks and stable tie-breaking):

| Path | Kernel / layout |
|---|---|
| WFP32-AFP32 | Existing MLIR FP32 reference/fallback |
| W8-A8 | GGML Q8_0 × Q8_0 |
| W4-A8 | GGML Q4_K × Q8_K |
| W3-A8 | GGML Q3_K × Q8_K |
| W6-A8 | GGML Q6_K × Q8_K |
| W2-A8 | GGML Q2_K × Q8_K |

No scalar AnyPrecision LUT path or quantized-weight dequantize-to-FP32 path is included. The FP32 fallback is required. Calibration, replay, scoring, policy schema and reporting all use the same registry. The selector still uses live hardware, feature, quality checks and transition cost. This is a new calibration rather than reusing a full-registry policy.

**Distinction:** GGML integer dot kernels are not synonymous with stock llama.cpp's repacked execution. The normal adaptive graph requires ordinary Q4_K weight blocks. Stock llama.cpp may use optimized CPU-repacked layouts.

### Build and run on the actual Xeon VM

Use the existing VM checkout/cache; choose a new results directory per treatment. Run the experiments sequentially, not on the same cores concurrently.

```bash
source ./env.sh
bash ./nm llm-build --jobs 4
build/llm/bin/nm-llm --list-precisions --weight-backend ggml --native-only 1
bash ./nm llm-multi validate
bash ./nm llm-multi plan --native-only --weight-backend ggml --profile quick

# Focused control: only native integer-dot candidates, same normal custom layout.
bash ./nm llm-multi quick --native-only --weight-backend ggml --threads 8 \
  --results results/native-only-quick

# Experimental treatment: preserve stock CPU repacking outside gate/up.
bash ./nm llm-multi quick --native-only --selective-repack --weight-backend ggml --threads 8 \
  --results results/native-only-selective-repack-quick

# Isolate the stock padding/layout optimization independent of adaptation.
bash ./nm llm-repack-ablation --model qwen3-0.6b --threads 8 \
  --results results/repack-ablation
```

Use the same explicit `--cpu-list` on all arms after verifying the cores are quiet; otherwise the default chooses and verifies an affinity mask. Do not reuse old results directories or copy a calibration between treatments. Strict idle preflight is the default. If resource contention forces a best-effort run, add `--allow-busy-cpus` consistently and label results as best-effort. `--cpu-recovery-seconds 600` can bound additional per-batch recovery during a tight deadline.

The plan has 3,344 scored tokens in the quick core stages versus 10,064 for 21-path GGML and 13,648 for AnyPrecision (66.8% and 75.5% fewer planned tokens). The six-path idle policy has 336 possible calibrated region/candidate entries (28 layers × 2 projections × 6 paths). It uses 36 fit/validation batches vs 126/174. This is a work estimate, not actual wall-clock runtime. Packing, audits, warmups, CPU monitoring and retries take additional time.

### Selective repacking: experimental treatment

The pinned loader's normal CPU buffer override can still choose an extra repacked buffer. This implementation explicitly reserves a regex for all 56 adaptive FFN gate/up matrices and forces those matches to the ordinary CPU type; other tensors are eligible for stock extra buffers. Runtime checks actual gate/up buffer types before interpreting raw bytes. The experiment requires loader log evidence that each of the 56 matrices is raw, no gate/up weight is repacked, and at least one unaffected weight is repacked. A mismatch fails the run instead of reporting misleading measurements. This treatment has **not yet been executed on the target VM**.

### Evaluate

- Compare adaptive six-path versus stock Q4_K_M, and versus the strongest eligible static path in the same family.
- Compare selective versus nonselective repack with the same model, threads, CPU mask, corpus, precision paths and scoring budgets. This is a separately calibrated treatment because timing changes.
- Compare repack-on versus repack-off *stock* to isolate optimized CPU weight layout. That alone does not prove correctness or speed of selective adaptive repacking.
- Report decode tok/s, mean/p95 latency, peak RSS, perplexity, measured local violations, fallback rate, precision counts and controller percentage. Preserve `summary.md`, `manifest.json`, `dataset-performance.json`, `dataset-adaptation.json`, and CPU activity.

## 2. Ahead-of-time policy specialization (compiler proof of concept)

`tools/compile_policy.py` reads the frozen native calibration policy, classifies every candidate by the endpoints of its empirical affine-error predictor, and emits a C++17 projection/hardware-specific selector for the surviving candidates. Rejected candidates do not appear in generated selection code. Constants (feature bounds, coefficients, margins, cost, k) are specialized ahead of time. Availability, feature-range/error checks, cost, transitions, tie-breaking and FP32 fallback remain dynamic.

This is policy partial evaluation/AOT code generation, **not a new MLIR transformation pass** or claim of guaranteed model-level quality. The existing runtime was already performing endpoint pruning at load time; therefore only the generated specialized path is novel here. It shares the exact score semantics with the existing selector and binds the region function once at initialization. The optional native integration validates the original policy identity, registry, every coefficient and viable masks before using any generated function.

Reproduce the standalone test after a fresh native-only run:

```bash
python3 tools/aot_policy_diagnostic.py results/native-only-quick/multi-policy.txt \
  --results results/native-only-aot-parity
```

The output gives generated manifest, parity cases, mismatches, fallback cases and a selector-only microbenchmark. A calibration-specific runtime build is optional:

```bash
bash ./nm llm-build --jobs 4 \
  --cmake-option="-DNM_COMPILED_POLICY_FILE=$(realpath results/native-only-quick/multi-policy.txt)"
```

The native runner then accepts `--compiled-policy 1` for `multi-scored` using that exact frozen calibration. Leave the flag off for the interpreter control. Do not overwrite the original benchmark directory after recompiling: its frozen binary identity changes. Run a paired native-driver comparison with identical requests and options when measuring this experimental path. A successful AOT parity run does not demonstrate full-model speedup.

## 3. Verified offline experimental findings

Source: archived GGML quick-run policy and summary from commit `2479cc9` in `vm-results-all` (`vm-results/results.tar.gz.part-aa`). These are **previous best-effort** VM measurements, not the new six-path treatment.

| Idle mode | Prior decode tok/s | Prior PPL |
|---|---:|---:|
| Stock Q4_K_M | 29.58 | 24.692 |
| Full GGML adaptive (21 paths) | 22.97 | 25.516 |
| W2-A8 | 27.42 | 65.406 |
| W3-A8 | 26.46 | 27.412 |
| W4-A8 | 24.17 | 25.531 |
| W6-A8 | 24.25 | 25.439 |
| W8-A8 | 22.79 | 25.699 |
| FP32 gate/up fallback | 13.34 | 25.805 |

For the six-path subset of that prior policy at 10% local relative L2 budget, each hardware condition has 56 regions per path:

| Path | Within fitted budget | Conditional | Above budget everywhere |
|---|---:|---:|---:|
| WFP32-AFP32 | 56 | 0 | 0 |
| W8-A8 | 56 | 0 | 0 |
| W4-A8 | 37 | 4 | 15 |
| W3-A8 | 0 | 0 | 56 |
| W6-A8 | 56 | 0 | 0 |
| W2-A8 | 0 | 0 | 56 |

Both archived hardware conditions yielded the same classification. Across 672 calibrated entries: 410 within the fitted budget, 254 impossible (37.8%), 8 conditional. W2/W3 are therefore interesting negative controls, and future compiler memory planning could omit their sidecars if the **fresh** policy also excludes them. Do not equate this empirical local fit with a guarantee of end-to-end perplexity.

On the cloud development machine, the generated selector matched the interpreter on **137,088 of 137,088** constructed cases across 112 region/hardware combinations, using the archived GGML six-path diagnostic subset. Tests included endpoints and adjacent values, predicted error thresholds, nonfinite/out-of-range values, changing availability, fallback and transition penalties. Zero mismatches. The standalone selector-only timing was slower for generated code in this run (approximately 36 ns generic vs 161 ns specialized median); the existing mask scan is already very lightweight. This is a negative microbenchmark result, not a target-Xeon measurement and not a language-model throughput comparison. The useful verified contribution is semantic-preserving partial evaluation, not a speedup.

Reproduce this archival diagnostic (without deploying it):

```bash
git fetch origin vm-results-all
git show 2479cc9:vm-results/results.tar.gz.part-aa | \
  tar -xOzf - results/quick/multi-policy.txt > /tmp/archived-ggml-policy.txt
python3 tools/aot_policy_diagnostic.py /tmp/archived-ggml-policy.txt --native-subset \
  --results results/archived-ggml-aot-diagnostic
```

The diagnostic creates a distinct non-deployment policy key. It is not a fresh calibration.

## 4. Verification status

- 31 existing workflow regression tests + 4 native-only tests + 2 repack-ablation tests + 2 selective-repack tests passed (39 total).
- Generated selector compiled and executed; parity result above is measured on actual archived empirical coefficients.
- Modified native runner, multi selector (with and without generated header), and patched model loader passed C++17 syntax checks against the pinned llama.cpp sources.
- Pinned upstream patch contract verified against actual source archive.
- Full native linking and end-to-end experiments on the Xeon VM remain pending. No new throughput/perplexity gains are claimed without that run.
