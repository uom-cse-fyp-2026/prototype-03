# QEP correction with native stock CPU executors

Paper: Yamato Arai and Yuma Ichikawa, *Quantization Error Propagation:
Revisiting Layer-Wise Post-Training Quantization*, NeurIPS 2025,
[arXiv:2504.09629](https://arxiv.org/abs/2504.09629), especially
[Sections 5.1–5.3](https://arxiv.org/html/2504.09629#S5).

## Why this addresses a different problem

The old 10% budget measures the local gate/up projection error on the
current input. It does not account for upstream quantization shifting
the input or ensure low end-to-end perplexity. The paper changes the
offline weight reconstruction objective to compensate for accumulated
errors. This is not an inference-time correction matrix or simply a
lower runtime threshold.

Let X be original-checkpoint input activations (columns are samples),
Z the corresponding quantized-trajectory inputs, and W the original
gate/up weights. Our damped adaptation of the paper's correction is:

```
D = X - Z
H = Z Z^T + lambda I
W_corrected = W + alpha W D Z^T H^(-1)
```

Compute the solution by a linear solve (dual sample-space formulation
when fewer samples than width), not explicit matrix inversion.
Default alpha=0.5 follows the representative setting in the paper.
Damping lambda = 0.01 times mean Hessian diagonal by default, with
positive numerical floor. Alpha=0 disables correction.

## How it fits NeuroMinds

- A stock-only, offline GGML evaluation callback records actual
  normalized gate/up inputs on matched **teacher-forced decode tokens**
  from the original BF16 checkpoint model and the Q4_K_M deployment.
  It verifies layer coverage, lengths and matching token fingerprints.
  Instrumented captures are not used for speed claims.
- Fit and independent reconstruction check use disjoint halves of the
  **WikiText-2 training split**, not WikiText-2 test or the adaptive
  calibration-validation prompt suite. Default 16x32=512 fit and 4x32=128
  check positions are intentionally much smaller than the paper's
  calibration; damping helps rank deficiency and overfitting. A custom
  training corpus can be supplied; it must be separate from evaluation.
- Correct the original checkpoint F32 up/gate matrices; use the actual
  pinned native GGML quantizers to create Q2_K, Q3_K, Q4_K, Q6_K and Q8_0.
  Q4 gate/up payloads replace those tensors in a **copy** of the original
  deployment; all other tensors and GGUF metadata remain unchanged.
  No changes to the original deployment or variants.
- The original WFP32/AFP32 reference and fallback are preserved
  byte-for-byte at tensor level, not silently substituted with corrected
  weights. All six runtime executors still use the stock CPU MUL_MAT
  dispatcher from the preceding branch. The correction introduces no
  extra arithmetic in the inference graph. The offline observation
  callback is absent during normal runs.
- **Fast one-pass mode:** uses the original stock quantized trajectory
  for every block; this is a QEP-style frozen-trajectory approximation
  to the paper's sequential process.
- **Sequential mode:** recaptures stock activations after replacing each
  preceding block's corrected Q4 gate/up tensors. Gate/up share input,
  so both are corrected together. Thus the next block's correction
  accounts for earlier corrected weights. At the end, all native
  quantized sidecars are generated from the corrected weights. This is
  the sequential QEP adaptation for our gate/up subset, not a reproduction
  of the paper's full-model weight-only experiments. It is much slower
  offline (28 blocks, two stock capture passes per block).
- The QEP weight package is experimental and frozen by hashes. QEP mode
  uses corrected Q4 gate/up for prefill and all adaptive decode variants
  except original FP32. The stock control in the framework always uses
  the **original, uncorrected** model. The sweep also reports QEP stock
  Q4, isolating offline correction from adaptive choice.
- Existing local 10% FP32-relative error budgets are deliberately
  unchanged. QEP corrections may improve global quality even when a
  local FP32 comparison reports more error. That is why whole-model
  independent validation and actual stock comparison remain necessary.
  Do not silently retune the threshold on WikiText-2 test.

## Run on the Xeon (fast initial experiment)

```bash
git fetch origin
git switch --track origin/feature/qep-stock-executors
source ./env.sh
bash ./nm llm-build --jobs 4

# Offline calibration from the disjoint WikiText-2 training split.
# Existing model assets and original variants are reused.
bash ./nm llm-qep --results results/xeon-qep-fast --threads 8 --context 512 --alpha 0.5

# Same-session quiet comparison: original stock, QEP stock, all six
# forced QEP/native precision arms.
bash ./nm llm-executor-sweep --qep-package results/xeon-qep-fast --results results/xeon-qep-fast-sweep --threads 8 --context 512
cat results/xeon-qep-fast-sweep/summary.md
```

The first command saves the activation recordings, reconstruction
diagnostics and a verified QEP package; the second reports matched
perplexity, tokens/s and RSS. Reconstruction improvement is a local
floating-point diagnostic, not proof of better quantized-model PPL.
No inference-time correction, no extra deployment weight variants
beyond our existing five sidecars and the corrected Q4 deployment.
Keep the bulky package local; do not commit the GGUF files to GitHub.

For the more faithful sequential method, use a different directory:

```bash
bash ./nm llm-qep --sequential --results results/xeon-qep-sequential --threads 8 --context 512 --alpha 0.5
bash ./nm llm-executor-sweep --qep-package results/xeon-qep-sequential --results results/xeon-qep-sequential-sweep --threads 8 --context 512
```

Optional alpha, damping and sample count are **predeclared** before
looking at the held-out results. Do not choose alpha based on WikiText
test scores. One-pass and sequential are distinct experimental arms.

When a package shows promise, run fresh adaptive calibration:

```bash
bash ./nm llm-framework --qep-package results/xeon-qep-fast --results results/xeon-qep-adaptive --threads 8 --jobs 4 --context 512 --profile quick --stock-optimized --quality-reference stock
```

This recalibrates the inspector against the actual corrected weights,
keeps original stock as the validation and test comparator, and
enforces the existing quality/memory/local-error requirements. Compare
the resulting adaptive method against the QEP fixed W4 and best
eligible static variant before claiming a gain due to the adaptive
mechanism. The compiler's guard and weight-pruning policies remain
separate from QEP. The QEP package hash and original stock hash are
recorded in the calibration identity; a different package cannot be
silently reused during compiled deployment evaluation.

## Validation and limitations

- Numerical tests compare the damped primal/dual solution to the direct
  closed form; alpha zero is exact. Missing or duplicate activation
  samples and changed package hashes are rejected.
- Real stock/native GGUF decoder integration on a two-block synthetic
  Qwen fixture passed both the frozen and sequential correction forms:
  paired input recording, weight correction, re-quantization, original
  FP32 fallback preserved, eight quiet treatment arms, matched token
  fingerprints, and corrected forced W4 PPL parity with QEP stock.
- The synthetic fixture has random toy weights, not trained Qwen3.
  Neither its perplexity nor speed establishes a trained-model gain.
  QEP can worsen quality if calibration is unrepresentative. The paper
  evaluated weight-only methods on larger models and hardware, so we
  do not transfer its reported gains to our CPU W/A8 setting.
- The existing research threshold (lower PPL than original stock and
  at least 90% throughput, plus zero audited local violations and
  memory eligibility) stays in force. A successful quick diagnostic
  needs confirmation on untouched hold-out windows with frozen weights
  and policy. Stock remains the deployment fallback if those fail.
