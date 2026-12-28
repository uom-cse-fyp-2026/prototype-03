# Full stock CPU executors for adaptive precision (Xeon AVX2)

This branch supersedes the Q4-only stock-executor integration in
`feature/stock-optimized-adaptive`. The earlier branch and its measured
results remain unchanged. Reusing GGML vector-dot kernels alone was not
equivalent to reusing the stock executor. This branch addresses that gap
for **all six native precision variants**, without changing the selector's
quality/error objective.

## What runs

The patched, pinned llama.cpp CPU backend exposes the original
`ggml_compute_forward(..., GGML_OP_MUL_MAT)` dispatcher from a custom
operation, using the existing GGML worker's real compute parameters,
threadpool, and graph-planned workspace. The adaptive inspector chooses a
weight tensor, but does not implement the matrix arithmetic, quantize the
production input itself, or spawn another worker pool. GGML performs
activation packing and its own parallel scheduling.

| Runtime selection | Weight format | Stock CPU activation | Actual route on Xeon AVX2 |
|---|---|---|---|
| W2/A8 | Q2_K | Q8_K | Upstream CPU MUL_MAT dispatch |
| W3/A8 | Q3_K | Q8_K | Upstream CPU MUL_MAT dispatch |
| W4/A8 | Q4_K | Q8_K | Upstream CPU MUL_MAT with stock extra/repacked buffer |
| W6/A8 | Q6_K | Q8_K | Upstream CPU MUL_MAT dispatch |
| W8/A8 | Q8_0 | Q8_0 | Upstream CPU MUL_MAT dispatch |
| WFP32/AFP32 | F32 | F32 | Upstream CPU MUL_MAT dispatch; high precision fallback |

The pinned AVX2 profile offers Q4_K 8x8 repacking for the above formats,
not Q2_K (AVX512-only repack in this version), Q3_K, Q6_K or Q8_0.
Those formats use stock's ordinary CPU path, including its native
kernels, chunk scheduling, and specialized GEMM dispatch when eligible.
No unsupported repacked format is invented. The Q4 tensor is the actual
stock repacked deployment tensor; sidecars are ordinary native GGML
blocks loaded once and viewed without copying. No second W4 weight copy.
This is stock **operator** execution, not a claim of stock entire-graph
fusion for the dynamic custom nodes. The rest of the model, including
prefill, stays in the stock Q4_K_M deployment graph.

## Technical details

- The graph hook only replaces single-token FFN up/gate operations.
- The custom callback captures each scheduler worker's original
  `ggml_compute_params` in thread-local scope and calls the stock
  dispatcher on a non-owning MUL_MAT descriptor. All workers participate
  in the same operation and barriers. The graph planner reserves the
  maximum upstream workspace across the six types; scratch is shared,
  not allocated per projection or worker by NeuroMinds.
- Ordinary sidecar storage is immutable and uses the same GGML types and
  strides as the corresponding stock operation. For stock Q4, preserve
  the original tensor's CPU_REPACK buffer/traits so it dispatches to the
  exact repacked executor.
- Probe and paired-audit operations forward the same clean stock W4
  trajectory through the **same upstream dispatcher**, enabling matched
  inputs for numerical calibration. Audit-only activation copies and
  FP32 reference computations remain separate. The MLIR FP32 dot remains
  a numerical reference: the actual FP32 execution route now uses stock
  F32 MUL_MAT, so numerical reference and production fallback are distinct.
- Native activation packing is included in measured stock projection
  wall time; audit-only copies are not charged as preparation. Residual
  feature cost remains part of inspection. Do not compare the old and new
  timing categories as if they had identical accounting.
- The runtime logs the actual precision dispatched at each projection.
  Host and policy evaluation requires all 56 gate/up projection markers.
  Manifest ABI `ggml-cpu-mul-mat-v1` rejects reuse of a previous Q4-only
  calibration. Use fresh results directories.
- This opt-in requires native-only AVX2 and all-layer adaptation. Other
  portable/legacy modes are unchanged; ARM performance is not established.

## Validation on Xeon

Use a new branch and fresh results. Keep the previous result directories.

```bash
git fetch origin
git switch --track origin/feature/full-stock-executors
source ./env.sh
bash ./nm llm-build --jobs 4
cmake --build build/llm --target nm-stock-runtime-test --parallel 4
build/llm/bin/nm-stock-runtime-test
```

The regression directly compares each adaptive runtime forced path against
a separate ordinary stock `ggml_mul_mat` graph on the exact same weight
bytes, Qwen-sized 3072x1024 matrices and three input vectors. It uses
1/2/4/8 worker threads, two gate/up projections, and all six precisions:
144 projections with exact float output equality. It loads the production
GGUF sidecars and uses the real MLIR-linked executable; no emulated kernel.
This was verified on the development AVX2 CPU; repeat on the Xeon.
A scored policy with synthetic idle hardware also selected W4 for up and
W6 for gate, matching the corresponding separate stock matrices exactly
for six additional projections. The actual production runner also passed the synthetic Qwen decoder smoke:
all six forced quiet/audited routes, six paired probes preserving the
stock NLL trajectory, FP32 fallback, and exact W4 end-to-end NLL parity.
The short sweep was exercised end to end on the same synthetic model with
all seven treatments and matching token fingerprints. These are functional
development checks, not trained-model performance results. The Python
regression suite passed 78 tests.

Before running the full calibration, use the short matched **quiet**
executor sweep to check all six fixed decode paths against stock:

```bash
bash ./nm llm-executor-sweep --results results/xeon-full-stock-sweep --threads 8 --context 512
cat results/xeon-full-stock-sweep/summary.md
```

It runs 7 treatments (stock plus six forced gate/up formats), twice, on
identical 4x16 WikiText-2 windows. The report gives PPL, quiet tokens/s,
paired throughput ratios, and peak RSS. It does not fit predictors or
calibrate a policy. These are not full-model quantizations of each weight
format, nor do they certify local error budget eligibility.

Then run a fresh calibration and deployment ablation only if justified:

```bash
bash ./nm llm-framework --results results/xeon-full-stock-adaptive --threads 8 --jobs 4 --profile quick --context 512 --quality-reference stock --stock-optimized
```

Same research threshold: lower held-out PPL than stock, at least 90% of
matched stock throughput, zero audited local errors, and eligible memory.
If unsuccessful, retain stock deployment; the next controlled research
question is the selection policy rather than a claim that all stock
operators automatically yield better quality. Confirm successful quick
results with a frozen policy on an untouched corpus slice, not the same
64 tokens. The deployment recommendation has a stricter speed condition.

## Prior physical Xeon result (Q4-only branch)

On the previous archived calibration, forced optimized W4 matched stock
PPL 24.692341 and achieved 24.17 vs 24.50 tok/s (98.7%). The adaptive
policy produced PPL 26.405 and 18.77 tok/s. W4 was eligible for 2,752
of 3,584 decisions, yet selected zero times; W8 dominated at 86.4%.
These are historical results from the **older branch**, not measurements
of the implementation in this branch.
