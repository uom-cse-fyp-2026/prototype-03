# NeuroMinds portable adaptive CPU framework

## The problem this revision addresses

Earlier experiments used a broad portfolio of precision paths, including scalar reconstruction and dequantization paths. This made the executor more expensive than optimized stock llama.cpp. The first objective is now to establish whether **native-kernel adaptive inference** can retain a competitive execution path. The second objective is a concrete compiler contribution, which converts a measured, frozen calibration policy into target-specific native code and a weight-residency plan.

### Architecture

```mermaid
flowchart LR
    M[Model checkpoint + target CPU] --> A[Native kernel registry]
    A --> C[Target calibration]
    C --> P[Freeze empirical error/cost policy]
    P --> F[Compiler: classify, specialize, plan residency]
    F --> IR[Per-region MLIR guard IR]
    IR --> N[LLVM native target object]
    F --> W[Weight family liveness plan]
    N --> I[Runtime inspector]
    W --> E[Native GGML executors + FP32 fallback]
    H[Live hardware and activation feature] --> I
    I --> E
    E --> T[Decode token]
    T --> V[Held-out latency, quality, memory, safety]
```

| Stage | Implementation | Responsibility |
|---|---|---|
| Native CPU target | `llm/CMakeLists.txt`, `tools/cpu_preflight.py` | Explicit Linux x86-64 AVX2/FMA/F16C/BMI2 and AArch64 ARMv8-A/NEON; reject unsupported target features. |
| Execution portfolio | `llm/multi.cpp`, `tools/multi_precision.py` | Restrict to W8/W6/W4/W3/W2 with native A8 layout plus reference FP32 fallback; keep full and AnyPrecision paths opt-in. |
| Empirical calibration | `tools/multi_precision.py` | Per-layer/projection and hardware-state fitted relative-error models, conservative fitted margin, feature range, measured target cost and selected risk exponent. |
| AOT preparation | `tools/compile_policy.py` | Classify constant known policy rows, omit globally impossible paths, generate specialized MLIR guard functions and C++ dispatch, calculate live weight families. |
| Lowering | `llm/CMakeLists.txt` | MLIR canonicalization and CSE, LLVM dialect conversion, translation and LLVM native object generation for the target ISA. |
| Deployment | `llm/policy_selector.hpp`, `llm/multi.cpp` | Validate frozen identity, coefficients and viable masks. Bind one generated selector per region at init. Runtime score uses live feature, hardware, cost, availability, transition history and fallback. |
| Native execution | pinned llama.cpp/GGML, `llm/runner.cpp` | Quantized integer dots; ordinary raw Q4_K buffers for adaptive gate/up; optional selective repacking elsewhere if verified. |
| Evaluation | `llm-framework`, `llm-repack-ablation`, `llm-simulate-edge` | Fresh target calibration, matched static/adaptive baselines, interpreted vs AOT vs pruning ablations, reproducible synthetic cost sensitivity. |

**Scope.** The reference experimental model is Qwen3-0.6B, adapting gate/up FFN projections at all 28 layers. Other models are supported only where already catalogued and compatible; the larger-model and full physical ARM inference have not been established by the small-model emulation. Linux CPU targets are supported; this is not a generic GPU/NPU framework or a full-model MLIR graph compiler. Attention, down projection, KV cache, normalization and prefill retain llama.cpp behavior.

## New compiler-generated guards

The locally fitted error predictor is an empirical affine model with a margin:

`estimated_error(x) = max(0, a*x+b) + margin`.

For a given layer/projection/hardware state, the compiler knows the valid feature interval `[low, high]`, fitted coefficients, local error budget and risk exponent. It classifies a path as:

- **Impossible:** both endpoints exceed the budget, so the monotonic predictor cannot pass in its fitted interval. Omit the candidate from generated guard and selection code.
- **Within fitted budget:** both endpoints pass; the guard only needs to check the fitted interval. Native scoring still calculates the error and performs its final checks, preserving safety at exact numerical boundaries.
- **Conditional:** generate ordered feature-range comparisons and the affine error calculation, including finite checks.

The emitted `func.func @nm_guard_<region>` receives a live feature and viable mask. Its result packs range-valid and error-valid bitsets. The C++ selector uses these, executes the same score arithmetic and fallback rules, and links the exact generated MLIR object. Tests are compiled with noncontracted floating-point arithmetic and cover endpoint-adjacent values, budget thresholds, NaN/Inf, availability masks, previous precision, transitions and fallback.

This is a concrete **MLIR-based AOT guard compiler**. It does not yet define a custom compiler dialect or transform all transformer operators.

## Compiler memory plan

A sidecar is not removed merely because an active token chooses fewer bits. The resident deployment and mandatory FP32 reference are kept; the compiler analyzes all fitted layer/projection/hardware states. Only if a weight family has **no potentially viable configuration anywhere** can it be omitted safely without changing the chosen execution under the current frozen policy. The optional native-only `--prune-unused-weights 1` path enforces the plan at actual model startup and fails if a required sidecar cannot be loaded. Existing unpruned path remains an experimental control.

The archived GGML calibration predicts W2 and W3 impossible at every region under its 10% empirical local budget. Omitting their separate sidecars removes 127.3125 MiB of additional tensor payload, leaving 988.3125 MiB (11.4% reduction from 1,115.625 MiB). This is calculated payload, not process RSS or a guarantee the fresh target chooses the same families. The simulator explores *additional* budget-constrained candidate portfolios; real native runtime currently implements global feasibility pruning, not budget-optimal selection or dynamic paging.

## Native kernel and hardware semantics

| Precision | Physical execution |
|---|---|
| W2-A8 | Q2_K × Q8_K |
| W3-A8 | Q3_K × Q8_K |
| W4-A8 | Q4_K × Q8_K |
| W6-A8 | Q6_K × Q8_K |
| W8-A8 | Q8_0 × Q8_0 |
| WFP32-AFP32 | MLIR FP32 projection reference/fallback |

A Linux ARM board may use NEON/Advanced SIMD and the pinned ARM GGML implementations. A Xeon E7 can use AVX2/FMA and the x86 GGML kernels. Calibration costs are target-specific. Do not copy a cost model from Xeon and call it measured ARM performance. The safe ARM baseline deliberately does not require DOTPROD/SVE/SME/I8MM. Such additional target versions require explicit detection, separate build and fresh calibration.

The selective-repacking treatment only enables additional CPU buffers outside the 56 adaptive gate/up tensors. The loader marks each of these raw; the runtime validates buffer type; the harness verifies raw versus repacked names from actual logs and rejects incompatible layouts. CPU repacking is not guaranteed on the ARMv8-A baseline, so use the ordinary native-only mode on ARM first.

## Reproducible target commands

Start on the already published branch with the overnight patch applied. Preserve existing results and execute each target in a new directory. If an existing conda or MLIR toolchain is available, activate `source ./env.sh`; otherwise run `bash scripts/setup_toolchain.sh` first.

### Xeon VM

```bash
source ./env.sh
bash ./nm llm-framework --results results/xeon-framework-quick \
  --threads 8 --jobs 4 --profile quick --context 512
```

The orchestrator builds the normal binary, calibrates and evaluates the native-only portfolio, generates and lowers MLIR guards from the frozen policy, rebuilds the calibration-specific version, and runs five matched deployment arms. Intermediate artifact folders are deliberately separate. The baseline directory is not rewritten after rebuilding.

Optional second treatment, as a **separate** experiment using the same verified quiet CPU mask and identical workload:

```bash
bash ./nm llm-framework --results results/xeon-framework-selective \
  --threads 8 --jobs 4 --profile quick --context 512 --selective-repack
bash ./nm llm-repack-ablation --threads 8 --results results/xeon-stock-repack
```

For a deadline, first run only calibration/baseline via `--stage calibrate`; after that, run `--stage compile` and `--stage evaluate` with the same results folder. Specify `--include-contention --include-transition` for the final dynamic hardware-resource experiment; this takes longer than the default idle quick run. The five-arm compiled ablation itself is an idle matched comparison. Use `--max-relative-perplexity-increase` if the team has selected an explicit whole-model quality bound, and an appropriate `--peak-memory-mib` when the actual machine budget is known.

### Physical AArch64 Linux

```bash
bash scripts/setup_toolchain.sh
source ./env.sh
export NM_LLM_BUILD_DIR=build/llm-arm
bash ./nm llm-framework --results results/arm-framework-quick \
  --threads 2 --jobs 2 --profile quick --context 512
```

Choose a board with enough RAM for reference model conversion, deployment and variants. On heterogeneous SoCs choose a fixed homogeneous core group and report it. Use only native target timing; QEMU user-mode cannot establish ARM latency, power, or thermal behavior. The current baseline monitors scheduler and memory state, not direct thermal or energy sensors. See `docs/arm-portability.md`.

### Synthetic edge-policy simulation

```bash
git fetch origin vm-results-all
git show 2479cc9:vm-results/results.tar.gz.part-aa | \
  tar -xOzf - results/quick/multi-policy.txt > /tmp/archived-ggml-policy.txt
bash ./nm llm-simulate-edge --policy /tmp/archived-ggml-policy.txt \
  --out results/edge-sim --tokens 128 --tune-tokens 64 \
  --sidecar-caps-mib 600,672,850,1000 --memory-shares 0.25,0.75 \
  --switch-fractions 0,0.02
```

This is a hypothetical cost-coordinate simulation from archived Xeon coefficients, not an actual edge device measurement. See `docs/edge-simulation.md` and `docs/edge-simulation-results.md` for assumptions and sensitivity.

## Evaluation and interpretation

The matched deployment arms are stock Q4_K_M, interpreted, AOT, interpreted-pruned, AOT-pruned. Run them on the **same** rebuilt binary, exact model/variant file hashes, frozen policy, CPU mask, dataset, and token fingerprints. Generate separate quiet timing and fully traced local numerical audit runs. Read the output directly:

- `calibration/summary.md` — standard stock, full reference, adaptive/static quality, throughput, memory, selections and overhead.
- `policy-parity/parity.txt` and `manifest.json` — compiler semantic parity, static eliminations, weight-family plan.
- `deployment-ablation/summary.md`, `summary.json` — phase-matched compiler and memory ablation, measured local violations, selection and memory evidence.

Do not translate predicted local relative-L2 error into guaranteed whole-model accuracy. No physical-device latency or energy improvement is established merely by simulation, compiler code generation, or functional emulation. See `docs/neuro-minds-research-note.md` for the primary-source literature mapping and recommended follow-up experiments.
