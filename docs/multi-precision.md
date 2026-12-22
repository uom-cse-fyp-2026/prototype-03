# Qwen3-0.6B all-layer FFN experiment

The executor adapts the gate and up projections of all 28 transformer blocks during single-token CPU decode. The catalog expands the all-layer selection to blocks 0 through 27. The same list drives Q4_K_M conversion, variant packing, graph dispatch, calibration, and evaluation. The native runner checks that each decode step executes exactly 56 projections, with one gate and one up projection per block. Prefill, attention, FFN down projections, normalization, embeddings, the output head, and the F16 key and value cache follow the existing llama.cpp path.

The official checkpoint is Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. It has 1024 hidden dimensions, 3072 FFN intermediate dimensions, 16 attention heads, 8 key/value heads, 128 dimensions per head, and tied BF16 token embeddings. Asset preparation checks the catalog against the pinned metadata and validates the Safetensors projection shapes and payload boundaries. [Official checkpoint configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/config.json)

## AnyPrecision weights

The optional `--weight-backend anyprec` uses [anyprec-cpu at 5272c36](https://github.com/uom-cse-fyp-2026/anyprec-cpu/tree/5272c360f719e9b870ba409b2a50e93e840db596) from `feature/native-packed-cpu`. For automatic setup, use [the VM recipes](../README.md#run-both-backends-with-just). The manual steps below are an alternative after the native build. On Linux x86-64, use the existing sibling checkout at this revision or clone it once. Set `NM_ANYPREC_ROOT` if the checkout lives elsewhere. The first export requires its Python 3.11 CPU environment with the pilot dependency group and its pinned SNU-ARC submodule.

```bash
# From prototype-03. Skip the clone if this checkout already exists.
git clone --branch feature/native-packed-cpu https://github.com/uom-cse-fyp-2026/anyprec-cpu.git ../anyprec-cpu
export NM_ANYPREC_ROOT="$(realpath ../anyprec-cpu)"
(
    cd "$NM_ANYPREC_ROOT"
    git checkout 5272c360f719e9b870ba409b2a50e93e840db596
    git submodule update --init --recursive
    test -f uv.lock || uv lock
    uv sync --locked --group pilot
)
build/llm/bin/nm-llm --list-precisions --weight-backend anyprec
bash ./nm llm-multi validate
"$NM_ANYPREC_ROOT/.venv/bin/python" -B tests/test_anyprec_export.py
bash ./nm llm-multi prepare --weight-backend anyprec --profile quick --threads 8
bash ./nm llm-multi force --weight-backend anyprec --precision w5-a8 --threads 8 --results results/anyprec-w5
bash ./nm llm-multi quick --weight-backend anyprec --threads 8 --results results/anyprec-quick
```

For a full experiment, use `--profile full --weight-backend anyprec` on both `calibrate` and `benchmark` with the same new results directory. Keep the same thread count and seed. The profile determines the fit prompts, so the quick and full profiles build separate parents. The GGML and AnyPrecision policy headers and variant identities are distinct.

### How the parent is built and used

- The exporter loads the prototype's pinned Safetensors checkpoint locally. For the default model this is Qwen3-0.6B. The separate Qwen3-0.6B-Base pilot weights are incompatible. The exporter uses the branch's `calibrate` routine to accumulate squared loss gradients for the selected gate and up matrices using only the fit prompts, capped at 128 tokens each. This offline stage needs RAM for the full FP32 model, gradients and intermediate activations.
- The branch's `nested` and `write_matrix` routines fit W3 clusters, refine through W8, and check that the packed labels and tables round-trip. The pinned [SNU-ARC implementation](https://github.com/SNU-ARC/any-precision-llm/tree/a3257d02740cc5757c78673da534b0630ff3a4ea) and its MIT notice stay in the dependency. See [Park et al., ICML 2024](https://proceedings.mlr.press/v235/park24e.html) for the method.
- `parent.gguf` stores each matrix's eight plane-major int32 bitmaps, flattened to `[8 * rows, width / 32]` in NumPy order, and six row-specific FP16 lookup tables. `wfp32.gguf` holds the original reference weights. The runner needs only these sidecars and the deployment GGUF for adaptive decode. No Python quantization runs in the decoder.
- `llm/anyprec.hpp` adapts the scalar packed dot from the branch's `native/packed_linear.cpp` to GGML worker rows. W4 reads the first four planes and the W4 table. The inspector can change widths per layer, projection and token without rebuilding weights. The Q4_K deployment still supplies prefill, the stock baseline and the common clean trajectory for paired probes.
- Each of W3, W4, W5, W6, W7 and W8 supports AFP32, ABF16, A8 and A4. W4 also supports A6. The four WFP32 paths remain available, including the fallback. Reduced-precision activations use the existing BF16 or Q8_K-based representations and are expanded to FP32 for the packed LUT dot. The original GGML configurations and memory table below apply to the default backend.
- Across 56 matrices at 3072 by 1024, the eight label planes use 168 MiB and the tables use 165.375 MiB. With the 672 MiB reference the total resident sidecar payload is **1005.375 MiB**. A forced packed width also loads the shared parent once. `weight-memory.json` reports logical prefix sizes separately. These sizes do not measure traffic or process RSS.

## Run on the Linux VM

Follow the [Prototype 03 README](../README.md) for CPU preflight, toolchain setup, native build, model preparation, tests, and experiments. Each experiment is keyed by the pinned model, model and variant hashes, runner and workflow source hashes, Git revision, corpus, prompt split, hardware allocation, monitoring thresholds, and profile. The policy schema and the calibration cost measurements are specific to the optimized inspector.

The quick profile has four fitting prompts, four calibration-validation prompts and three held-out timing prompts. The full profile has 36 fitting prompts, 27 calibration-validation prompts and 45 held-out timing prompts, with five randomized prompt timing sessions per condition. Clean, spike and mixed versions of a prompt stay in the same split. The quick profile checks all configurations for the chosen backend and the fallback against the actual checkpoint before fitting. The standalone native suite uses synthetic decoder fixtures.

## Runtime decision flow

1. Sample the hardware monitor once per block. Both projections see the same hardware state. An unknown or stale sample, or low available memory, triggers the FP32 projection fallback.
2. Read the per-projection 32-bit candidate masks for that layer and hardware condition. Their bits are set at policy load time after checking weight availability, the supported executor, calibration coverage and the error budget. The joint predictor is monotone across its fitted feature interval, so its minimum is at an endpoint. A candidate is rejected early only when both endpoint estimates are finite and above budget.
3. Validate activations and preserve the stressed shadow input used by audits. When neither projection has a viable alternative, run the reference fallback and leave the descriptor uncomputed. Otherwise, measure the calibrated descriptor once over the shared FFN input.
4. Check the fitted range and joint-error budget, then score the remaining candidates in registry order. A tie keeps the earlier registry entry. Gate and up choose independently, with a per-projection estimate of dispatch switching cost. If the residual descriptor packed Q8_K, compatible kernels reuse it. Compatible selections also share prepared activation layouts.
5. Execute both projections and verify their coverage at each decode step. Decision traces include feature timings, early and runtime rejection masks, the previous selection, and the estimated decision cost. That cost prices each candidate before the sibling choice is known. Pair-level replay and measured timings account for shared work.

## Calibration methodology

The earlier Pareto inspector fits a residual-based line for its binary FP32/A8 decision and ranks k by speed subject to a floor on one minus mean projection error. This experiment searches the same grid of 13 values. It fits a separate weight-only, activation-only, and joint error predictor for each layer, projection, precision, and hardware condition. Peak-to-RMS and Q8_K residual are compared on the independent calibration-validation prompts. The residual is shared between gate and up and its Q8_K representation is reused when selected. The workflow records prediction error, coverage, false-safe and false-rejection counts, and measured feature time before choosing a predictor.

Replay calls the same native selector used for inference. The optimized scan iterates the surviving bits from the full registry and checks feature range and estimated joint error with its empirical margin. It scores eligible candidates using `(1 - estimated_joint_error)^k / estimated_microseconds`. Estimated cost includes kernel, dispatch, activation preparation, and measured feature-extraction and inspection costs. Probes measure a bounded full-registry scan and record descriptor, scan, and fixed inspection time. Replay uses the fixed estimate when both projections can bypass feature extraction and scoring. Sequential replay retains the previous precision and estimates switching penalties using the dispatch history update used by runtime. Replay uses paired per-candidate dispatch durations as inputs to that estimate. Actual transition costs can differ on the adaptive trajectory. Compatible gate and up preparations share work.

Replay feasibility requires every selected projection to meet the configured measured local budget, which defaults to 10% relative L2. A mean-error accuracy proxy is reported through the mean error and plays no role in feasibility. The workflow ranks feasible replay policies by estimated projection time, then measures the leading finalists on clean calibration-validation requests. It chooses the fastest native-validated finalist whose actual trajectory meets the local limit and configured memory and quality constraints. If the initial finalists fail, it continues through the replay-feasible list. If no policy qualifies, `k-search.json` records infeasibility and benchmarking cannot start. Runtime loads the global k, feature, and budget from the keyed, frozen policy.

The error margin reflects the largest fitting-set underprediction per cell. Coverage on new inputs is measured empirically. The projection reference uses original checkpoint weights widened to FP32 with the matching unquantized activation. Paired probes forward the common clean W4/AFP32 trajectory and compare candidate outputs on identical inputs. Separate adaptive and static audits forward their own selected outputs and compare their local projections on those trajectories. The 10% limit describes a local numerical measurement. Full-model quality is assessed separately.

## CPU allocation and workloads

The selection stage samples per-CPU activity across several intervals and records `lscpu -e`, allowed affinity, cpuset information, SMT siblings, NUMA topology, steal, pressure, and available memory. It prefers quiet physical cores on one NUMA node. Use `--cpu-list` to specify a permitted list with exactly `--threads` CPU IDs. `--numa-node` selects CPUs on one node and passes its memory placement to each native run via `numactl`; use this where the guest permits memory binding. Timing, calibration, and evaluation all inherit the selected mask. Before a native run the same cores must again pass the preflight. Affinity limits where these processes can run and the VM may still schedule other users on those CPUs.

The default preflight uses four 0.5-second intervals, at most 20% busy time per selected CPU or SMT sibling, and at most 5% steal. During execution the monitor estimates external CPU usage by subtracting the native process's CPU ticks, including intentional contention threads, from selected-core activity. It records worker masks and scheduler wait. The default contamination rule requires three consecutive over-threshold intervals at a 10% external busy limit, or any observed worker affinity violation. Memory, steal, and busy unselected siblings can also invalidate a run. After the first attempt and two immediate retries, repeated resource interference triggers a 30-second cooldown, doubling to a maximum of five minutes between attempts. The runner repeats the preflight on the same CPUs. A preflight timeout also triggers cooldown. The recovery window defaults to 7200 seconds per batch and can be changed using `--cpu-recovery-seconds`. Native errors, sustained worker affinity failures and missing monitoring do not qualify for extended recovery. Only accepted traces enter calibration. All observation thresholds and waiting limits are CLI flags. CPU activity and thread accounting have interval and kernel tick granularity.

On a shared VM, use `--allow-busy-cpus` for a best-effort run. The harness pins workers to a fixed set of permitted CPUs, prefers separate physical cores, and starts immediately. CPU load and memory telemetry remain available, and worker affinity still applies. The report labels timings as best-effort because concurrent VM activity can affect throughput and latency. The idle workload has no contention injected by the harness. Use a new results directory when changing this setting, and supply the same flag when resuming or benchmarking a best-effort calibration.

```bash
run="results/llm-multi/qwen3-0.6b-quick-best-effort-$(date -u +%Y%m%dT%H%M%SZ)"
bash ./nm llm-multi quick --threads 8 --allow-busy-cpus --results "$run"
```

Both profiles default to idle only. The VM suites keep that condition throughout fitting, validation, timing and scoring. Each precision gets three fit and three validation batches (clean, spike and mixed input activations). The quick AnyPrecision profile has 174 batches and GGML has 126. Only the normal hardware state receives fitted policies. If the monitor detects unexpected contention the uncalibrated state falls back to FP32.

For separate experiments outside the VM suites, the manual `llm-multi` command can opt into controlled contention with `--include-contention`, or include both contention and four equal-token phases of idle, contention, idle and contention with `--include-transition`. Controlled workers run only on selected CPUs. Short prompts are repeated as needed to provide identical teacher-forced continuations across modes. The trace records phase start times, the observed hardware state, changes in precision, and latency. Set `--transition-tokens` and `--quality-tokens` high enough for the fastest mode to meet `--min-phase-seconds`. The default minimum is 0.75 seconds and the native hardware monitor samples approximately every 250 ms. Phase response estimates depend on the scheduler counters exposed by the VM. The harness records missing detections.

## Baselines and quality

Stock llama.cpp and the selected backend’s static precisions share workload, context, warm-up, thread count, affinity, and deployment assets with adaptive execution. Local errors are unavailable for stock. Static baselines are ranked on calibration-validation prompts before held-out runs. The held-out report also shows the strongest observed eligible static mode as a descriptive comparison. Each transition comparison keeps one static precision throughout the complete workload.

WikiText-2 raw test is independent of the prompt suite. Each non-overlapping window uses a configurable unscored prefix and identical teacher-forced next-token targets in every mode. The quiet pass scores and times all modes. The separate adaptive trace pass verifies each (window, token, layer, projection) key and compares the same token-window fingerprints. With the full defaults, each mode scores 4,096 tokens per condition and the adaptive trace contains 229,376 decisions per condition. The report uses `exp(total NLL / total scored tokens)` and shows changes relative to both full-model references.

The BF16 GGUF is the pinned checkpoint converted with the upstream Qwen3 converter. Matrix weights use BF16; the converter preserves F32 tensors for operations such as normalization. The CPU BF16 dot path packs its input operand to BF16 and widens the two operands for FP32 arithmetic on the AVX2 build. The separate full-model FP32 artifact uses `--outtype f32` against the same checkpoint. Asset validation checks both tensor inventories, the actual GGUF types, and the bitwise equivalence of every F32 value to its corresponding BF16 value widened to FP32 or original F32 value. This preserves the precision present in the checkpoint. FP32 weight matrices use stock GGML F32 dot or matrix kernels with FP32 operands. Both reference modes use the same stock decoder path, backend normalization and attention, and F16 key and value caches. The `wfp32-afp32` static mode uses F32 only at the selected FFN projections in the Q4_K_M deployment.

The stock Q4_K_M baseline calls the stock llama.cpp graph on the shared Q4_K_M deployment, whose 56 selected matrices are explicitly pinned to Q4_K. Per-token dataset latency covers decode, and the teacher-forced TTFT field is the time through prefill and the first scored prediction. Request end-to-end time includes the scoring loss calculation and excludes trace formatting and the contention settling delay.

## Memory for all 56 matrices

Each matrix represents 3,145,728 original values. The payload sizes below follow the pinned GGML block layouts.

| Format | Bytes per matrix | Total MiB | Additional variant payload |
|---|---:|---:|---|
| F32 | 12,582,912 | 672.000 | Yes, includes the required fallback |
| Q8_0 | 3,342,336 | 178.500 | Yes |
| Q6_K | 2,580,480 | 137.813 | Yes |
| Q4_K | 1,769,472 | 94.500 | Reused from the deployment file |
| Q3_K | 1,351,680 | 72.188 | Yes |
| Q2_K | 1,032,192 | 55.125 | Yes |
| **Additional total** | | **1,115.625** | **1,169,817,600 bytes** |

The default **1536 MiB** additional residency budget covers all five sidecars. The all-layer adaptive run requires their complete tensor sets and fails on a missing or over-budget variant. The packing process holds at most 684 MiB of tensor payload at once, including one F32 input matrix. Export can stage about 1344 MiB of F32 payload on disk while the spool and reference GGUF coexist. Packing can stage about 1787.625 MiB across the reference GGUF and the five sidecars. These are payload estimates. The enclosing workspace also needs space for the checkpoint, conversion output, GGUF headers, and any cached assets. `weight-memory.json` records actual sidecar file sizes. Timed processes record peak RSS separately. Dataset memory also reports the native resident sidecar bytes and the allocated per-layer activation bank bytes. Backend workspace, worker scratch and KV-cache allocations are included in process RSS. File totals cover checkpoint shards, converted model GGUFs and sidecars for the pinned revision.

## Formats and arithmetic

| Weights | AFP32 | ABF16 | A8 | A4 | A6 |
|---|---|---|---|---|---|
| WFP32, F32 checkpoint reference | FP32 direct | FP32 direct | FP32 numerical reference using Q8_K | FP32 numerical reference using A4 values in Q8_K | Unsupported |
| W8, Q8_0 | FP32 dequantized | FP32 dequantized | GGML Q8_0 dot | GGML dot with A4 values in Q8_0 | Unsupported |
| W6, Q6_K | FP32 dequantized | FP32 dequantized | GGML Q8_K dot | Unsupported | Unsupported |
| W4, Q4_K | Existing FP32 dequantized | FP32 dequantized | Existing GGML Q8_K dot | GGML dot with A4 values in Q8_K | GGML dot with A6 values in Q8_K |
| W3, Q3_K | FP32 dequantized | FP32 dequantized | GGML Q8_K dot | GGML dot with A4 values in Q8_K | Unsupported |
| W2, Q2_K | Unsupported | Unsupported | GGML Q8_K dot | Unsupported | Unsupported |

The matrix implements 16 primary and 5 additional configurations. The native test enumerates and verifies every implemented combination. W5 is outside scope. `build/llm/bin/nm-llm --list-precisions` lists the forced configuration names and resolved layouts. Benchmark runs invoke `--mode multi-forced --precision <name>` for each configuration and `--mode multi-scored` for adaptive selection.

```bash
bash ./nm llm-multi force --precision w4-a6 --threads 8 --results results/llm-multi/forced-a6
```

Alternative variants are prepared from the original Safetensors projection weights, retaining their checkpoint values in the F32 reference and applying the pinned GGML reference quantizers to derive W8, W6, W3 and W2. W4 uses the existing deployment tensor. WFP32 widens BF16 checkpoint values and carries the precision of those original values. Variant files contain only the selected gate and up matrices. They are cached under `.deps/llm-assets` with model revision, tensor shape and deployment provenance. Runtime dispatch reuses the loaded buffers across tokens. Shape, type, stride, block alignment and finite quantization metadata are verified before use. Full runs retain every supported variant. Calibration reports which weights have any cell that can meet the budget across its fitted range, for future pruning research.

ABF16 rounds activations to BF16, then widens them for the existing MLIR FP32 dot. A4 uses signed lanes in `[-8, 7]` and A6 in `[-32, 31]`, with a block scale and Q8_K sums where the GGML kernel requires them. These activations occupy INT8 lanes. Their preparation time includes scaling and lane and metadata construction. WFP32/A8 and WFP32/A4 additionally expand the quantized activations to FP32 for the MLIR dot. The integer paths use the existing GGML AVX2 mechanisms and report their actual layout.

## Experiment artifacts

| File | Contents |
|---|---|
| `idle-import.json`, `cpu-recovery.jsonl` | Source experiment and imported idle probes when available, plus recovery settings and code hashes for each invocation |
| `manifest.json`, `splits.json`, `cpu-selection.json` | Model, code, run configuration, frozen CPU allocation, prompt groups, topology and preflight samples |
| `k-search.json`, `multi-policy.json`, `multi-policy.txt` | All grid results for both predictors, native validation results, the selected policy and its identity |
| `prediction-validation.json`, `prediction-summary.json` | Calibration-validation diagnostics by cell, stress condition and precision |
| `static-validation.json`, `summary.csv`, `summary.json`, `summary.md` | Preselected static baselines and final held-out comparisons |
| `dataset-selections.csv`, `dataset-adaptation.json` | WikiText-2 trace decisions, grouped selection counts, rejection reasons, switching and instrumented overhead |
| `dataset-performance.json`, `dataset-memory.json` | Quiet dataset timing, paired window confidence intervals, measured RSS and allocated bytes |
| `quality.json`, `numerical.json`, `held-out-stress.json` | WikiText-2 scores, paired and actual trajectory numerical errors, and full-profile stress probes |
| `memory.json`, `weight-memory.json`, `variants.json` | Native peak RSS, variant payload and file sizes, model sizes and preparation estimates. New offline export and pack runs also record peak RSS when GNU time is installed. Cached preparations made without those readings are reported as unavailable. |
| `adaptation.json`, `dynamic-selections.json`, `dynamic-phases.json` | Selection distributions, rejections, fallbacks, switches, phase response and two-step reversals |
| `timing-breakdown.json`, `cpu-activity.json`, per-run TSV and CPU logs | Latency and overhead components, raw observations, worker affinity, scheduler wait and rejected attempts |
| `plots/` | Calibration objective and Pareto frontier, performance trade-offs, layer heatmaps, phase selection, overhead and CPU activity |

Controller overhead adds shared activation preparation, feature extraction, the remaining inspection work, and dispatch before the earliest projection kernel starts. Lookup and scoring shares a timer with inspection bookkeeping. The background monitor reports its CPU time separately. Transition dispatch is measured separately on switched projections and the scoring penalty is reported as a modeled cost. The report compares the 5% target to total controller time divided by decode time in the same instrumented run. Inspector time is also reported on its own. The quiet dataset pass supplies the headline latency and throughput, with paired window-bootstrap ratios. The repeated prompt sessions provide session variability and paired prompt-bootstrap throughput intervals.
