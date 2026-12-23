# Offline edge-CPU policy simulation

This study complements the physical Xeon VM and future ARM measurements. It explores the **adaptive policy and memory planning**, not physical edge-device performance. The simulator does not execute Qwen, emulate an ARM CPU, model complete decoder latency, or measure perplexity, energy, temperature or RSS.

## Reproduce

From this repository, with Python 3.11 or later and a prior frozen GGML calibration:

```bash
python3 tests/test_edge_simulation.py
bash ./nm llm-simulate-edge --policy results/native-only-quick/multi-policy.txt \
  --out results/edge-sim
```

For the reproduced archival experiment, obtain the existing empirical 21-path GGML policy from the published VM results branch (no re-calibration required for the simulation):

```bash
git fetch origin vm-results-all
git show 2479cc9:vm-results/results.tar.gz.part-aa | \
  tar -xOzf - results/quick/multi-policy.txt > /tmp/archived-ggml-policy.txt
bash ./nm llm-simulate-edge --policy /tmp/archived-ggml-policy.txt \
  --out results/edge-sim \
  --sidecar-caps-mib 600,672,850,1000 \
  --tokens 128 --tune-tokens 64 --memory-shares 0.25,0.75 \
  --switch-fractions 0,0.02
```

A fresh native-only calibrated policy is preferable once the Xeon experiment is complete. For the old full GGML policy, only existing six native-only cells are considered: WFP32/AFP32 reference, W8/A8, W4/A8, W3/A8, W6/A8 and W2/A8. No AnyPrecision policy is accepted. The simulation never writes a deployable or modified calibration policy.

Outputs:
- `simulation.json`: full assumptions, source policy SHA256, chosen resident sidecars, forced-fallback rate, FP32 fraction, transition frequency, mean/max predicted local error, per-phase selections, and modeled cost coordinates of every feasible guarded static and adaptive plan.
- `sensitivity.csv`: per-scenario results with machine-readable modeled cost ratios.
- `summary.md`: compact report that is safe to use as simulation evidence (label it correctly).

## Input and assumptions

The archived fit rows contain feature interval, empirical linear error predictor with margin, measured projection cost coordinates and inspection/activation preparation components. The simulator evaluates only the same feature and local predicted error semantics. Runtime scores retain the native formula

`score = (1 - predicted_local_error)^k / estimated_cost`

and ordered registry tie-break. Missing/unobserved hardware, out-of-range features, absent or predicted-infeasible cells cause abstention with mandatory FP32 reference fallback. An always-FP32 static comparator runs reference without requiring a quantized guard. Every other static comparator uses exactly one fixed quantized path and the same safety guard, falling back to FP32 where required. **Neither this reported guarded static W4 nor the simulated adaptive path represents the complete stock llama.cpp model.**

A deterministic synthetic trajectory (equal-size ordered phases) samples one shared gate/up feature per layer/token from the intersection of fitted reference intervals. An explicit 5% feature injection above all relevant bounds exercises out-of-domain behavior. In the final phase, 25% of the trajectory, hardware is intentionally unknown, forcing fallback. This heavy stress is not an assumption about real edge workloads. No actual error values are known for these synthetic activations.

Three cost profiles:

- `archive`: existing calibrated idle and contended cost rows, unchanged. Missing state uses idle FP32 cost coordinate. This is a replay of **cost estimates**, not a replay of real benchmark traces.
- `edge-compute`: ordered balanced, compute-pressure, recovery, unknown phases. Compute/bandwidth multipliers are respectively (1,1), (4,1.5), (1.5,1), (2,2).
- `edge-bandwidth`: balanced, bandwidth-pressure, recovery, unknown. Multipliers (1,1), (1.5,4), (1,1.5), (2,2).

For the two hypothetical edge profiles and precision path p:

`C_p = (1 - m) * archived_idle_C_p * compute_multiplier + m * archived_idle_C_W4 * (block_bytes_p/values_p)/(block_bytes_W4/values_W4) * bandwidth_multiplier`

where m varies 0.25..0.75. This is a parametric **proxy model**. The archived idle costs already include memory effects, so they are not isolated compute costs. The traffic term is a relative packed-weight payload assumption, not measured memory traffic or bandwidth. Precision switching adds a sensitivity penalty of 0 or 2% of the modeled FP32 cost. Inspection coordinates are taken from the archived reference row (scaled as compute in the edge profiles). Shared gate/up activation preparation savings and extra software/runtime overhead differences are not modeled.

## Offline memory planner

Always include FP32 reference and the Q4 deployment projection path. For optional quantized sidecars, remove only formats whose cells are predicted above budget everywhere (or uncalibrated) across **all** fitted regions for that policy. Enumerate the remaining resident-format subsets under the cap, evaluate on a separate synthetic tuning sequence, and select the lowest modeled cost (ties favor smaller residency). This is offline planning; sidecars are not dynamically loaded/unloaded on every token.

For Qwen3-0.6B's 56 gate/up matrices, width 1024 and intermediate 3072, native block layouts yield the following payloads:

| Additional resident bundle | MiB |
|---|---:|
| FP32 reference | 672 |
| W8 Q8_0 | 178.5 |
| W6 Q6_K | 137.8125 |
| W3 Q3_K | 72.1875 |
| W2 Q2_K | 55.125 |
| All additional sidecars | 1,115.625 |

Q4_K gate/up payload (94.5 MiB) already resides in the deployment and is not counted again as an additional sidecar. These are only tensor payloads. The original model, nonadapted tensors, KV cache, graph, stack/allocator overhead and file cache are left out. A cap of 600 MiB is therefore infeasible **for this simulation's required fallback**. Do not present the 672 MiB as total device RAM requirements. The existing physical experiment requires checked true peak RSS and may load all sidecars; simulation-only plan choices are *not* an assertion that the current executor implements their residency optimization.

## Reading the results

The key outcome is "modeled projection-cost ratio = estimated guarded-static cost / estimated adaptive cost"; >1 is a modeled advantage, <1 disadvantage. Strongest guarded static and adaptive memory plan are selected on the tuning seed; evaluation uses a different deterministic seed. This is synthetic holdout, not held-out text or hardware data.

A maximum predicted local error at or below the chosen budget demonstrates that the guard follows its rule in the constructed simulation; it does **not** establish actual safety, numerical L2 errors, robust model quality or perplexity. A high FP32 fallback fraction under pressure is informative, not an achievement to hide. Report negative or small cost advantages as such.

Actual evidence must come from the six-path Xeon and selective-repacking experiments, followed by real ARM/edge-device calibration and held-out inference on each distinct hardware profile. Do not combine their physical numbers with these simulation ratios.
