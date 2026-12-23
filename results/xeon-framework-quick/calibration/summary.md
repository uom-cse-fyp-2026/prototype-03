# qwen3-0.6b adaptive FFN experiment

The **ggml** weight backend provided 6 static configurations.

The quick profile used CPUs 21, 22, 23, 24, 25, 26, 27, 29 with 8 threads. CPU logs record 108 accepted and 11 failed or rejected attempts. The selected affinity mask is shared with other VM users.

Calibration selected **k=14** with **a8_residual**. Lowest clean validation decode time among replay-ranked and native-eligible finalists.. The local relative L2 budget was 10.0%. The safety margin and replay errors are empirical projection measurements.

Eligibility uses paired and trajectory local errors and memory. Model-quality results are presented as trade-offs because an eligibility threshold was left unspecified.

Perplexity, decode throughput, latency and RSS are from the quiet WikiText-2 pass. Inspector and controller shares use the instrumented WikiText-2 pass and its own decode time.

| Condition | Mode | Status | Perplexity | ? BF16 | ? FP32 | Decode tok/s | Mean ms | P95 ms | RSS MiB | Inspector | Controller |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | wfp32-afp32 | measured | 25.805 | +12.97% | +13.27% | 12.42 | 80.54 | 85.98 | 1302.6 | unavailable | unavailable |
| idle | w8-a8 | measured | 25.699 | +12.51% | +12.81% | 20.81 | 48.05 | 51.49 | 808.5 | unavailable | unavailable |
| idle | w4-a8 | measured | 25.531 | +11.77% | +12.07% | 21.63 | 46.23 | 49.44 | 630.2 | unavailable | unavailable |
| idle | bf16 | measured | 22.842 | +0.00% | +0.27% | 8.99 | 111.28 | 115.96 | 1599.3 | unavailable | unavailable |
| idle | w3-a8 | measured | 27.412 | +20.01% | +20.33% | 20.76 | 48.17 | 50.16 | 702.3 | unavailable | unavailable |
| idle | stock | measured | 24.692 | +8.10% | +8.39% | 20.63 | 48.46 | 50.81 | 827.4 | unavailable | unavailable |
| idle | multi-scored | measured | 25.352 | +10.99% | +11.28% | 20.83 | 48.02 | 56.44 | 1747.0 | 0.60% | 0.71% |
| idle | w6-a8 | measured | 25.439 | +11.37% | +11.67% | 22.08 | 45.28 | 47.07 | 767.9 | unavailable | unavailable |
| idle | fp32 | measured | 22.781 | -0.27% | +0.00% | 5.06 | 197.79 | 200.47 | 3032.7 | unavailable | unavailable |
| idle | w2-a8 | measured | 65.406 | +186.34% | +187.10% | 24.61 | 40.63 | 43.07 | 685.7 | unavailable | unavailable |

## Adaptive versus static

- idle validation selection w6-a8. Strongest observed eligible static w6-a8.
  - stock adaptive throughput ratio on prompts 0.672 (paired prompt bootstrap 95% CI 0.649 to 0.684).
  - stock adaptive throughput ratio on WikiText-2 1.009 (paired window bootstrap 95% CI 0.980 to 1.031).
  - w6-a8 adaptive throughput ratio on prompts 0.836 (paired prompt bootstrap 95% CI 0.822 to 0.850).
  - w6-a8 adaptive throughput ratio on WikiText-2 0.943 (paired window bootstrap 95% CI 0.913 to 0.974).

## Adaptive safety and timing

- idle had 0 of 1344 audited local budget violations and 0.30% fallbacks. The inspector occupied 0.75% of prompt decode time. Observed precisions were w8-a8, w6-a8, w4-a8, wfp32-afp32.
- idle met the 5% controller target at 0.71% of instrumented WikiText-2 decode time.

Native timing excludes reference recomputations and trace formatting from per-token decode latency. End-to-end request time includes teacher-forcing loss and excludes trace formatting. Background monitor CPU time is reported separately. Fixed-precision dynamic baselines use a single precision for all phases.

The FP32 projection reference widens original checkpoint values and runs inside the deployment model. The BF16 WikiText reference runs the original model throughout.
