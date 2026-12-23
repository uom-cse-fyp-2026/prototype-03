# qwen3-0.6b adaptive FFN experiment

The **ggml** weight backend provided 6 static configurations.

The quick profile used CPUs 10, 11, 12, 15, 16, 17, 18, 19 with 8 threads. CPU logs record 110 accepted and 38 failed or rejected attempts. The selected affinity mask is shared with other VM users.

Calibration selected **k=10** with **peak_rms**. Lowest clean validation decode time among replay-ranked and native-eligible finalists.. The local relative L2 budget was 10.0%. The safety margin and replay errors are empirical projection measurements.

Eligibility also requires perplexity within 0.0% of the stock reference; policy selection uses the independent calibration-validation split, not WikiText test.

Perplexity, decode throughput, latency and RSS are from the quiet WikiText-2 pass. Inspector and controller shares use the instrumented WikiText-2 pass and its own decode time.

| Condition | Mode | Status | Perplexity | ? BF16 | ? FP32 | Decode tok/s | Mean ms | P95 ms | RSS MiB | Inspector | Controller |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | wfp32-afp32 | measured | 25.399 | +11.20% | +11.49% | 11.38 | 87.84 | 93.13 | 1412.3 | unavailable | unavailable |
| idle | w8-a8 | measured | 24.942 | +9.19% | +9.48% | 22.33 | 44.78 | 48.62 | 918.9 | unavailable | unavailable |
| idle | w4-a8 | measured | 25.080 | +9.80% | +10.09% | 24.46 | 40.89 | 43.09 | 739.8 | unavailable | unavailable |
| idle | bf16 | measured | 22.842 | +0.00% | +0.27% | 8.85 | 112.96 | 114.89 | 1599.4 | unavailable | unavailable |
| idle | w3-a8 | measured | 28.182 | +23.38% | +23.71% | 26.02 | 38.43 | 40.17 | 812.5 | unavailable | unavailable |
| idle | stock | measured | 24.692 | +8.10% | +8.39% | 25.42 | 39.34 | 45.69 | 827.6 | unavailable | unavailable |
| idle | multi-scored | measured | 25.027 | +9.56% | +9.86% | 18.28 | 54.71 | 59.98 | 1857.3 | 0.28% | 0.52% |
| idle | w6-a8 | measured | 24.139 | +5.68% | +5.96% | 23.79 | 42.03 | 45.23 | 878.1 | unavailable | unavailable |
| idle | fp32 | measured | 22.781 | -0.27% | +0.00% | 4.45 | 224.69 | 226.92 | 3032.8 | unavailable | unavailable |
| idle | w2-a8 | measured | 64.984 | +184.49% | +185.25% | 26.83 | 37.27 | 38.90 | 795.5 | unavailable | unavailable |

## Adaptive versus static

- idle validation selection w6-a8. Strongest observed eligible static w6-a8.
  - stock adaptive throughput ratio on prompts 0.711 (paired prompt bootstrap 95% CI 0.706 to 0.721).
  - stock adaptive throughput ratio on WikiText-2 0.719 (paired window bootstrap 95% CI 0.705 to 0.733).
  - w6-a8 adaptive throughput ratio on prompts 0.816 (paired prompt bootstrap 95% CI 0.810 to 0.824).
  - w6-a8 adaptive throughput ratio on WikiText-2 0.768 (paired window bootstrap 95% CI 0.760 to 0.781).

## Adaptive safety and timing

- idle had 0 of 1344 audited local budget violations and 0.15% fallbacks. The inspector occupied 0.35% of prompt decode time. Observed precisions were w4-a8, w8-a8, w6-a8, wfp32-afp32.
- idle met the 5% controller target at 0.52% of instrumented WikiText-2 decode time.

Native timing excludes reference recomputations and trace formatting from per-token decode latency. End-to-end request time includes teacher-forcing loss and excludes trace formatting. Background monitor CPU time is reported separately. Fixed-precision dynamic baselines use a single precision for all phases.

The FP32 projection reference widens original checkpoint values and runs inside the deployment model. The BF16 WikiText reference runs the original model throughout.
